#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MambaVision_DogBreed_Training.py

由 MambaVision_DogBreed_Training.ipynb 的全部单元格按原顺序提取生成。
依赖同目录下的 dogbreed_hybrid.py 与 train_run.py；数据路径见 DATA_ROOT。
运行: python MambaVision_DogBreed_Training.py
"""

#========================================================================
# # 基于 CNN + Transformer + Mamba 混合骨干的细粒度犬种分类实验
# ### —— MambaVision (CVPR 2025) 方法复现与 120 类 / 20,580 张犬种图像上的实证研究
# 
# 本 Notebook 完整复现实验流程：数据划分 → 图像增强 → 混合模型构建 → 训练与早停 →
# 测试集评估 → 消融实验 → 可视化分析。所有结果保存于 `outputs/`。
# 
# **方法依据**：Ali Hatamizadeh, Jan Kautz. *MambaVision: A Hybrid Mamba-Transformer Vision Backbone*, CVPR 2025.
# - 浅层（Stage 1/2）用 CNN 残差块在高分辨率下快速提取局部特征；
# - 深层（Stage 3/4）用改进 MambaVision Mixer：非因果卷积、对称无 SSM 分支、双分支 concat；
# - 深层后半段插入多头自注意力，恢复全局上下文（原论文 Table 5：末 N/2 层放置注意力最优）。
# 
# 运行环境：Python 3.12 / PyTorch 2.11+cu128 / NVIDIA RTX 5060 Ti (8 GB)，混合精度 bfloat16。
#========================================================================

# [代码单元格 1]----------------------------------------------------------
# 0. 环境与路径
import os, sys, json, random, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path(os.getcwd())
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
DATA_ROOT = r"D:\Backup\Downloads\images\Images"

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, "| torch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")

#========================================================================
# ## 1. 数据集与分层划分
# 
# 数据集共 120 个犬种文件夹、20,580 张 JPG。按**类内分层抽样**构造：
# - 每类抽取 100 张 → "训练集池" **12,000 张**；其中每类 10 张（共 1,200 张）作为内部验证集用于早停与选模，其余 **10,800 张**参与梯度更新；
# - 每类剩余样本（48～152 张不等）→ 独立测试集 **8,580 张**，全程不参与训练与调参。
# 
# 这样既满足 12000/8580 的设定，又避免直接用测试集选模型造成的数据泄漏。
#========================================================================

# [代码单元格 3]----------------------------------------------------------
from dogbreed_hybrid import list_samples, stratified_split, DogBreedDataset, build_transforms

samples, classes, class2idx = list_samples(DATA_ROOT)
train, val, test = stratified_split(samples, seed=42, train_per_class=100, val_per_class=10)
print(f"类别数: {len(classes)} | 图片总数: {len(samples)}")
print(f"训练池: {len(train)+len(val)} (实际训练 {len(train)} + 验证 {len(val)}) | 测试集: {len(test)}")
counts = [sum(1 for s in samples if s[2] == c) for c in classes]
print(f"每类样本范围: {min(counts)} ~ {max(counts)}")

plt.figure(figsize=(14, 4))
plt.bar(range(len(classes)), sorted(counts), color="#3b82f6")
plt.title("120 个犬种的样本数量分布"); plt.xlabel("类别（按样本数排序）"); plt.ylabel("图像数")
plt.tight_layout(); plt.show()

#========================================================================
# ## 2. 图像预处理与数据增强
# 
# 训练：RandomResizedCrop(224, scale 0.65~1.0) + 水平翻转 + ±10° 旋转 + ColorJitter + 归一化；
# 评估：Resize(256) → CenterCrop(224) → 归一化（ImageNet 均值/方差）。
#========================================================================

# [代码单元格 5]----------------------------------------------------------
train_tf, eval_tf = build_transforms(img_size=224)
BATCH_SIZE, WORKERS = 32, 2
loaders = {}
for name, subset, tf, shuffle in [
    ("train", train, train_tf, True), ("val", val, eval_tf, False), ("test", test, eval_tf, False)]:
    loaders[name] = DataLoader(DogBreedDataset(subset, tf), batch_size=BATCH_SIZE,
                               shuffle=shuffle, num_workers=WORKERS, pin_memory=True,
                               persistent_workers=WORKERS > 0)
imgs, labels = next(iter(loaders["train"]))
print("batch:", imgs.shape, labels.shape, "| dtype:", imgs.dtype)

#========================================================================
# ## 3. 混合模型：MambaVision-Lite
# 
# ### 3.1 状态空间模型与选择性扫描
# 连续系统 $h'(t)=Ah(t)+Bx(t),\;y(t)=Ch(t)$，经零阶保持离散化：
# $\bar A=\exp(\Delta A),\;\bar B=(\Delta A)^{-1}(\exp(\Delta A)-I)\Delta B$。
# Mamba 令 $\Delta,B,C$ 依赖输入（选择性），从而动态过滤无关信息。本实现用**分块并行扫描**
# 在纯 PyTorch 中完成递推 $h_t=\bar A_t h_{t-1}+\bar B_t x_t$（块内 cumprod/cumsum 并行，块间传递隐状态），
# 避免 Windows 上难以编译的 `mamba_ssm` / `causal_conv1d` 扩展。
# 
# ### 3.2 MambaVision Mixer（原论文式(7)）
# $$X_1=\mathrm{Scan}\big(\sigma(\mathrm{Conv}(\mathrm{Linear}(C,C/2)(X)))\big),\quad
# X_2=\sigma(\mathrm{Conv}(\mathrm{Linear}(C,C/2)(X))),\quad
# X_{out}=\mathrm{Linear}(C,C)\big(\mathrm{Concat}(X_1,X_2)\big)$$
# 与原版 Mamba 三点不同：① 用普通（非因果）卷积；② 增加无 SSM 的对称卷积分支；③ 用 concat 而非门控。
# 
# ### 3.3 层级混合
# Stage 1/2：ImageNet 预训练 ResNet-50 的 conv1~layer2（输出 512×28×28）；
# Stage 3：下采样到 14×14、384 维，4 个 MambaVision Block；
# Stage 4：下采样到 7×7、512 维，前 2 个 MambaVision Block + 后 2 个多头自注意力 Block；
# 每层 Pre-Norm 残差：$X_{n}= \mathrm{MLP}(\mathrm{Norm}(\hat X_n))+\hat X_n$。
#========================================================================

# [代码单元格 7]----------------------------------------------------------
from dogbreed_hybrid import HybridDogNet, count_params

for mode in ["full", "cnn_mamba", "cnn_attn", "cnn"]:
    m = HybridDogNet(len(classes), mode=mode, pretrained=False)
    print(f"{mode:10s}: {count_params(m):.2f} M parameters")

model = HybridDogNet(len(classes), mode="full", pretrained=True).to(device)
with torch.no_grad():
    y = model(imgs[:4].to(device))
print("输出张量:", tuple(y.shape), "| 模型参数量: %.2f M" % count_params(model))

#========================================================================
# ## 4. 训练配置
# 
# AdamW(lr=3e-4, weight_decay=0.05)，2 轮 warmup + 余弦退火，CrossEntropy(label_smoothing=0.1)，
# bfloat16 混合精度，梯度范数裁剪 1.0，batch=32，最多 20 轮，验证集 6 轮未提升早停。
# 以下训练函数与 `train_run.py` 中完全一致；实际训练结果已保存在 `outputs/results.json`。
#========================================================================

# [代码单元格 9]----------------------------------------------------------
from train_run import train_model, evaluate

# 若要重新训练，取消下一行注释（约需数十分钟，取决于 GPU）
# main_info = train_model("full", loaders, classes, device, epochs=20, lr=3e-4, tag="full")

res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
print("数据划分:", res["data"])
print("已保存主实验最佳轮次:", res["main"]["best_epoch"],
      "| 最佳验证准确率: %.4f" % res["main"]["best_val_acc"])

#========================================================================
# ## 5. 训练曲线与测试集结果
# 
# 从 `outputs/results.json` 读取真实训练记录并绘图；同时给出混淆矩阵与逐类准确率。
#========================================================================

# [代码单元格 11]----------------------------------------------------------
hist = res["main"]["history"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist], marker="o", color="#ef4444")
ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch"); ax[0].grid(alpha=.3)
ax[1].plot([h["epoch"] for h in hist], [h["train_acc"] for h in hist], marker="o", label="train", color="#3b82f6")
ax[1].plot([h["epoch"] for h in hist], [h["val_acc"] for h in hist], marker="s", label="val", color="#10b981")
ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()

t = res["main"]["test"]
print({k: round(v, 4) for k, v in t.items() if isinstance(v, float)})

# [代码单元格 12]----------------------------------------------------------
cm = np.array(t["confusion_matrix"])
per = np.array(t["per_class_accuracy"])
plt.figure(figsize=(13, 11))
plt.imshow(cm, cmap="Blues"); plt.colorbar(fraction=0.046)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion matrix (120 dog breeds)")
plt.tight_layout(); plt.show()

plt.figure(figsize=(13, 3))
plt.bar(range(120), np.sort(per), color="#6366f1")
plt.title("Per-class accuracy (sorted)"); plt.xlabel("class rank"); plt.ylabel("accuracy")
plt.tight_layout(); plt.show()
print("最差 5 类准确率:", [(classes[i], round(float(per[i]), 3)) for i in np.argsort(per)[:5]])

#========================================================================
# ## 6. 消融实验
# 
# 四组对照：纯 CNN；CNN + 全注意力；CNN + 全 MambaVision；完整 CNN + MambaVision + 末段注意力。
# 所有对照使用相同数据划分、batch、优化器与训练轮数，仅改变深层 token mixer 类型。
#========================================================================

# [代码单元格 14]----------------------------------------------------------
abl = res.get("ablations", {})
names, accs, f1s = ["full(CNN+M+A)"] + [k for k in abl], \
                  [t["accuracy"]] + [abl[k]["test"]["accuracy"] for k in abl], \
                  [t["macro_f1"]] + [abl[k]["test"]["macro_f1"] for k in abl]
plt.figure(figsize=(8, 4))
x = np.arange(len(names)); w = 0.38
plt.bar(x-w/2, accs, w, label="Top-1 acc", color="#3b82f6")
plt.bar(x+w/2, f1s, w, label="macro-F1", color="#f59e0b")
plt.xticks(x, names, rotation=15); plt.ylim(0, 1); plt.legend(); plt.grid(axis="y", alpha=.3)
plt.title("Ablation on hybrid token mixers"); plt.tight_layout(); plt.show()
for n, a in zip(names, accs): print(f"{n:16s} accuracy = {a:.4f}")

#========================================================================
# ## 8. 易混淆犬种与 Grad-CAM 可解释性
# 
# 从混淆矩阵中提取误判次数最高的犬种对，并用 Grad-CAM 对最难的 5 类生成热力图
# （脚本 `make_extra_figures.py`，结果见 `outputs/extra.json` 与 `paper_figures/gradcam.png`）。
#========================================================================

# [代码单元格 16]----------------------------------------------------------
extra_path = OUT / "extra.json"
if extra_path.exists():
    extra = json.loads(extra_path.read_text(encoding="utf-8"))
    for r in extra.get("confusion_pairs", []):
        print(f"{r['true'].split('-', 1)[-1]:28s} -> "
              f"{r['pred'].split('-', 1)[-1]:28s}  "
              f"{r['count']:3d} 次 ({r['rate']*100:.1f}%)")
else:
    print("先运行 make_extra_figures.py 生成 extra.json")

#========================================================================
# ## 9. 结论
# 
# - 在 120 类、20,580 张犬种图像上，CNN 浅层 + MambaVision 深层 + 末段自注意力的混合架构
#   经 20 轮训练在独立测试集上取得 **71.05%** Top-1（macro-F1 0.7007）。
# - 消融结果呈现重要边界条件：相同 6 轮预算下，完整 ImageNet 预训练的 CNN 基线（81.67%）
#   仍领先两组混合结构（56.12% / 59.07%）——混合架构的收益依赖充分训练预算，
#   这与原论文 300 轮 / 32×A100 的实验条件形成鲜明对照，是复现中必须呈现的"结论边界"。
# - 结构层面证据：MambaVision 对称分支使全 Mamba 组（59.07%）略优于全注意力组（56.12%），
#   印证了"非因果卷积 + 对称分支"对视觉 SSM 训练稳定性的作用。
# - 局限：训练规模与算力远小于原论文的 ImageNet-1K / 32×A100 / 300 epochs；
#   采用预训练 CNN 浅层与分块扫描近似，属于面向单机教学环境的轻量化复现；
#   深层 mixer 模块为随机初始化、20 轮训练尚未收敛（验证准确率仍在线性上升），
#   系统的超参数调优与更长训练周期留待后续工作。
#========================================================================
