# -*- coding: utf-8 -*-
"""论文增强图表：数据集样例、模型架构图、易混淆犬种对、Grad-CAM 热图。"""
from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dogbreed_hybrid import HybridDogNet, list_samples, stratified_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIG = ROOT / "paper_figures"
FIG.mkdir(exist_ok=True)
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
summary = json.loads((FIG / "summary.json").read_text(encoding="utf-8"))
classes = res["classes"]
DATA_ROOT = r"D:\Backup\Downloads\images\Images"
samples, _, _ = list_samples(DATA_ROOT)
by_class = {}
for p, idx, c in samples:
    by_class.setdefault(c, []).append(p)

extra = {}

# ---------------------------------------------------------------- 1. 数据集样例图
rng = random.Random(7)
sel_classes = rng.sample(classes, 12)
fig, axes = plt.subplots(6, 4, figsize=(12, 17), dpi=150)
for ax in axes.flat:
    ax.axis("off")
for k, cls in enumerate(sel_classes):
    for j in range(2):
        ax = axes.flat[k * 2 + j]
        img = Image.open(by_class[cls][j * 7 % len(by_class[cls])]).convert("RGB")
        w, h = img.size
        side = min(w, h)
        img = img.crop(((w - side) // 2, (h - side) // 2,
                        (w + side) // 2, (h + side) // 2)).resize((240, 240))
        ax.imshow(img)
        ax.set_title(cls.split("-", 1)[-1].replace("_", " "), fontsize=11, pad=3)
        ax.axis("off")
plt.tight_layout(pad=0.8)
plt.savefig(FIG / "dataset_samples.png", bbox_inches="tight")
plt.close()
print("saved dataset_samples.png")

# ---------------------------------------------------------------- 2. 模型架构图
fig, ax = plt.subplots(figsize=(12, 6.2), dpi=150)
ax.set_xlim(0, 12); ax.set_ylim(0, 6.2); ax.axis("off")

def box(x, y, w, h, title, lines, fc, ec):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                               linewidth=1.6, joinstyle="round"))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#1a1a1a")
    ax.text(x + w / 2, y + h - 0.6, lines, ha="center", va="top",
            fontsize=8.5, color="#333333", linespacing=1.5)

def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="#444444", lw=1.6))

box(0.15, 2.2, 1.5, 1.5, "输入图像", "224×224×3\nResize + CenterCrop", "#eef4fb", "#5b8dc9")
arrow(1.65, 2.95, 2.0, 2.95)
box(2.0, 2.2, 2.0, 1.5, "浅层 CNN（预训练）", "ResNet-50\nconv1 ~ layer2\n512×28×28", "#e7f5ee", "#4e9b72")
arrow(4.0, 2.95, 4.35, 2.95)
box(4.35, 2.2, 2.1, 1.5, "Stage 3：下采样", "3×3 stride-2 → 384 维\n196 token + 位置嵌入", "#f4f0fb", "#8772b8")
arrow(6.45, 2.95, 6.8, 2.95)
box(6.8, 2.2, 2.1, 1.5, "MambaVision ×4", "非因果卷积 + SSM 分支\n+ 对称卷积分支 → concat", "#fdf1e8", "#d38b4f")
arrow(8.9, 2.95, 9.25, 2.95)
box(9.25, 2.2, 1.8, 1.5, "Stage 4：下采样", "7×7 = 49 token\n512 维 + 位置嵌入", "#f4f0fb", "#8772b8")

box(6.8, 4.6, 2.1, 1.25, "MambaVision ×2", "长程依赖建模\n（线性复杂度）", "#fdf1e8", "#d38b4f")
box(9.25, 4.6, 1.8, 1.25, "Self-Attention ×2", "8 头，末 N/2 层\n全局语义校正", "#fbe9ed", "#c96075")
arrow(9.45, 3.7, 7.95, 4.6)          # Stage4 下采样 -> MambaVision×2
arrow(8.9, 5.22, 9.25, 5.22)         # MambaVision×2 -> Self-Attention×2
box(9.25, 0.5, 1.8, 1.1, "分类头", "GAP → LN → FC\n120 类 logits", "#eef4fb", "#5b8dc9")
ax.plot([11.05, 11.45, 11.45], [5.22, 5.22, 1.05], color="#444444", lw=1.6)
arrow(11.45, 1.05, 11.05, 1.05)      # Attention -> 分类头（右侧绕行）

ax.text(6, 6.05, "CNN + MambaVision + Transformer 混合骨干（本文实现）",
        ha="center", fontsize=14, fontweight="bold")
ax.text(6, 0.18, "Pre-Norm 残差：X ← X + Mixer(LN(X))；X ← X + MLP(LN(X))；训练采用 bfloat16 混合精度",
        ha="center", fontsize=9, color="#555555")
plt.tight_layout()
plt.savefig(FIG / "architecture.png", bbox_inches="tight")
plt.close()
print("saved architecture.png")

# ---------------------------------------------------------------- 3. 易混淆犬种对
cm = np.array(res["main"]["test"]["confusion_matrix"])
pairs = []
for i in range(len(classes)):
    total = cm[i].sum()
    if total == 0:
        continue
    for j in range(len(classes)):
        if i != j and cm[i, j] > 0:
            pairs.append((int(cm[i, j]), cm[i, j] / total, classes[i], classes[j]))
top = sorted(pairs, key=lambda x: -x[0])[:10]
extra["confusion_pairs"] = [
    {"true": c1, "pred": c2, "count": n, "rate": round(float(r), 4)}
    for n, r, c1, c2 in top
]
(OUT / "extra.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
print("confusion pairs:", [(c1, c2, n) for n, r, c1, c2 in top[:5]])

# ---------------------------------------------------------------- 4. Grad-CAM 热图
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HybridDogNet(len(classes), mode="full", pretrained=False).to(device)
state = torch.load(OUT / "final_full_weights.pt", map_location=device, weights_only=False)
model.load_state_dict(state)
model.eval()

_, _, test = stratified_split(samples, seed=42, train_per_class=100, val_per_class=10)
y_true = np.array(res["y_true"])
y_pred = np.array(res["y_pred"])
assert len(y_true) == len(test), (len(y_true), len(test))

worst_names = [w[0] for w in summary["worst5"]]
fig, axes = plt.subplots(len(worst_names), 2, figsize=(7.5, 2.1 * len(worst_names)), dpi=140)
heatmaps = {}
for row, name in enumerate(worst_names):
    idx = classes.index(name)
    cand = [k for k in range(len(test)) if y_true[k] == idx and y_pred[k] != idx]
    k = cand[0] if cand else next(k for k in range(len(test)) if y_true[k] == idx)
    path, _, _ = test[k]
    raw = Image.open(path).convert("RGB")
    w, h = raw.size
    side = min(w, h)
    crop = raw.crop(((w - side) // 2, (h - side) // 2,
                     (w + side) // 2, (h + side) // 2)).resize((224, 224))
    from torchvision import transforms as T
    tf = T.Compose([T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    xt = tf(crop).unsqueeze(0).to(device)

    acts, grads = {}, {}
    h1 = model.layer2.register_forward_hook(
        lambda m, i, o: acts.__setitem__("a", o.detach()))
    h2 = model.layer2.register_full_backward_hook(
        lambda m, i, o: grads.__setitem__("g", o[0].detach()))
    model.zero_grad(set_to_none=True)
    logits = model(xt)
    score = logits[0, int(y_pred[k])]
    score.backward()
    h1.remove(); h2.remove()
    a = acts["a"][0].detach()
    g = grads["g"][0].detach()
    weights = g.mean(dim=(1, 2))
    cam = F.relu((weights[:, None, None] * a).sum(dim=0)).cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224))
    heat = np.array(cam_img.convert("L")) / 255.0
    color = plt.cm.jet(heat)[:, :, :3]
    overlay = np.array(crop).astype(float) / 255.0 * 0.55 + color * 0.45
    axes[row, 0].imshow(crop); axes[row, 0].axis("off")
    axes[row, 1].imshow(overlay); axes[row, 1].axis("off")
    if row == 0:
        axes[row, 0].set_title("原始图像", fontsize=9)
        axes[row, 1].set_title("Grad-CAM 热力图", fontsize=9)
    axes[row, 0].set_ylabel(name.replace("_", "\n"), fontsize=8, rotation=0,
                            ha="right", va="center", labelpad=30)
    heatmaps[name] = {"true": name, "pred": classes[int(y_pred[k])],
                      "confidence_correct": bool(y_pred[k] == idx)}
extra["gradcam"] = heatmaps
(OUT / "extra.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
fig.suptitle("最难分类犬种的 Grad-CAM 可视化（基于 layer2 特征）", fontsize=13, y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.985])
plt.savefig(FIG / "gradcam.png", bbox_inches="tight")
plt.close()
print("saved gradcam.png")
print(json.dumps(extra, ensure_ascii=False, indent=2)[:600])
