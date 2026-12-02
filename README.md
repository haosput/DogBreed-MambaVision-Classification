# 基于 CNN-MambaVision-自注意力混合骨干的犬种细粒度分类

深圳大学《模拟训练》课程期末项目。使用 ImageNet 预训练 ResNet-50 浅层 + MambaVision Mixer + 末端多头自注意力，在 Stanford Dogs 数据集（120 类、20580 张图像）上完成犬种细粒度分类，并做了结构消融与结果分析。

项目代码仓库：<https://github.com/haosput/DogBreed-MambaVision-Classification>

## 1. 项目内容

- `dogbreed_hybrid.py`：数据集划分与加载、`HybridDogNet` 模型定义、`selective_scan` 实现、参数量统计。
- `train_run.py`：训练与评估主程序，支持完整模型及三组消融结构。
- `MambaVision_DogBreed_Training.ipynb`：实验复现 Notebook，含数据划分、模型结构核对、训练曲线、混淆矩阵、消融对比与易混淆犬种分析。
- `MambaVision_DogBreed_Training.py`：上述 Notebook 全部单元格提取出的可运行源码。
- `make_figures.py` / `make_extra_figures.py`：论文图表的生成脚本。
- `results/results.json`、`results/extra.json`：真实训练结果与混淆对统计。
- `figures/`：论文中使用的 7 张图。

模型结构参考 CVPR 2025 论文 *MambaVision: A Hybrid Mamba-Transformer Vision Backbone*（Hatamizadeh & Kautz），但并非官方骨干的完整复现：浅层使用预训练 ResNet-50 的 conv1~layer2，Stage 3 为 4 个 MambaVision Block，Stage 4 为 2 个 MambaVision Block + 2 个自注意力模块，末端为全局平均池化与 120 类分类头。选择性扫描采用纯 PyTorch 分块并行实现，不依赖需要本地编译 CUDA 扩展的 `mamba_ssm` / `causal_conv1d`。

## 2. 运行环境与依赖

实测环境：Windows 11、Python 3.12、PyTorch 2.x（CUDA 12.x）、NVIDIA GeForce RTX 5060 Ti（8 GB，Blackwell 架构）。

主要依赖见 `requirements.txt`：

```bash
pip install -r requirements.txt
```

`torch` 与 `torchvision` 请按本机 CUDA 版本从 PyTorch 官网选择对应安装命令。`scikit-learn` 用于 macro-F1 与 Cohen's Kappa 计算。

## 3. 数据获取与准备

使用 Stanford Dogs Dataset（120 个犬种，共 20580 张图像）。可在本项目主页提供的官方地址下载数据集，解压后按如下目录组织：

```
D:\Backup\Downloads\images\Images\
├── n02085620-Chihuahua\
├── n02085782-Japanese_spaniel\
└── ... （共 120 个类别文件夹）
```

类别文件夹名遵循 `n<编号>-<犬种名>` 格式，代码会自动从文件夹名解析类别标签。若数据放在其他位置，请修改 `dogbreed_hybrid.py` 与 `train_run.py` 中的 `DATA_ROOT` 常量。

数据划分：每个类别抽取 100 张构成训练池（随机种子 42），其中约 90 张训练、10 张验证；剩余样本中取 8580 张作为独立测试集。实际参与梯度更新 10800 张，验证 1200 张，测试 8580 张。划分逻辑见 `stratified_split()`，未使用数据集官方划分。

## 4. 运行步骤

```bash
# 1. 训练完整模型（约 30 分钟，batch size 32）
python train_run.py --epochs 20 --ablation-epochs 6 --batch-size 32 --workers 2

# 2. 复现 Notebook 分析与图表
jupyter notebook MambaVision_DogBreed_Training.ipynb
# 或先打开 .py 源码，取消 main_info = train_model(...) 注释即可重新训练

# 3. 重新生成论文图表（可选）
python make_figures.py
python make_extra_figures.py
```

结果写入 `results/`，图表写入 `figures/`。Batch size 建议保持 32：在 8 GB 显存上设为 64 会触发显存分页交换，训练速度显著下降。

目录中的 `.pt` 模型权重文件体积较大（单文件 70~90 MB），未纳入仓库。完整模型的最佳权重由 `train_run.py` 在训练时自动保存到 `outputs/` 下。

## 5. 主要实验结果

测试集指标（所有数字来自 `results/results.json`）：

| 模型 | 训练轮数 | Top-1 | macro-F1 | Kappa |
| --- | --- | --- | --- | --- |
| 完整混合模型 | 20 | 71.05% | 0.7007 | 0.7079 |
| 纯 CNN 基线（预训练 ResNet-50） | 6 | 81.67% | — | — |
| CNN + 全注意力 | 6 | 56.12% | — | — |
| CNN + 全 MambaVision | 6 | 59.07% | — | — |

完整混合模型参数量 19.45 M，batch=32 时吞吐率 441.6 图像/秒。其验证准确率从第 6 轮的 48.42% 上升到第 20 轮的 71.92%，曲线仍在上升。

需要注意，以上对比并非严格控制变量：完整模型训练 20 轮且仅浅层使用预训练权重，三个消融模型训练 6 轮且使用完整预训练 ResNet-50。因此这些数字反映的是不同初始化与训练预算条件下的实测表现，不能据此直接得出架构优劣的结论。在本文的数据规模、初始化方式与训练预算下，完整混合模型尚未表现出优于预训练 CNN 基线的性能；是否与训练充分性有关，仍需更多重复实验验证。

## 6. 课程论文

课程论文正文见 `基于CNN-MambaVision-自注意力混合骨干的犬种细粒度分类课程论文_排版精修版.docx`，包含题目、摘要、问题背景、方法与模型、数据与实验设置、结果分析、结论、参考文献、Python 代码说明及 GitHub 仓库链接。
