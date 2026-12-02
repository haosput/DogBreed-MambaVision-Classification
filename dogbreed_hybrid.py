"""
dogbreed_hybrid.py
==================
犬种细粒度分类实验所需的：数据集、MambaVision-Lite 混合模型与工具函数。

模型设计参考原论文:
    Hatamizadeh & Kautz, "MambaVision: A Hybrid Mamba-Transformer Vision Backbone", CVPR 2025.
    - Stage 1/2: CNN 残差特征提取 (这里用 ImageNet 预训练 ResNet-50 的 conv1~layer2)
    - Stage 3/4: MambaVision Mixer (SSM 分支 + 对称非 SSM 分支, 非因果卷积, concat)
                + 末段 Multi-Head Self-Attention (论文 Table 5: 最后 N/2 层用 S 最佳)

注意: 选择性扫描 (selective scan) 用纯 PyTorch 分块并行扫描实现，不依赖
mamba_ssm / causal_conv1d 等难以在 Windows 本地编译的扩展。
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def list_samples(data_root: str | Path):
    """列出所有 (图片路径, 类别索引, 类名)。"""
    data_root = Path(data_root)
    classes = sorted(d.name for d in data_root.iterdir() if d.is_dir())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    samples = []
    for c in classes:
        for p in sorted((data_root / c).glob("*.jpg")):
            samples.append((str(p), class_to_idx[c], c))
    return samples, classes, class_to_idx


def stratified_split(samples, seed: int = 42, train_per_class: int = 100,
                     val_per_class: int = 10):
    """
    每类抽取 train_per_class 张构成"训练集池"(120 类 -> 12000 张);
    其中前 val_per_class 张作为内部验证集 (用于早停/选模), 其余参与梯度更新;
    剩余样本构成独立测试集 (8580 张), 全程不参与训练与调参。
    """
    rng = random.Random(seed)
    by_class = {}
    for s in samples:
        by_class.setdefault(s[2], []).append(s)
    train, val, test = [], [], []
    for c in sorted(by_class):
        items = by_class[c][:]
        rng.shuffle(items)
        chosen = items[:train_per_class]
        val.extend(chosen[:val_per_class])
        train.extend(chosen[val_per_class:])
        test.extend(items[train_per_class:])
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def build_transforms(img_size: int = 224):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.65, 1.0), ratio=(0.75, 1.33)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


class DogBreedDataset(Dataset):
    """从路径列表按需读取图片 (不把 20k 张图一次性载入内存)。"""

    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, _ = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


# --------------------------------------------------------------------------- #
# MambaVision 核心组件
# --------------------------------------------------------------------------- #
def selective_scan(x, dt, A, B, C, D, chunk: int = 16):
    """
    分块并行选择性扫描。

    x   : (b, L, d)      输入 token
    dt  : (b, L, d)      输入相关的步长 (已 softplus)
    A   : (d, n)         负的结构化状态矩阵
    B,C : (b, L, n)      输入相关的投影
    D   : (d,)           残差项

    对 h_t = a_t h_{t-1} + b_t, 块内用 cumprod/cumsum 并行求解,
    块间串行传递隐状态 (L=196, chunk=16 -> 仅 13 次外层迭代)。
    """
    bsz, L, d = x.shape
    n = A.shape[-1]
    a = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0))              # (b,L,d,n)
    bx = dt.unsqueeze(-1) * B[:, :, None, :] * x[:, :, :, None]   # (b,L,d,n)
    ys = []
    h = torch.zeros(bsz, d, n, device=x.device, dtype=a.dtype)
    for i in range(0, L, chunk):
        a_c, bx_c = a[:, i:i + chunk], bx[:, i:i + chunk]
        P = torch.cumprod(a_c, dim=1)
        P_prev = torch.cat([torch.ones_like(P[:, :1]), P[:, :-1]], dim=1)
        contrib = torch.cumsum(bx_c / P_prev.clamp_min(1e-6), dim=1)
        h_c = P * (h.unsqueeze(1) + contrib)
        h = h_c[:, -1]
        y_c = (h_c * C[:, i:i + chunk, None, :]).sum(-1) + D * x[:, i:i + chunk]
        ys.append(y_c)
    return torch.cat(ys, dim=1)


class MambaVisionMixer(nn.Module):
    """
    论文 Fig.3 / Alg.1 的视觉友好型 Mamba mixer:
      x1 = SSM( SiLU( DWConv( Linear(C -> C/2)(x) ) ) )
      x2 =       SiLU( DWConv( Linear(C -> C/2)(x) ) )     # 对称非 SSM 分支
      out = Linear( C/2*2 -> C )( concat(x1, x2) )
    与原 Mamba 的关键区别: 非因果卷积、对称分支、concat 而非逐元素门控。
    """

    def __init__(self, dim: int, d_state: int = 16, kernel_size: int = 3):
        super().__init__()
        self.dim, self.d_inner = dim, dim // 2
        self.d_state = d_state
        self.dt_rank = math.ceil(self.d_inner / 16)
        self.in_proj = nn.Linear(dim, dim)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)
        nn.init.constant_(self.dt_proj.bias, -4.0)  # softplus(-4) ≈ 0.018, 保证稳定离散化
        self.conv1d_x = nn.Conv1d(self.d_inner, self.d_inner, kernel_size,
                                  padding=kernel_size // 2, groups=self.d_inner)
        self.conv1d_z = nn.Conv1d(self.d_inner, self.d_inner, kernel_size,
                                  padding=kernel_size // 2, groups=self.d_inner)
        A_log = torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)
                          .repeat(self.d_inner, 1))
        self.A_log = nn.Parameter(A_log)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, hidden_states):
        # (b, L, C) -> (b, C, L) -> 两个 C/2 分支
        xz = self.in_proj(hidden_states).transpose(1, 2)
        x, z = xz.chunk(2, dim=1)
        x = F.silu(self.conv1d_x(x))       # 非因果卷积
        z = F.silu(self.conv1d_z(z))       # 对称分支 (无 SSM)
        proj = self.x_proj(x.transpose(1, 2))
        dt, B, C = torch.split(proj, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))          # (b, L, d_inner)
        A = -torch.exp(self.A_log)
        x_ssm = selective_scan(x.transpose(1, 2), dt, A, B, C, self.D)
        out = torch.cat([x_ssm, z.transpose(1, 2)], dim=-1)
        return self.out_proj(out)


class MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 3.0, drop: float = 0.05):
        super().__init__()
        h = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, h)
        self.fc2 = nn.Linear(h, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(F.gelu(self.fc1(x)))))


class ConvMambaBlock(nn.Module):
    """Pre-Norm: x + Mixer(Norm(x)); x + MLP(Norm(x))   (论文式(6))"""

    def __init__(self, dim: int, mixer: str = "mamba", heads: int = 8):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        if mixer == "mamba":
            self.token_mixer = MambaVisionMixer(dim)
        elif mixer == "attn":
            self.token_mixer = nn.MultiheadAttention(dim, heads, dropout=0.05,
                                                      batch_first=True)
        elif mixer == "identity":
            self.token_mixer = None
        else:
            raise ValueError(mixer)
        self.mixer_type = mixer
        self.mlp = MLP(dim)

    def forward(self, x):
        if self.mixer_type == "attn":
            z = self.norm1(x)
            y, _ = self.token_mixer(z, z, z, need_weights=False)
        elif self.mixer_type == "mamba":
            y = self.token_mixer(self.norm1(x))
        else:
            y = 0.0
        x = x + y
        return x + self.mlp(self.norm2(x))


# --------------------------------------------------------------------------- #
# 整体网络
# --------------------------------------------------------------------------- #
class HybridDogNet(nn.Module):
    """
    mode:
      'cnn'        : 纯 CNN 基线 (完整预训练 ResNet-50 + 线性头)
      'cnn_attn'   : CNN 浅层 + 全自注意力深层 (无 Mamba)
      'cnn_mamba'  : CNN 浅层 + 全 MambaVision 深层 (无 Attention)
      'full'       : CNN 浅层 + MambaVision 深层前 N/2 + Attention 深层后 N/2
    """

    def __init__(self, num_classes: int = 120, mode: str = "full", pretrained: bool = True):
        super().__init__()
        self.mode = mode
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        base = models.resnet50(weights=weights)
        if mode == "cnn":
            base.fc = nn.Linear(base.fc.in_features, num_classes)
            self.net = base
            return

        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.layer2 = base.layer1, base.layer2

        self.down3 = nn.Sequential(nn.Conv2d(512, 384, 3, stride=2, padding=1, bias=False),
                                   nn.BatchNorm2d(384), nn.SiLU(inplace=True))
        self.pos3 = nn.Parameter(torch.zeros(1, 196, 384))
        nn.init.trunc_normal_(self.pos3, std=0.02)
        self.stage3 = nn.ModuleList([
            ConvMambaBlock(384, "mamba" if mode in ("full", "cnn_mamba") else "attn")
            for _ in range(4)
        ])

        self.down4 = nn.Sequential(nn.Conv2d(384, 512, 3, stride=2, padding=1, bias=False),
                                   nn.BatchNorm2d(512), nn.SiLU(inplace=True))
        self.pos4 = nn.Parameter(torch.zeros(1, 49, 512))
        nn.init.trunc_normal_(self.pos4, std=0.02)
        if mode == "full":
            block_types = ["mamba", "mamba", "attn", "attn"]  # 末 N/2 层放注意力
        elif mode == "cnn_mamba":
            block_types = ["mamba"] * 4
        else:
            block_types = ["attn"] * 4
        self.stage4 = nn.ModuleList([ConvMambaBlock(512, t) for t in block_types])

        self.head_norm = nn.LayerNorm(512)
        self.head = nn.Linear(512, num_classes)

    def forward(self, x):
        if self.mode == "cnn":
            return self.net(x)
        x = self.layer2(self.layer1(self.stem(x)))       # (b,512,28,28)
        x = self.down3(x)                                 # (b,384,14,14)
        x = x.flatten(2).transpose(1, 2) + self.pos3       # (b,196,384)
        for blk in self.stage3:
            x = blk(x)
        x = x.transpose(1, 2).reshape(x.size(0), 384, 14, 14)
        x = self.down4(x).flatten(2).transpose(1, 2) + self.pos4  # (b,49,512)
        for blk in self.stage4:
            x = blk(x)
        x = x.mean(dim=1)
        return self.head(self.head_norm(x))


def count_params(model: nn.Module):
    return sum(p.numel() for p in model.parameters()) / 1e6
