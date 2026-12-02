# -*- coding: utf-8 -*-
"""从 outputs/results.json 生成论文配图（训练曲线、混淆矩阵、消融对比）。"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
figdir = ROOT / "paper_figures"
figdir.mkdir(exist_ok=True)
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

hist = res["main"]["history"]
fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), dpi=180)
axes[0].plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist],
             marker="o", color="#c0392b", lw=1.8)
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("交叉熵损失")
axes[0].set_title("训练损失曲线"); axes[0].grid(alpha=0.3)
axes[1].plot([h["epoch"] for h in hist], [h["train_acc"] for h in hist],
             marker="o", color="#2471a3", label="训练集")
axes[1].plot([h["epoch"] for h in hist], [h["val_acc"] for h in hist],
             marker="s", color="#1e8449", label="验证集")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("准确率")
axes[1].set_title("训练 / 验证准确率"); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(figdir / "training_curves.png", bbox_inches="tight"); plt.close()

t = res["main"]["test"]
cm = np.array(t["confusion_matrix"])
per = np.array(t["per_class_accuracy"])
classes = res["classes"]
plt.figure(figsize=(11, 9), dpi=180)
plt.imshow(cm, cmap="Blues")
plt.colorbar(fraction=0.046)
plt.xlabel("预测类别"); plt.ylabel("真实类别"); plt.title("120 类犬种混淆矩阵")
plt.tight_layout(); plt.savefig(figdir / "confusion_matrix.png", bbox_inches="tight"); plt.close()

plt.figure(figsize=(10, 4.5), dpi=180)
plt.bar(range(120), np.sort(per), color="#5b6fc0", width=0.9)
plt.xlabel("类别（按准确率升序）"); plt.ylabel("准确率")
plt.title("逐类测试准确率分布"); plt.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(figdir / "per_class_accuracy.png", bbox_inches="tight"); plt.close()

abl = res.get("ablations", {})
if abl:
    labels = ["完整混合模型"] + ["CNN", "CNN+Attention", "CNN+MambaVision"][:len(abl)]
    vals = [t["accuracy"]] + [abl[k]["test"]["accuracy"] for k in abl]
    plt.figure(figsize=(8, 5), dpi=180)
    bars = plt.bar(labels, vals, color=["#c0392b", "#7f8c8d", "#2980b9", "#27ae60"][:len(vals)])
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v*100:.1f}%",
                 ha="center", fontsize=9)
    plt.ylim(0, min(1.0, max(vals) + 0.12)); plt.grid(axis="y", alpha=0.3)
    plt.ylabel("测试集 Top-1 准确率"); plt.title("不同混合结构的消融对比")
    plt.tight_layout(); plt.savefig(figdir / "ablation.png", bbox_inches="tight"); plt.close()

# ---- 超参调优曲线（若已有 tuning.json）----
tune_path = OUT / "tuning.json"
if tune_path.exists():
    tune = json.loads(tune_path.read_text(encoding="utf-8"))
    cfgs = tune["configs"]
    plt.figure(figsize=(7.2, 4.2), dpi=180)
    palette = ["#c0392b", "#2471a3", "#1e8449", "#d68910", "#7d3c98",
               "#16a085", "#7f8c8d", "#b03a2e", "#2874a6"]
    for i, c in enumerate(sorted(cfgs, key=lambda r: -r["best_val_acc"])):
        h = c["history"]
        plt.plot([x["epoch"] for x in h], [x["val_acc"] * 100 for x in h],
                 marker="o", ms=3.5, lw=1.5, color=palette[i % len(palette)],
                 label=f"{c['tag']} (val {c['best_val_acc']*100:.1f}%)")
    fin = tune.get("final")
    if fin:
        h = fin["history"]
        plt.plot([x["epoch"] for x in h], [x["val_acc"] * 100 for x in h],
                 lw=2.2, color="black", ls="--",
                 label=f"final {fin['tag']} (val {fin['best_val_acc']*100:.1f}%)")
    plt.xlabel("Epoch"); plt.ylabel("验证集准确率（%）")
    plt.title("各超参数配置的验证准确率收敛曲线")
    plt.legend(fontsize=7.5, ncol=2, loc="lower right"); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(figdir / "tuning_curves.png", bbox_inches="tight"); plt.close()

summary = {
    "best_epoch": res["main"]["best_epoch"],
    "best_val_acc": res["main"]["best_val_acc"],
    "test_accuracy": t["accuracy"], "test_macro_f1": t["macro_f1"],
    "test_kappa": t["kappa"], "throughput": t["throughput"],
    "params_M": res["main"]["params_M"], "seconds": res["main"]["seconds"],
    "worst5": [(classes[i], float(per[i])) for i in np.argsort(per)[:5]],
    "best5": [(classes[i], float(per[i])) for i in np.argsort(per)[-5:][::-1]],
    "ablations": {k: {"val": v["best_val_acc"], "test": v["test"]["accuracy"],
                      "params_M": v["params_M"]} for k, v in abl.items()},
}
(figdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
