"""
train_run.py — 犬种分类混合模型训练与评估主程序
运行: python train_run.py --epochs 20 --ablation-epochs 6
结果输出到 ./outputs/
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, cohen_kappa_score)
from torch.utils.data import DataLoader
from torchvision import transforms as T

from dogbreed_hybrid import (DogBreedDataset, HybridDogNet, build_transforms,
                             count_params, list_samples, stratified_split)

DATA_ROOT = r"D:\Backup\Downloads\images\Images"
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loaders(batch_size=64, num_workers=2):
    samples, classes, _ = list_samples(DATA_ROOT)
    train, val, test = stratified_split(samples, seed=42)
    train_tf, eval_tf = build_transforms()
    loaders = {}
    for name, subset, tf, shuffle in [
        ("train", train, train_tf, True), ("val", val, eval_tf, False),
        ("test", test, eval_tf, False),
    ]:
        ds = DogBreedDataset(subset, tf)
        loaders[name] = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                                   num_workers=num_workers, pin_memory=True,
                                   persistent_workers=num_workers > 0,
                                   drop_last=False)
    stats = {"classes": len(classes), "total": len(samples),
             "train_pool": len(train) + len(val), "train": len(train),
             "val": len(val), "test": len(test),
             "min_per_class": min(sum(1 for s in samples if s[2] == c) for c in classes),
             "max_per_class": max(sum(1 for s in samples if s[2] == c) for c in classes)}
    return loaders, classes, stats


@torch.no_grad()
def evaluate(model, loader, device, classes, need_confusion=False):
    model.eval()
    preds, gts = [], []
    t0 = time.time()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(images)
        preds.append(logits.float().argmax(1).cpu().numpy())
        gts.append(labels.numpy())
    y_pred, y_true = np.concatenate(preds), np.concatenate(gts)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    kappa = cohen_kappa_score(y_true, y_pred)
    throughput = len(y_true) / max(time.time() - t0, 1e-6)
    out = {"accuracy": float(acc), "macro_f1": float(f1),
           "kappa": float(kappa), "throughput": float(throughput)}
    if need_confusion:
        cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
        per_class = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
        out["confusion_matrix"] = cm.tolist()
        out["per_class_accuracy"] = per_class.tolist()
        out["classification_report"] = classification_report(
            y_true, y_pred, labels=range(len(classes)),
            target_names=classes, output_dict=True, zero_division=0)
    return out, y_true, y_pred


def train_model(mode, loaders, classes, device, epochs, lr, pretrained=True,
                tag="model", patience=6):
    set_seed(42)
    model = HybridDogNet(num_classes=len(classes), mode=mode, pretrained=pretrained).to(device)
    n_params = count_params(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    warmup, total = 2, epochs
    def lr_lambda(ep):
        if ep < warmup:
            return (ep + 1) / warmup
        return 0.5 * (1 + np.cos(np.pi * (ep - warmup) / max(total - warmup, 1)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    history, best_acc, best_epoch, bad = [], -1.0, -1, 0
    ckpt = OUT / f"best_{tag}.pt"
    t_start = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        losses, correct, n = [], 0, 0
        for images, labels in loaders["train"]:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
            correct += (logits.float().argmax(1) == labels).sum().item()
            n += labels.size(0)
        scheduler.step()
        val_out, _, _ = evaluate(model, loaders["val"], device, classes)
        rec = {"epoch": ep, "train_loss": float(np.mean(losses)),
               "train_acc": correct / n, "val_acc": val_out["accuracy"],
               "val_macro_f1": val_out["macro_f1"], "lr": optimizer.param_groups[0]["lr"]}
        history.append(rec)
        print(f"[{tag}] ep {ep:02d}/{epochs} loss {rec['train_loss']:.4f} "
              f"train {rec['train_acc']:.4f} val {rec['val_acc']:.4f} "
              f"lr {rec['lr']:.2e} {time.time()-t_start:.0f}s", flush=True)
        if rec["val_acc"] > best_acc + 1e-4:
            best_acc, best_epoch, bad = rec["val_acc"], ep, 0
            torch.save({"model": model.state_dict(), "epoch": ep,
                        "mode": mode, "classes": classes}, ckpt)
        else:
            bad += 1
            if bad >= patience:
                print(f"[{tag}] early stop at epoch {ep}", flush=True)
                break
    print(f"[{tag}] best val acc {best_acc:.4f} @ epoch {best_epoch}", flush=True)
    return {"history": history, "best_val_acc": float(best_acc),
            "best_epoch": best_epoch, "params_M": n_params,
            "seconds": time.time() - t_start, "checkpoint": str(ckpt)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--ablation-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "| torch", torch.__version__, flush=True)
    loaders, classes, stats = make_loaders(args.batch_size, args.workers)
    print("data stats:", stats, flush=True)
    results = {"setup": {"device": str(device), "torch": torch.__version__,
                         "epochs": args.epochs, "ablation_epochs": args.ablation_epochs,
                         "batch_size": args.batch_size, "lr": args.lr,
                         "seed": 42, "optimizer": "AdamW wd=0.05",
                         "criterion": "CrossEntropy(ls=0.1)", "amp": "bfloat16"},
               "data": stats, "classes": classes}

    # ---------------- 主实验 ----------------
    main_info = train_model("full", loaders, classes, device, args.epochs, args.lr,
                            tag="full")
    state = torch.load(main_info["checkpoint"], map_location=device, weights_only=False)
    model = HybridDogNet(len(classes), "full", pretrained=False).to(device)
    model.load_state_dict(state["model"])
    test_out, y_true, y_pred = evaluate(model, loaders["test"], device, classes,
                                        need_confusion=True)
    results["main"] = main_info
    results["main"]["test"] = test_out
    results["y_true"] = y_true.tolist()
    results["y_pred"] = y_pred.tolist()
    print("MAIN TEST:", {k: round(v, 4) for k, v in test_out.items()
                         if isinstance(v, float)}, flush=True)
    torch.save(model.state_dict(), OUT / "final_full_weights.pt")

    # ---------------- 消融实验 ----------------
    if not args.skip_ablation:
        ablations = {}
        for mode in ["cnn", "cnn_attn", "cnn_mamba"]:
            info = train_model(mode, loaders, classes, device, args.ablation_epochs,
                               args.lr, tag=mode, patience=99)
            s = torch.load(info["checkpoint"], map_location=device, weights_only=False)
            m = HybridDogNet(len(classes), mode, pretrained=False).to(device)
            m.load_state_dict(s["model"])
            out, _, _ = evaluate(m, loaders["test"], device, classes)
            info["test"] = out
            ablations[mode] = info
            print(f"ABLATION {mode} test acc {out['accuracy']:.4f}", flush=True)
            del m
            torch.cuda.empty_cache()
        results["ablations"] = ablations

    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print("saved:", OUT / "results.json", flush=True)


if __name__ == "__main__":
    main()
