"""
Step 4c: Train Upgraded Dual-Branch Teacher (ConvNeXt-Tiny + 6-D Nuclear Fusion)
--------------------------------------------------------------------------------
Optimized for NVIDIA RTX 3050 (4 GB VRAM):
  - AMP FP16 (torch.amp.autocast) + GradScaler
  - batch_size=16 x grad_accum=4 (= effective batch 64, ~2.4 GB VRAM)
  - Logit-Adjusted Cross-Entropy (tau=0.5) on conditional 4-class heads to
    defeat BreaKHis long-tailed class imbalance (Ductal vs rare subtypes!)
  - Patient-level evaluation after every epoch (zero patient leakage!)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
    recall_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import BreaKHisDataset, compute_nuclear_scaler
from models import DualBranchPathologyNet, count_params

BASE_DIR = Path(r"C:\Users\bened\.gemini\antigravity\scratch\breast_cancer_v2")
DATA_CSV = BASE_DIR / "data" / "processed" / "folds_with_nuclei.csv"
CKPT_DIR = BASE_DIR / "checkpoints"
OUT_DIR = BASE_DIR / "outputs"
SUBTYPE_NAMES = ["A", "F", "PT", "TA", "DC", "LC", "MC", "PC"]


class HierarchicalLogitAdjustedLoss(nn.Module):
    """
    Joint loss for Two-Stage Hierarchical (2 + 4 + 4) Head:
      1. Class-balanced Binary Cross-Entropy (label smoothing 0.05)
      2. Logit-Adjusted CE on Benign 4-class head (for benign samples only)
      3. Logit-Adjusted CE on Malignant 4-class head (for malignant samples only)
    Logit Adjustment (Menon et al., ICLR 2021): adds tau * log(prior) during
    training so rare subtypes receive stronger gradients than dominant Ductal Ca.
    """
    def __init__(self, train_df: pd.DataFrame, tau: float = 0.5, device: str = "cuda"):
        super().__init__()
        self.tau = tau

        # Binary inverse-frequency weights
        bin_counts = np.bincount(train_df["binary_label"].values, minlength=2).astype(np.float32)
        bin_w = bin_counts.sum() / (2.0 * np.maximum(bin_counts, 1.0))
        self.bin_ce = nn.CrossEntropyLoss(
            weight=torch.tensor(bin_w, device=device), label_smoothing=0.05
        )

        # Conditional 4-class priors for Logit Adjustment
        ben_counts = np.bincount(
            train_df.loc[train_df["binary_label"] == 0, "subtype_id"].values, minlength=4
        ).astype(np.float32)
        ben_prior = np.maximum(ben_counts, 1.0) / np.maximum(ben_counts.sum(), 1.0)

        mal_counts = np.bincount(
            train_df.loc[train_df["binary_label"] == 1, "subtype_id"].values - 4, minlength=4
        ).astype(np.float32)
        mal_prior = np.maximum(mal_counts, 1.0) / np.maximum(mal_counts.sum(), 1.0)

        self.register_buffer("ben_adj", torch.tensor(tau * np.log(ben_prior + 1e-8), device=device))
        self.register_buffer("mal_adj", torch.tensor(tau * np.log(mal_prior + 1e-8), device=device))

    def forward(self, bin_logits, ben_logits, mal_logits, y_bin, y_sub):
        loss_bin = self.bin_ce(bin_logits, y_bin)

        ben_mask = (y_bin == 0)
        if ben_mask.any():
            ce_ben = F.cross_entropy(
                ben_logits[ben_mask] + self.ben_adj, y_sub[ben_mask],
                reduction="none", label_smoothing=0.05
            )
            pt_ben = torch.exp(-ce_ben)
            loss_ben = (((1.0 - pt_ben) ** 1.5) * ce_ben).mean()
        else:
            loss_ben = bin_logits.sum() * 0.0

        mal_mask = (y_bin == 1)
        if mal_mask.any():
            ce_mal = F.cross_entropy(
                mal_logits[mal_mask] + self.mal_adj, y_sub[mal_mask] - 4,
                reduction="none", label_smoothing=0.05
            )
            pt_mal = torch.exp(-ce_mal)
            loss_mal = (((1.0 - pt_mal) ** 1.5) * ce_mal).mean()
        else:
            loss_mal = bin_logits.sum() * 0.0

        return loss_bin + 1.0 * (loss_ben + loss_mal)


@torch.no_grad()
def evaluate_patient_level(model, loader, device):
    model.eval()
    rows = []
    for imgs, tabs, y_bin, y_sub, pids in loader:
        imgs = imgs.to(device, non_blocking=True)
        tabs = tabs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            bin_logits, _, _, probs_8, _ = model(imgs, tabs)
        p_mal = F.softmax(bin_logits, dim=1)[:, 1].cpu().numpy()
        p8 = probs_8.cpu().numpy()
        for i in range(len(pids)):
            row = {
                "patient_id": pids[i],
                "y_bin": int(y_bin[i]),
                "y_sub": int(y_sub[i]),
                "p_mal": float(p_mal[i]),
            }
            for k in range(8):
                row[f"p{k}"] = float(p8[i, k])
            rows.append(row)

    df_pred = pd.DataFrame(rows)
    # Aggregate tile predictions -> patient-level decision
    pat = df_pred.groupby("patient_id").agg(
        y_bin=("y_bin", "first"),
        y_sub=("y_sub", "first"),
        p_mal=("p_mal", "mean"),
        **{f"p{k}": (f"p{k}", "mean") for k in range(8)},
    )

    y_bin_true = pat["y_bin"].values
    p_mal_mean = pat["p_mal"].values
    y_bin_pred = (p_mal_mean >= 0.5).astype(int)

    bin_acc = accuracy_score(y_bin_true, y_bin_pred)
    bin_auc = roc_auc_score(y_bin_true, p_mal_mean)
    sens = recall_score(y_bin_true, y_bin_pred, pos_label=1, zero_division=0)
    spec = recall_score(y_bin_true, y_bin_pred, pos_label=0, zero_division=0)

    y_sub_true = pat["y_sub"].values
    y_sub_pred = np.argmax(pat[[f"p{k}" for k in range(8)]].values, axis=1)
    sub_acc = accuracy_score(y_sub_true, y_sub_pred)
    sub_f1 = f1_score(y_sub_true, y_sub_pred, average="macro", zero_division=0)

    return {
        "patients": len(pat),
        "bin_acc": float(bin_acc),
        "bin_auc": float(bin_auc),
        "sens": float(sens),
        "spec": float(spec),
        "sub_acc": float(sub_acc),
        "sub_macro_f1": float(sub_f1),
        "y_sub_true": y_sub_true,
        "y_sub_pred": y_sub_pred,
    }


def save_eval_plot(history, best_metrics, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    epochs = [h["epoch"] for h in history]
    axes[0].plot(epochs, [h["bin_acc"] * 100 for h in history], "o-", label="Binary Patient Acc (%)")
    axes[0].plot(epochs, [h["sub_acc"] * 100 for h in history], "s-", label="8-Class Patient Acc (%)")
    axes[0].axhline(91.46, color="gray", linestyle="--", alpha=0.7, label="V1 Teacher Binary (91.46%)")
    axes[0].axhline(47.61, color="red", linestyle=":", alpha=0.7, label="V1 Teacher 8-Class (47.61%)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Patient-Level Accuracy (%)")
    axes[0].set_title("V2 ConvNeXt-Tiny Teacher Training Progress (Fold 0)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    cm = confusion_matrix(best_metrics["y_sub_true"], best_metrics["y_sub_pred"], labels=list(range(8)))
    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xticks(range(8))
    axes[1].set_yticks(range(8))
    axes[1].set_xticklabels(SUBTYPE_NAMES)
    axes[1].set_yticklabels(SUBTYPE_NAMES)
    axes[1].set_xlabel("Predicted Subtype")
    axes[1].set_ylabel("True Subtype")
    axes[1].set_title(f"Best 8-Class Patient Confusion Matrix ({best_metrics['sub_acc']*100:.1f}%)")
    for r in range(8):
        for c in range(8):
            if cm[r, c] > 0:
                axes[1].text(c, r, str(cm[r, c]), ha="center", va="center",
                             color="white" if cm[r, c] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--backbone", type=str, default="convnext_tiny.fb_in22k_ft_in1k")
    parser.add_argument("--resume_ckpt", type=str, default="")
    parser.add_argument("--balanced_sampler", action="store_true")
    parser.add_argument("--out_suffix", type=str, default="")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(DATA_CSV)
    tr_df = df[df["fold"] != args.fold].reset_index(drop=True)
    va_df = df[df["fold"] == args.fold].reset_index(drop=True)
    nuc_mean, nuc_std = compute_nuclear_scaler(tr_df)

    tr_ds = BreaKHisDataset(tr_df, nuc_mean, nuc_std, is_train=True)
    va_ds = BreaKHisDataset(va_df, nuc_mean, nuc_std, is_train=False)

    if args.balanced_sampler:
        sub_counts = np.bincount(tr_df["subtype_id"].values, minlength=8).astype(np.float64)
        class_w = 1.0 / np.sqrt(np.maximum(sub_counts, 1.0))
        sample_w = class_w[tr_df["subtype_id"].values]
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_w).double(),
            num_samples=len(tr_ds),
            replacement=True,
        )
        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler,
                               num_workers=4, pin_memory=True, drop_last=True)
        print("Using Square-Root Class-Balanced WeightedRandomSampler!")
    else:
        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=4, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=32, shuffle=False,
                           num_workers=4, pin_memory=True)

    model = DualBranchPathologyNet(args.backbone, tab_dim=10, pretrained=(not bool(args.resume_ckpt)), dropout=0.3).to(device)
    if args.resume_ckpt:
        ckpt = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"Loaded starting weights from: {args.resume_ckpt}")
    print(f"Teacher: {args.backbone} | Params: {count_params(model):.2f}M | Device: {device}")
    print(f"Fold {args.fold}: Train={len(tr_ds)} tiles ({tr_df['patient_id'].nunique()} pats) | "
          f"Val={len(va_ds)} tiles ({va_df['patient_id'].nunique()} pats)")

    criterion = HierarchicalLogitAdjustedLoss(tr_df, tau=args.tau, device=device)

    # Lower LR when refining from a converged checkpoint
    bb_lr = 3e-5 if args.resume_ckpt else 1e-4
    hd_lr = 3e-4 if args.resume_ckpt else 5e-4
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": bb_lr, "weight_decay": 1e-2},
        {"params": list(model.vis_proj.parameters()) +
                   list(model.nuc_proj.parameters()) +
                   list(model.head.parameters()), "lr": hd_lr, "weight_decay": 1e-2},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_metrics = None
    history = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, (imgs, tabs, y_bin, y_sub, _) in enumerate(tr_loader, 1):
            imgs = imgs.to(device, non_blocking=True)
            tabs = tabs.to(device, non_blocking=True)
            y_bin = y_bin.to(device, non_blocking=True)
            y_sub = y_sub.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                bin_l, ben_l, mal_l, _, _ = model(imgs, tabs)
                loss = criterion(bin_l, ben_l, mal_l, y_bin, y_sub) / args.grad_accum

            scaler.scale(loss).backward()
            running_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        train_loss = running_loss / len(tr_loader)
        m = evaluate_patient_level(model, va_loader, device)
        ep_time = time.time() - t_ep

        # Combined selection score: Binary Acc + 8-Class Acc + Rare-Class Macro-F1
        score = 0.35 * m["bin_acc"] + 0.35 * m["sub_acc"] + 0.30 * m["sub_macro_f1"]
        tag = ""
        if score > best_score:
            best_score = score
            best_metrics = m
            torch.save({
                "model_state": model.state_dict(),
                "backbone": args.backbone,
                "nuc_mean": nuc_mean.tolist(),
                "nuc_std": nuc_std.tolist(),
                "metrics": {k: v for k, v in m.items() if not isinstance(v, np.ndarray)},
            }, CKPT_DIR / f"teacher_fold{args.fold}{args.out_suffix}.pt")
            tag = " *BEST*"

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "bin_acc": m["bin_acc"],
            "bin_auc": m["bin_auc"],
            "sens": m["sens"],
            "spec": m["spec"],
            "sub_acc": m["sub_acc"],
            "sub_macro_f1": m["sub_macro_f1"],
        })
        print(
            f"Ep {epoch:02d}/{args.epochs} ({ep_time:4.1f}s) | Loss {train_loss:.4f} | "
            f"BinAcc {m['bin_acc']*100:5.2f}% (AUC {m['bin_auc']:.4f}, Sens {m['sens']*100:5.1f}%, Spec {m['spec']*100:5.1f}%) | "
            f"8-ClsAcc {m['sub_acc']*100:5.2f}% (MacroF1 {m['sub_macro_f1']*100:5.1f}%){tag}",
            flush=True,
        )

    total_min = (time.time() - t_start) / 60.0
    print(f"\nFinished Fold {args.fold} in {total_min:.2f} min!")
    print(f"BEST Fold {args.fold} -> Binary Acc: {best_metrics['bin_acc']*100:.2f}% | "
          f"AUC: {best_metrics['bin_auc']:.4f} | Sens: {best_metrics['sens']*100:.1f}% | "
          f"Spec: {best_metrics['spec']*100:.1f}% | 8-Class Acc: {best_metrics['sub_acc']*100:.2f}% | "
          f"Macro-F1: {best_metrics['sub_macro_f1']*100:.1f}%")

    save_eval_plot(history, best_metrics, OUT_DIR / f"teacher_fold{args.fold}{args.out_suffix}_eval.png")
    with open(OUT_DIR / f"teacher_fold{args.fold}{args.out_suffix}_history.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
