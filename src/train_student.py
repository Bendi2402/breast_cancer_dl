"""
Step 5: Knowledge Distillation (ConvNeXt-Tiny Teacher -> MobileNetV3 Edge Student)
        + Static ONNX Export + Latency/FPS Benchmark
----------------------------------------------------------------------------------
Distills our balanced 82.35% / 83.5% Macro-F1 Teacher into a compact Edge Student
using a 3-part compound loss:
  1. Hard Balanced Hierarchical Logit-Adjusted Focal Loss (alpha = 0.4)
  2. Soft-Target KL Divergence at T = 4.0 on Binary + Conditional 4-Class heads
  3. Cosine Feature Alignment (1 - cos_sim(z_s, z_t)) on the 288-D bottleneck
     (directly optimizes the embedding space for Step 6 FAISS Cosine Search!)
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
import onnx
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from dataset import BreaKHisDataset, compute_nuclear_scaler
from models import DualBranchPathologyNet, count_params
from train_teacher import HierarchicalLogitAdjustedLoss, evaluate_patient_level, SUBTYPE_NAMES

BASE_DIR = Path(r"C:\Users\bened\.gemini\antigravity\scratch\breast_cancer_v2")
DATA_CSV = BASE_DIR / "data" / "processed" / "folds_with_nuclei.csv"
CKPT_DIR = BASE_DIR / "checkpoints"
OUT_DIR = BASE_DIR / "outputs"


def kl_soft_loss(s_logits: torch.Tensor, t_logits: torch.Tensor, T: float = 4.0) -> torch.Tensor:
    p_s = F.log_softmax(s_logits / T, dim=1)
    p_t = F.softmax(t_logits / T, dim=1)
    return F.kl_div(p_s, p_t, reduction="batchmean") * (T * T)


class MultiHeadDistillationLoss(nn.Module):
    def __init__(self, train_df: pd.DataFrame, alpha: float = 0.4, beta: float = 0.25,
                 temperature: float = 4.0, tau: float = 1.0, device: str = "cuda"):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.T = temperature
        self.hard_loss = HierarchicalLogitAdjustedLoss(train_df, tau=tau, device=device)

    def forward(self, s_out, t_out, y_bin, y_sub):
        s_bin, s_ben, s_mal, _, s_z = s_out
        t_bin, t_ben, t_mal, _, t_z = t_out

        # 1. Hard balanced hierarchical loss
        l_hard = self.hard_loss(s_bin, s_ben, s_mal, y_bin, y_sub)

        # 2. Soft-target KL divergence on binary + conditional 4-class heads
        l_kl = kl_soft_loss(s_bin, t_bin, self.T)
        ben_mask = (y_bin == 0)
        if ben_mask.any():
            l_kl = l_kl + 0.5 * kl_soft_loss(s_ben[ben_mask], t_ben[ben_mask], self.T)
        mal_mask = (y_bin == 1)
        if mal_mask.any():
            l_kl = l_kl + 0.5 * kl_soft_loss(s_mal[mal_mask], t_mal[mal_mask], self.T)

        # 3. Cosine similarity alignment on 288-D fused bottleneck (ideal for FAISS!)
        l_feat = (1.0 - F.cosine_similarity(s_z, t_z.detach(), dim=1)).mean()

        return self.alpha * l_hard + (1.0 - self.alpha) * l_kl + self.beta * l_feat


class ONNXExportWrapper(nn.Module):
    """Clean static-graph wrapper returning (probs_bin, probs_8, z_fused)."""
    def __init__(self, model: DualBranchPathologyNet):
        super().__init__()
        self.model = model

    def forward(self, img: torch.Tensor, tab: torch.Tensor):
        bin_logits, _, _, probs_8, z_fused = self.model(img, tab)
        probs_bin = F.softmax(bin_logits, dim=1)
        return probs_bin, probs_8, z_fused


def export_and_benchmark_onnx(teacher, student, onnx_path: Path, device: str):
    student_cpu = student.to("cpu").eval()
    wrapper = ONNXExportWrapper(student_cpu).eval()
    dummy_img = torch.randn(1, 3, 224, 224)
    dummy_tab = torch.randn(1, 10)

    torch.onnx.export(
        wrapper,
        (dummy_img, dummy_tab),
        str(onnx_path),
        input_names=["input_image", "input_nuclear_tab"],
        output_names=["probs_binary", "probs_8class", "embedding_288d"],
        opset_version=13,
        do_constant_folding=True,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    onnx_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"\n[PASS] Exported & verified static ONNX model: {onnx_path} ({onnx_mb:.2f} MB)")

    # Benchmark 1: Teacher GPU FP16
    teacher.eval()
    t_img = dummy_img.to(device)
    t_tab = dummy_tab.to(device)
    with torch.no_grad():
        for _ in range(20):
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                teacher(t_img, t_tab)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                teacher(t_img, t_tab)
        if device == "cuda":
            torch.cuda.synchronize()
        teacher_ms = (time.perf_counter() - t0) * 1000 / 100

    # Benchmark 2: Student GPU FP16
    student_gpu = student.to(device).eval()
    with torch.no_grad():
        for _ in range(20):
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                student_gpu(t_img, t_tab)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                student_gpu(t_img, t_tab)
        if device == "cuda":
            torch.cuda.synchronize()
        student_gpu_ms = (time.perf_counter() - t0) * 1000 / 200

    # Benchmark 3: Student ONNX Runtime CPU
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    np_img = dummy_img.numpy()
    np_tab = dummy_tab.numpy()
    for _ in range(15):
        sess.run(None, {"input_image": np_img, "input_nuclear_tab": np_tab})
    t0 = time.perf_counter()
    for _ in range(100):
        sess.run(None, {"input_image": np_img, "input_nuclear_tab": np_tab})
    onnx_cpu_ms = (time.perf_counter() - t0) * 1000 / 100

    bench = {
        "teacher_params_m": round(count_params(teacher), 2),
        "student_params_m": round(count_params(student), 2),
        "compression_ratio": round(count_params(teacher) / count_params(student), 2),
        "onnx_size_mb": round(onnx_mb, 2),
        "teacher_gpu_fp16_ms": round(teacher_ms, 2),
        "teacher_gpu_fp16_fps": round(1000.0 / teacher_ms, 1),
        "student_gpu_fp16_ms": round(student_gpu_ms, 2),
        "student_gpu_fp16_fps": round(1000.0 / student_gpu_ms, 1),
        "student_onnx_cpu_ms": round(onnx_cpu_ms, 2),
        "student_onnx_cpu_fps": round(1000.0 / onnx_cpu_ms, 1),
    }
    print("\n=== REAL HARDWARE LATENCY & SIZE BENCHMARK (BATCH 1, 224x224) ===")
    print(f"Teacher (ConvNeXt-Tiny, {bench['teacher_params_m']}M) GPU FP16 : {bench['teacher_gpu_fp16_ms']:.2f} ms ({bench['teacher_gpu_fp16_fps']:.1f} FPS)")
    print(f"Student (MobileNetV3-L, {bench['student_params_m']}M) GPU FP16 : {bench['student_gpu_fp16_ms']:.2f} ms ({bench['student_gpu_fp16_fps']:.1f} FPS)")
    print(f"Student ONNX Runtime (CPU Only, {bench['onnx_size_mb']} MB)    : {bench['student_onnx_cpu_ms']:.2f} ms ({bench['student_onnx_cpu_fps']:.1f} FPS)")
    return bench


def save_student_plot(history, best_metrics, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    epochs = [h["epoch"] for h in history]
    axes[0].plot(epochs, [h["bin_acc"] * 100 for h in history], "o-", label="V2 Student Binary Acc (%)")
    axes[0].plot(epochs, [h["sub_acc"] * 100 for h in history], "s-", label="V2 Student 8-Class Acc (%)")
    axes[0].plot(epochs, [h["sub_macro_f1"] * 100 for h in history], "^-", label="V2 Student Macro-F1 (%)")
    axes[0].axhline(57.68, color="red", linestyle=":", alpha=0.8, label="V1 Student 8-Class (57.68%)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("V2 MobileNetV3-Large Distilled Student (Fold 0)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    cm = confusion_matrix(best_metrics["y_sub_true"], best_metrics["y_sub_pred"], labels=list(range(8)))
    im = axes[1].imshow(cm, cmap="Greens")
    axes[1].set_xticks(range(8))
    axes[1].set_yticks(range(8))
    axes[1].set_xticklabels(SUBTYPE_NAMES)
    axes[1].set_yticklabels(SUBTYPE_NAMES)
    axes[1].set_xlabel("Predicted Subtype")
    axes[1].set_ylabel("True Subtype")
    axes[1].set_title(f"V2 Student 8-Class Confusion Matrix ({best_metrics['sub_acc']*100:.1f}%)")
    for r in range(8):
        for c in range(8):
            if cm[r, c] > 0:
                axes[1].text(c, r, str(cm[r, c]), ha="center", va="center",
                             color="white" if cm[r, c] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--student_backbone", type=str, default="mobilenetv3_large_100")
    parser.add_argument("--teacher_ckpt", type=str,
                        default=str(CKPT_DIR / "teacher_fold0_balanced.pt"))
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

    # Square-root balanced sampler (same winning trick from Step 4B!)
    sub_counts = np.bincount(tr_df["subtype_id"].values, minlength=8).astype(np.float64)
    sample_w = (1.0 / np.sqrt(np.maximum(sub_counts, 1.0)))[tr_df["subtype_id"].values]
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_w).double(),
        num_samples=len(tr_ds),
        replacement=True,
    )
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler,
                           num_workers=4, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=32, shuffle=False,
                           num_workers=4, pin_memory=True)

    # Load frozen balanced Teacher
    t_ckpt = torch.load(args.teacher_ckpt, map_location=device, weights_only=False)
    teacher = DualBranchPathologyNet(t_ckpt["backbone"], tab_dim=10, pretrained=False).to(device)
    teacher.load_state_dict(t_ckpt["model_state"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Initialize compact Edge Student
    student = DualBranchPathologyNet(args.student_backbone, tab_dim=10, pretrained=True, dropout=0.25).to(device)
    print(f"Frozen Teacher: {t_ckpt['backbone']} ({count_params(teacher):.2f}M)")
    print(f"Edge Student  : {args.student_backbone} ({count_params(student):.2f}M) | "
          f"Compression: {count_params(teacher)/count_params(student):.2f}x smaller!")

    criterion = MultiHeadDistillationLoss(tr_df, alpha=0.4, beta=0.25, temperature=4.0, tau=1.0, device=device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=5e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_score = -1.0
    best_metrics = None
    history = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        student.train()
        running_loss = 0.0

        for imgs, tabs, y_bin, y_sub, _ in tr_loader:
            imgs = imgs.to(device, non_blocking=True)
            tabs = tabs.to(device, non_blocking=True)
            y_bin = y_bin.to(device, non_blocking=True)
            y_sub = y_sub.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    t_out = teacher(imgs, tabs)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                s_out = student(imgs, tabs)
                loss = criterion(s_out, t_out, y_bin, y_sub)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()

        scheduler.step()
        train_loss = running_loss / len(tr_loader)
        m = evaluate_patient_level(student, va_loader, device)
        ep_time = time.time() - t_ep

        score = 0.35 * m["bin_acc"] + 0.35 * m["sub_acc"] + 0.30 * m["sub_macro_f1"]
        tag = ""
        if score > best_score:
            best_score = score
            best_metrics = m
            torch.save({
                "model_state": student.state_dict(),
                "backbone": args.student_backbone,
                "nuc_mean": nuc_mean.tolist(),
                "nuc_std": nuc_std.tolist(),
                "metrics": {k: v for k, v in m.items() if not isinstance(v, np.ndarray)},
            }, CKPT_DIR / f"student_fold{args.fold}.pt")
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

    print(f"\nStudent distillation finished in {(time.time()-t_start)/60.0:.2f} min!")
    print(f"BEST Student Fold {args.fold} -> Binary Acc: {best_metrics['bin_acc']*100:.2f}% | "
          f"AUC: {best_metrics['bin_auc']:.4f} | 8-Class Acc: {best_metrics['sub_acc']*100:.2f}% | "
          f"Macro-F1: {best_metrics['sub_macro_f1']*100:.1f}%")

    # Reload best student weights for ONNX export & benchmarking
    best_ckpt = torch.load(CKPT_DIR / f"student_fold{args.fold}.pt", map_location="cpu", weights_only=False)
    student.load_state_dict(best_ckpt["model_state"])
    bench = export_and_benchmark_onnx(teacher, student, CKPT_DIR / f"student_fold{args.fold}.onnx", device)

    save_student_plot(history, best_metrics, OUT_DIR / f"student_fold{args.fold}_eval.png")
    with open(OUT_DIR / f"student_fold{args.fold}_summary.json", "w") as f:
        json.dump({"best_metrics": best_ckpt["metrics"], "benchmark": bench, "history": history}, f, indent=2)


if __name__ == "__main__":
    main()
