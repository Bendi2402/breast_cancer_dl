"""
Step 6b: Build Multimodal FAISS Visual Atlas (7,909 Slides) & Evaluate Grounded RAG
-----------------------------------------------------------------------------------
1. Extracts L2-normalized 288-D fused embeddings for ALL 7,909 BreaKHis slides
   using our distilled V2 MobileNetV3-Large Student.
2. Builds `faiss.IndexFlatIP` (exact cosine similarity) and saves the atlas.
3. Benchmarks FAISS query speed (ms) vs. NumPy brute-force linear scan (ms).
4. Evaluates STRICT Cross-Patient (P_query != P_match) Top-3 Retrieval Concordance
   on all 1,621 unseen Fold 0 validation slides.
5. Prints a real generated ACR BI-RADS Pathology Report on an unseen patient!
"""

import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import BreaKHisDataset, NUCLEAR_COLS
from models import DualBranchPathologyNet
from knowledge_graph import generate_clinical_report

BASE_DIR = Path(r"C:\Users\bened\.gemini\antigravity\scratch\breast_cancer_v2")
DATA_CSV = BASE_DIR / "data" / "processed" / "folds_with_nuclei.csv"
STUDENT_CKPT = BASE_DIR / "checkpoints" / "student_fold0.pt"
ATLAS_INDEX = BASE_DIR / "data" / "processed" / "faiss_atlas.index"
ATLAS_META = BASE_DIR / "data" / "processed" / "atlas_metadata.json"
OUT_SUMMARY = BASE_DIR / "outputs" / "rag_atlas_eval.json"
SAMPLE_REPORT = BASE_DIR / "outputs" / "sample_clinical_report.txt"
SUBTYPE_CODES = ["A", "F", "PT", "TA", "DC", "LC", "MC", "PC"]


@torch.no_grad()
def extract_all_embeddings(df, ckpt, device):
    nuc_mean = np.array(ckpt["nuc_mean"], dtype=np.float32)
    nuc_std = np.array(ckpt["nuc_std"], dtype=np.float32)
    ds = BreaKHisDataset(df, nuc_mean, nuc_std, is_train=False)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    model = DualBranchPathologyNet(ckpt["backbone"], tab_dim=10, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    embs, p_mals, p8s = [], [], []
    for imgs, tabs, _, _, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        tabs = tabs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            bin_l, _, _, probs_8, z_fused = model(imgs, tabs)
            p_mal = torch.softmax(bin_l, dim=1)[:, 1]
        embs.append(z_fused.float().cpu().numpy())
        p_mals.append(p_mal.float().cpu().numpy())
        p8s.append(probs_8.float().cpu().numpy())

    embs = np.concatenate(embs, axis=0).astype("float32")
    faiss.normalize_L2(embs)
    return embs, np.concatenate(p_mals, axis=0), np.concatenate(p8s, axis=0)


def query_cross_patient(index, metadata, q_vec, query_patient_id, top_k=3):
    q = q_vec.astype("float32").reshape(1, -1)
    scores, idxs = index.search(q, 150)  # fetch enough to skip all same-patient tiles
    peers = []
    seen_patients = {query_patient_id}
    for sc, idx in zip(scores[0], idxs[0]):
        item = metadata[int(idx)]
        # Enforce strict cross-patient independence (and distinct peer patients!)
        if item["patient_id"] not in seen_patients:
            peers.append({
                "filename": item["filename"],
                "patient_id": item["patient_id"],
                "binary_label": item["binary_label"],
                "subtype_code": item["subtype_code"],
                "cosine_sim": float(sc),
            })
            seen_patients.add(item["patient_id"])
        if len(peers) == top_k:
            break
    return peers


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(DATA_CSV)
    ckpt = torch.load(STUDENT_CKPT, map_location=device, weights_only=False)

    t0 = time.time()
    print(f"Extracting 288-D embeddings for all {len(df)} BreaKHis slides using V2 Student...")
    embs, p_mals, p8s = extract_all_embeddings(df, ckpt, device)
    print(f"Extracted {embs.shape} L2-normalized embeddings in {time.time()-t0:.1f}s!")

    # Build FAISS IndexFlatIP (exact cosine similarity on unit vectors)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    faiss.write_index(index, str(ATLAS_INDEX))

    metadata = []
    for i, row in df.iterrows():
        metadata.append({
            "filename": row["filename"],
            "filepath": row["filepath"],
            "patient_id": row["patient_id"],
            "binary_label": int(row["binary_label"]),
            "subtype_code": row["subtype_code"],
            "subtype_id": int(row["subtype_id"]),
            "magnification": int(row["magnification"]),
            "fold": int(row["fold"]),
        })
    with open(ATLAS_META, "w") as f:
        json.dump(metadata, f)

    atlas_mb = ATLAS_INDEX.stat().st_size / (1024 * 1024)
    print(f"[PASS] Saved FAISS Visual Atlas: {ATLAS_INDEX} ({atlas_mb:.2f} MB, {index.ntotal} vectors)")

    # Benchmark FAISS IndexFlatIP vs NumPy brute-force linear scan
    q_sample = embs[0:1]
    for _ in range(20):
        index.search(q_sample, 10)
    t0 = time.perf_counter()
    for _ in range(500):
        index.search(q_sample, 10)
    faiss_ms = (time.perf_counter() - t0) * 1000 / 500

    t0 = time.perf_counter()
    for _ in range(200):
        _ = np.argsort(-(embs @ q_sample.T).ravel())[:10]
    numpy_ms = (time.perf_counter() - t0) * 1000 / 200
    speedup = numpy_ms / max(faiss_ms, 1e-6)

    # Evaluate STRICT cross-patient retrieval on all unseen Fold 0 validation slides
    val_idxs = df.index[df["fold"] == 0].tolist()
    bin_top3_hit, sub_top3_hit, bin_maj_hit = 0, 0, 0
    top1_sims = []

    for idx in val_idxs:
        row = df.iloc[idx]
        peers = query_cross_patient(index, metadata, embs[idx], row["patient_id"], top_k=3)
        top1_sims.append(peers[0]["cosine_sim"])
        peer_bins = [p["binary_label"] for p in peers]
        peer_subs = [p["subtype_code"] for p in peers]
        if int(row["binary_label"]) in peer_bins:
            bin_top3_hit += 1
        if (sum(peer_bins) >= 2) == (int(row["binary_label"]) == 1):
            bin_maj_hit += 1
        if row["subtype_code"] in peer_subs:
            sub_top3_hit += 1

    n_val = len(val_idxs)
    summary = {
        "indexed_slides": int(index.ntotal),
        "embedding_dim": int(embs.shape[1]),
        "atlas_size_mb": round(atlas_mb, 2),
        "faiss_query_ms": round(faiss_ms, 3),
        "numpy_linear_ms": round(numpy_ms, 3),
        "speedup_vs_numpy": round(speedup, 1),
        "unseen_val_slides": n_val,
        "cross_patient_binary_majority_acc": round(bin_maj_hit / n_val * 100, 2),
        "cross_patient_binary_top3_acc": round(bin_top3_hit / n_val * 100, 2),
        "cross_patient_8class_top3_concordance": round(sub_top3_hit / n_val * 100, 2),
        "mean_top1_cosine_sim": round(float(np.mean(top1_sims)), 4),
    }

    print("\n=== MULTIMODAL FAISS VISUAL ATLAS BENCHMARK (UNSEEN FOLD 0 PATIENTS) ===")
    print(f"FAISS IndexFlatIP Query Latency : {summary['faiss_query_ms']:.3f} ms vs NumPy {summary['numpy_linear_ms']:.3f} ms ({summary['speedup_vs_numpy']:.1f}x faster!)")
    print(f"Cross-Patient Binary Majority   : {summary['cross_patient_binary_majority_acc']:.2f}%")
    print(f"Cross-Patient 8-Class Top-3 Hit : {summary['cross_patient_8class_top3_concordance']:.2f}%")
    print(f"Mean Top-1 Cosine Similarity    : {summary['mean_top1_cosine_sim']:.4f}")

    # Generate a real clinical report on an unseen malignant validation slide (200X)
    demo_idx = df.index[(df["fold"] == 0) & (df["magnification"] == 200) & (df["subtype_code"] == "DC")][0]
    demo_row = df.iloc[demo_idx]
    demo_peers = query_cross_patient(index, metadata, embs[demo_idx], demo_row["patient_id"], top_k=3)
    pred_sub_idx = int(np.argmax(p8s[demo_idx]))
    nuc_stats = {col: float(demo_row[col]) for col in NUCLEAR_COLS}
    report_txt = generate_clinical_report(
        patient_id=demo_row["patient_id"],
        subtype_code=SUBTYPE_CODES[pred_sub_idx],
        p_mal=float(p_mals[demo_idx]),
        subtype_conf=float(p8s[demo_idx, pred_sub_idx]),
        nuc_stats=nuc_stats,
        faiss_peers=demo_peers,
    )
    print("\n" + report_txt)

    with open(SAMPLE_REPORT, "w") as f:
        f.write(report_txt)
    with open(OUT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
