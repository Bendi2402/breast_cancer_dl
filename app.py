"""
Step 7: Interactive Live Demo App (Streamlit + Static ONNX + FAISS + WHO Knowledge Graph)
-----------------------------------------------------------------------------------------
Run locally with:
    python -m streamlit run app.py
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import faiss
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from dataset import IMAGENET_MEAN, IMAGENET_STD, MAG_LIST, NUCLEAR_COLS, compute_nuclear_scaler
from nuclear_features import segment_and_measure
from knowledge_graph import SUBTYPE_META, evaluate_differential_rules, map_birads_and_nottingham, generate_clinical_report

DATA_CSV = BASE_DIR / "data" / "processed" / "folds_with_nuclei.csv"
ONNX_PATH = BASE_DIR / "checkpoints" / "student_fold0.onnx"
ATLAS_INDEX = BASE_DIR / "data" / "processed" / "faiss_atlas.index"
ATLAS_META = BASE_DIR / "data" / "processed" / "atlas_metadata.json"
SUBTYPE_CODES = ["A", "F", "PT", "TA", "DC", "LC", "MC", "PC"]


@st.cache_resource
def load_pipeline():
    df = pd.read_csv(DATA_CSV)
    tr_df = df[df["fold"] != 0]
    nuc_mean, nuc_std = compute_nuclear_scaler(tr_df)
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    index = faiss.read_index(str(ATLAS_INDEX))
    with open(ATLAS_META, "r") as f:
        metadata = json.load(f)
    return df, nuc_mean, nuc_std, sess, index, metadata


def preprocess_image(rgb: np.ndarray) -> np.ndarray:
    img = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    img = (img - mean) / std
    return np.transpose(img, (2, 0, 1))[None, ...].astype(np.float32)


def build_tab_vector(feats6, mag: int, nuc_mean: np.ndarray, nuc_std: np.ndarray) -> np.ndarray:
    norm_nuc = np.clip((np.array(feats6, dtype=np.float32) - nuc_mean) / nuc_std, -5.0, 5.0)
    mag_oh = np.array([1.0 if m == mag else 0.0 for m in MAG_LIST], dtype=np.float32)
    return np.concatenate([norm_nuc, mag_oh], axis=0)[None, :].astype(np.float32)


def query_peers(index, metadata, z_288: np.ndarray, exclude_pid: str, top_k: int = 3):
    q = z_288.astype("float32").reshape(1, -1)
    faiss.normalize_L2(q)
    scores, idxs = index.search(q, 150)
    peers = []
    seen = {exclude_pid} if exclude_pid else set()
    for sc, idx in zip(scores[0], idxs[0]):
        item = metadata[int(idx)]
        if item["patient_id"] not in seen:
            peers.append({**item, "cosine_sim": float(sc)})
            seen.add(item["patient_id"])
        if len(peers) == top_k:
            break
    return peers


def main():
    st.set_page_config(page_title="Breast Cancer Edge AI + WHO Graph RAG (V2)", layout="wide")
    st.title("Breast Cancer Histopathology Edge AI + WHO Graph RAG (V2)")
    st.caption(
        "Static ONNX MobileNetV3-Large Student (4.86M, 18.57 MB, 3.99 ms CPU) | "
        "6-D H&E Nuclear Morphometry | Sub-ms FAISS Visual Atlas | WHO 5th Ed. & ACR BI-RADS"
    )

    df, nuc_mean, nuc_std, sess, index, metadata = load_pipeline()
    val_df = df[df["fold"] == 0].reset_index(drop=True)

    st.sidebar.header("Slide Input")
    mode = st.sidebar.radio("Choose Input Mode", ["Select Unseen Fold 0 Patient Slide", "Upload Custom Biopsy Image"])

    img_path = None
    patient_id = "CUSTOM-UPLOAD"
    true_label_str = None
    mag = 200

    if mode == "Select Unseen Fold 0 Patient Slide":
        available_subs = [c for c in SUBTYPE_CODES if (val_df["subtype_code"] == c).any()]
        sub_filter = st.sidebar.selectbox("Filter by True Subtype", ["All"] + available_subs)
        filtered = val_df if sub_filter == "All" else val_df[val_df["subtype_code"] == sub_filter]
        if len(filtered) == 0:
            st.warning("No unseen Fold 0 slides available for this subtype.")
            return
        choice = st.sidebar.selectbox("Select Slide", filtered["filename"].tolist()[:80])
        row = filtered[filtered["filename"] == choice].iloc[0]
        img_path = row["filepath"]
        patient_id = row["patient_id"]
        mag = int(row["magnification"])
        true_label_str = f"{SUBTYPE_META[row['subtype_code']]['name']} ({row['subtype_code']})"
        st.sidebar.info(f"**Ground Truth (Unseen Patient):**\n{true_label_str} | {mag}X | Patient `{patient_id}`")
    else:
        uploaded = st.sidebar.file_uploader("Upload H&E Biopsy Tile (.png/.jpg)", type=["png", "jpg", "jpeg"])
        mag = st.sidebar.selectbox("Microscope Magnification", MAG_LIST, index=2)
        if uploaded is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                tmp.write(uploaded.read())
                img_path = tmp.name

    if not img_path:
        st.info("Upload a biopsy image or choose an unseen Fold 0 slide from the sidebar to run the full pipeline.")
        return

    # 1. Nuclear Segmentation & 6-D Cytometry
    t0 = time.perf_counter()
    feats6, rgb_small, h_norm, labels = segment_and_measure(img_path, return_debug=True)
    nuc_ms = (time.perf_counter() - t0) * 1000

    # 2. Static ONNX Student Inference
    bgr_full = cv2.imread(img_path)
    rgb_full = cv2.cvtColor(bgr_full, cv2.COLOR_BGR2RGB)
    inp_img = preprocess_image(rgb_full)
    inp_tab = build_tab_vector(feats6, mag, nuc_mean, nuc_std)

    t0 = time.perf_counter()
    probs_bin, probs_8, z_288 = sess.run(None, {"input_image": inp_img, "input_nuclear_tab": inp_tab})
    onnx_ms = (time.perf_counter() - t0) * 1000

    p_mal = float(probs_bin[0, 1])
    p8 = probs_8[0]
    pred_idx = int(np.argmax(p8))
    pred_code = SUBTYPE_CODES[pred_idx]
    pred_conf = float(p8[pred_idx])

    # 3. Cross-Patient FAISS Visual Atlas Retrieval
    t0 = time.perf_counter()
    peers = query_peers(index, metadata, z_288[0], exclude_pid=patient_id, top_k=3)
    faiss_ms = (time.perf_counter() - t0) * 1000

    # 4. WHO 5th Ed. Knowledge Graph & BI-RADS Mapping
    nuc_stats = dict(zip(NUCLEAR_COLS, feats6))
    staging = map_birads_and_nottingham(
        pred_code, p_mal, nuc_stats["pleomorphism_cv"],
        nuc_stats["nuc_count"], nuc_stats["mean_chromatin_od"]
    )
    rules = evaluate_differential_rules(
        pred_code, p_mal, nuc_stats["pleomorphism_cv"], nuc_stats["nuc_count"]
    )
    report_txt = generate_clinical_report(
        patient_id, pred_code, p_mal, pred_conf, nuc_stats, peers
    )

    # Top KPI Strip
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Subtype", f"{SUBTYPE_META[pred_code]['name']} ({pred_code})", f"{pred_conf*100:.1f}% conf")
    c2.metric("Malignancy Risk", f"{p_mal*100:.2f}%", "Malignant" if p_mal >= 0.5 else "Benign")
    c3.metric("ACR BI-RADS", staging["birads"].split("(")[0].strip(), staging["nottingham_grade"].split("(")[0].strip())
    c4.metric("Edge Latency (ONNX + FAISS)", f"{onnx_ms + faiss_ms:.2f} ms", f"ONNX {onnx_ms:.2f}ms | FAISS {faiss_ms:.2f}ms")

    # Visual Nuclear Segmentation Row
    st.subheader("1. Biophysical H&E Color Deconvolution & 6-D Nuclear Cytometry")
    overlay = rgb_small.copy()
    edges = cv2.Canny(((labels > 0).astype(np.uint8)) * 255, 50, 150)
    overlay[edges > 0] = [0, 255, 80]

    v1, v2, v3 = st.columns(3)
    v1.image(rgb_small, caption=f"Input H&E Biopsy ({mag}X)", use_container_width=True)
    v2.image((h_norm * 255).astype(np.uint8), caption="Haematoxylin Channel (Chromatin OD)", use_container_width=True)
    v3.image(overlay, caption=f"Watershed Nuclei ({int(feats6[0])} nuclei | P={feats6[3]:.2f} | Ecc={feats6[4]:.2f})", use_container_width=True)

    # 8-Class Probabilities & WHO Rules
    col_left, col_right = st.columns([1, 1.2])
    with col_left:
        st.subheader("2. Hierarchical 8-Class Probabilities")
        prob_df = pd.DataFrame({
            "Subtype": [f"{c} ({SUBTYPE_META[c]['name']})" for c in SUBTYPE_CODES],
            "Probability": p8,
        }).set_index("Subtype")
        st.bar_chart(prob_df)

    with col_right:
        st.subheader("3. WHO 5th Ed. Knowledge Graph & Rules")
        st.write(f"**Guideline:** {SUBTYPE_META[pred_code]['who_section']}")
        st.write(f"**Histological Pattern:** {SUBTYPE_META[pred_code]['pattern']}")
        for r in rules:
            st.warning(f"**{r['rule']}**\n\n{r['finding']}\n\n**Action:** {r['action']}")

    # Top-3 Cross-Patient FAISS Peers
    st.subheader("4. Top-3 Cross-Patient FAISS Visual Atlas Precedents (P_query != P_match)")
    pcols = st.columns(3)
    for i, peer in enumerate(peers):
        peer_bgr = cv2.imread(peer["filepath"])
        if peer_bgr is not None:
            peer_rgb = cv2.cvtColor(peer_bgr, cv2.COLOR_BGR2RGB)
            pcols[i].image(
                peer_rgb,
                caption=(
                    f"Peer #{i+1}: {SUBTYPE_META[peer['subtype_code']]['name']} ({peer['subtype_code']})\n"
                    f"Patient {peer['patient_id']} | Cosine Sim: {peer['cosine_sim']:.4f}"
                ),
                use_container_width=True,
            )

    # Full Grounded Clinical Report
    st.subheader("5. Official Grounded ACR Pathology Report")
    st.code(report_txt, language="text")
    st.download_button(
        label="Download ACR Pathology Report (.txt)",
        data=report_txt,
        file_name=f"ACR_Report_{patient_id}.txt",
        mime="text/plain",
    )


if __name__ == "__main__":
    main()
