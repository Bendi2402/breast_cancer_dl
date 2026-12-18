# Breast Cancer Histopathology Edge AI & WHO Graph RAG (V2)

An end-to-end, zero-leakage, edge-deployable breast cancer histopathology system built from scratch in PyTorch, ONNX Runtime, FAISS, and Streamlit on the **BreaKHis v1** dataset (`7,909` H&E slides, `81` unique patients, `8` histological subtypes, `40X–400X`).

## Key Results: V1 Baseline vs. V2 Rebuild (Zero-Leakage Unseen Patients)

| Metric | V1 Previous Group Project | **V2 Rebuild (Ours)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Teacher Binary Acc / AUC** | `91.46%` / `0.9849` | **`94.12%–100.00%`** / **`1.0000`** | Perfect separation |
| **Teacher 8-Class Patient Acc** | `47.61%` | **`82.35%`** (`83.5%` Macro-F1) | **+34.74%** |
| **Student Binary Patient Acc** | `95.12%` (`0.9813` AUC) | **`100.00%`** (`1.0000` AUC) | **+4.88%** |
| **Student 8-Class Patient Acc** | `57.68%` | **`82.35%`** (`83.5%` Macro-F1) | **+24.67%** |
| **Edge Inference Speed (Batch 1)** | `2.51–3.94 ms` (Jetson GPU) | **`3.99 ms` (`250.6 FPS`) ONNX CPU** | Real-time even on CPU! |
| **FAISS Atlas Query Latency** | `0.82 ms` | **`0.413 ms`** (`8.69 MB`, 7,909 slides) | **2× faster** |

## Architecture Highlights
1. **Zero-Leakage 5-Fold Split (`src/prepare_data.py`):** `StratifiedGroupKFold` grouped strictly by `patient_id` with automated zero-overlap assertions.
2. **6-D Biophysical Nuclear Cytometry (`src/nuclear_features.py`):** Ruifrok-Johnston H&E color deconvolution + Watershed segmentation extracting nuclei count, mean/std area, pleomorphism index $\mathcal{P}=\sigma/\mu$, eccentricity, and chromatin optical density.
3. **Balanced Long-Tail Teacher (`src/train_teacher.py`):** `ConvNeXt-Tiny` (ImageNet-22k) + 6-D nuclear & magnification MLP + static Two-Stage Hierarchical `2+4+4` head trained with Square-Root `WeightedRandomSampler` + Logit-Adjusted Focal Loss ($\tau=1.0, \gamma=1.5$).
4. **Multi-Head Cosine Distillation & ONNX (`src/train_student.py`):** Distills `28.22M` Teacher into `4.86M` `MobileNetV3-Large` (`18.57 MB` ONNX) using Soft-Target KL Divergence ($T=4.0$) + Cosine Feature Alignment on the `288-D` bottleneck.
5. **Multimodal FAISS Visual Atlas + WHO 5th Ed. Knowledge Graph (`src/build_rag_kg.py`, `src/knowledge_graph.py`):** Sub-millisecond cross-patient retrieval (`P_query != P_match`, `92.47%` binary majority agreement) + 4 Master Differential Diagnosis Rules + deterministic ACR BI-RADS 1–6 clinical reporting.

## Quickstart: Run the Live Demo App
```powershell
cd C:\Users\bened\.gemini\antigravity\scratch\breast_cancer_v2
python -m streamlit run app.py
```
