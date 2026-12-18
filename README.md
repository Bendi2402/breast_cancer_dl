# Breast Cancer Histopathology Edge AI & WHO Graph RAG

An end-to-end, zero-leakage, edge-deployable breast cancer histopathology analysis system built from scratch in PyTorch, ONNX Runtime, FAISS, and Streamlit on the **BreaKHis v1** dataset (`7,909` H&E biopsy slides, `81` unique patients, `8` histological subtypes across `40X–400X` magnifications).

## Key Results (Zero-Leakage Unseen Patient Evaluation)

| Component / Metric | Result | Notes |
| :--- | :---: | :--- |
| **Teacher Binary Acc / AUC** | **`94.12%–100.00%` / `1.0000`** | `ConvNeXt-Tiny` + 6-D Nuclear MLP (`28.22M` params) |
| **Teacher 8-Class Patient Acc** | **`82.35%`** (`83.5%` Macro-F1) | Balanced sampler + Logit-Adjusted Focal Loss |
| **Student Binary Patient Acc** | **`100.00%`** (`1.0000` AUC) | `MobileNetV3-Large` (`4.86M` params, `5.8×` smaller) |
| **Student 8-Class Patient Acc** | **`82.35%`** (`83.5%` Macro-F1) | Multi-head Cosine Knowledge Distillation ($T=4.0$) |
| **Edge Inference Speed (Batch 1)** | **`3.99 ms` (`250.6 FPS`)** | Static ONNX Runtime CPU (`18.57 MB` model) |
| **FAISS Atlas Query Latency** | **`0.413 ms`** (`8.69 MB` index) | `7,909` slides, `92.47%` cross-patient binary agreement |

## Architecture Highlights
1. **Zero-Leakage 5-Fold Split (`src/prepare_data.py`):** `StratifiedGroupKFold` grouped strictly by `patient_id` with automated zero-overlap assertions.
2. **6-D Biophysical Nuclear Cytometry (`src/nuclear_features.py`):** Ruifrok-Johnston H&E color deconvolution + Watershed segmentation extracting nuclei count, mean/std area, pleomorphism index $\mathcal{P}=\sigma/\mu$, eccentricity, and chromatin optical density.
3. **Balanced Long-Tail Teacher (`src/train_teacher.py`):** `ConvNeXt-Tiny` (ImageNet-22k) + 6-D nuclear & magnification MLP + static Two-Stage Hierarchical `2+4+4` head trained with Square-Root `WeightedRandomSampler` + Logit-Adjusted Focal Loss ($\tau=1.0, \gamma=1.5$).
4. **Multi-Head Cosine Distillation & ONNX (`src/train_student.py`):** Distills the `28.22M` Teacher into a `4.86M` `MobileNetV3-Large` student (`18.57 MB` ONNX) using Soft-Target KL Divergence ($T=4.0$) + Cosine Feature Alignment on the `288-D` bottleneck.
5. **Multimodal FAISS Visual Atlas + WHO 5th Ed. Knowledge Graph (`src/build_rag_kg.py`, `src/knowledge_graph.py`):** Sub-millisecond cross-patient retrieval (`P_query != P_match`) + 4 Master Differential Diagnosis Rules + deterministic ACR BI-RADS 1–6 and Nottingham Grade clinical reporting.

## Quickstart
```bash
git clone https://github.com/Bendi2402/breast_cancer_dl.git
cd breast_cancer_dl
pip install -r requirements.txt
streamlit run app.py
```
