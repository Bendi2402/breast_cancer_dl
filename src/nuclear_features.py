"""
Step 3: Biophysical 6-D Nuclear Morphometry Extraction (H&E Deconvolution + Watershed)
--------------------------------------------------------------------------------------
Extracts 6 Nottingham-aligned nuclear biomarkers from every BreaKHis slide:
  1. nuc_count          : Segmented nuclei count per tile (cellularity/crowding)
  2. nuc_mean_area      : Mean nuclear area (px^2)
  3. nuc_std_area       : Standard deviation of nuclear area (px^2)
  4. pleomorphism_cv    : Nuclear Pleomorphism Index P = std / mean (Nottingham II)
  5. mean_eccentricity  : Shape irregularity (0=round, 1=elongated)
  6. mean_chromatin_od  : Haematoxylin optical density (hyperchromasia)

Also saves a visual inspection grid and evaluates a 5-fold Nuclear-Only baseline.
"""

import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.color import rgb2hed
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from skimage.morphology import remove_small_objects, binary_opening, disk
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

BASE_DIR = Path(r"C:\Users\bened\.gemini\antigravity\scratch\breast_cancer_v2")
IN_CSV = BASE_DIR / "data" / "processed" / "folds.csv"
OUT_CSV = BASE_DIR / "data" / "processed" / "folds_with_nuclei.csv"
SAMPLE_IMG = BASE_DIR / "outputs" / "nuclear_segmentation_samples.png"

NUCLEAR_COLS = [
    "nuc_count",
    "nuc_mean_area",
    "nuc_std_area",
    "pleomorphism_cv",
    "mean_eccentricity",
    "mean_chromatin_od",
]


def segment_and_measure(filepath: str, return_debug: bool = False):
    """
    Runs Ruifrok-Johnston H&E color deconvolution + Watershed nuclear segmentation
    on a single 350x230 downscaled tile (preserves nuclear geometry while 4x faster).
    """
    bgr = cv2.imread(filepath)
    if bgr is None:
        feats = [0.0] * 6
        return (feats, None, None, None) if return_debug else feats

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Resize consistently to 350x230 (exact 1/2 scale of BreaKHis 700x460)
    rgb = cv2.resize(rgb, (350, 230), interpolation=cv2.INTER_AREA)

    # 1. Ruifrok-Johnston H&E Deconvolution -> Haematoxylin channel (nuclei)
    hed = rgb2hed(rgb)
    h_chan = hed[:, :, 0]

    # Normalize H channel to [0, 1] optical density proxy
    h_min, h_max = np.percentile(h_chan, [1, 99])
    if h_max - h_min < 1e-6:
        feats = [0.0] * 6
        return (feats, rgb, h_chan, np.zeros(h_chan.shape, dtype=np.int32)) if return_debug else feats
    h_norm = np.clip((h_chan - h_min) / (h_max - h_min), 0.0, 1.0)

    # 2. Otsu thresholding on Haematoxylin channel to isolate dark nuclei
    try:
        thresh = threshold_otsu(h_norm)
    except ValueError:
        thresh = 0.5
    mask = h_norm > max(thresh, 0.35)
    mask = binary_opening(mask, disk(1))
    mask = remove_small_objects(mask, min_size=12)

    # 3. Distance-transform Watershed to split touching/overlapping nuclei
    distance = ndi.distance_transform_edt(mask)
    coords = peak_local_max(distance, min_distance=3, labels=mask)
    markers = np.zeros(distance.shape, dtype=np.int32)
    if len(coords) > 0:
        markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
        labels = watershed(-distance, markers, mask=mask)
    else:
        labels, _ = ndi.label(mask)

    # 4. Measure Nottingham-aligned biophysical features via regionprops
    areas, eccs, ods = [], [], []
    for prop in regionprops(labels, intensity_image=h_norm):
        if 12 <= prop.area <= 2000:
            areas.append(float(prop.area))
            eccs.append(float(prop.eccentricity))
            ods.append(float(prop.mean_intensity))

    count = float(len(areas))
    if count >= 2:
        mean_area = float(np.mean(areas))
        std_area = float(np.std(areas))
        pleo_cv = float(std_area / (mean_area + 1e-6))
        mean_ecc = float(np.mean(eccs))
        mean_od = float(np.mean(ods))
    elif count == 1:
        mean_area, std_area, pleo_cv = areas[0], 0.0, 0.0
        mean_ecc, mean_od = eccs[0], ods[0]
    else:
        mean_area = std_area = pleo_cv = mean_ecc = mean_od = 0.0

    feats = [count, mean_area, std_area, pleo_cv, mean_ecc, mean_od]
    if return_debug:
        return feats, rgb, h_norm, labels
    return feats


def save_visual_samples(df: pd.DataFrame):
    """Saves a 4-row visual inspection grid (2 Benign, 2 Malignant at 200X)."""
    sub200 = df[df["magnification"] == 200]
    picks = [
        sub200[sub200["subtype_code"] == "F"].iloc[0],   # Fibroadenoma (Benign)
        sub200[sub200["subtype_code"] == "TA"].iloc[0],  # Tubular Adenoma (Benign)
        sub200[sub200["subtype_code"] == "DC"].iloc[0],  # Ductal Carcinoma (Malignant)
        sub200[sub200["subtype_code"] == "MC"].iloc[0],  # Mucinous Carcinoma (Malignant)
    ]

    fig, axes = plt.subplots(4, 3, figsize=(13, 12))
    for row_idx, row in enumerate(picks):
        feats, rgb, h_norm, labels = segment_and_measure(row["filepath"], return_debug=True)
        overlay = rgb.copy()
        # Draw bright green contours around every detected nucleus
        contours_mask = (labels > 0).astype(np.uint8)
        edges = cv2.Canny(contours_mask * 255, 50, 150)
        overlay[edges > 0] = [0, 255, 80]

        cls_str = "Malignant" if row["binary_label"] == 1 else "Benign"
        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(f"{cls_str} ({row['subtype_code']}, 200X) - Raw H&E", fontsize=9)
        axes[row_idx, 1].imshow(h_norm, cmap="magma")
        axes[row_idx, 1].set_title("Haematoxylin Channel (Chromatin OD)", fontsize=9)
        axes[row_idx, 2].imshow(overlay)
        axes[row_idx, 2].set_title(
            f"Nuclei={int(feats[0])} | P={feats[3]:.2f} | Ecc={feats[4]:.2f} | OD={feats[5]:.2f}",
            fontsize=9,
        )
        for c in range(3):
            axes[row_idx, c].axis("off")

    plt.tight_layout()
    SAMPLE_IMG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(SAMPLE_IMG, dpi=150)
    plt.close()
    print(f"Saved visual verification grid to: {SAMPLE_IMG}")


def evaluate_nuclear_only_baseline(df: pd.DataFrame):
    """5-fold patient-level evaluation using ONLY the 6 nuclear features + magnification."""
    feat_cols = NUCLEAR_COLS + ["magnification"]
    bin_accs, bin_aucs, sub_accs = [], [], []

    for fold in range(5):
        tr = df[df["fold"] != fold]
        va = df[df["fold"] == fold].copy()

        # Binary RF
        rf_bin = RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
        )
        rf_bin.fit(tr[feat_cols], tr["binary_label"])
        va["p_mal"] = rf_bin.predict_proba(va[feat_cols])[:, 1]

        pat_bin = va.groupby("patient_id").agg(
            y_true=("binary_label", "first"),
            p_mal=("p_mal", "mean"),
        )
        bin_accs.append(accuracy_score(pat_bin["y_true"], (pat_bin["p_mal"] >= 0.5).astype(int)))
        bin_aucs.append(roc_auc_score(pat_bin["y_true"], pat_bin["p_mal"]))

        # 8-Class RF
        rf_sub = RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
        )
        rf_sub.fit(tr[feat_cols], tr["subtype_id"])
        probs8 = rf_sub.predict_proba(va[feat_cols])
        for k in range(8):
            va[f"p{k}"] = probs8[:, k]
        pat_sub = va.groupby("patient_id").agg(
            y_true=("subtype_id", "first"),
            **{f"p{k}": (f"p{k}", "mean") for k in range(8)},
        )
        preds8 = np.argmax(pat_sub[[f"p{k}" for k in range(8)]].values, axis=1)
        sub_accs.append(accuracy_score(pat_sub["y_true"], preds8))

    print("\n=== 5-FOLD NUCLEAR-ONLY BASELINE (6-D Biomarkers, NO CNN!) ===")
    print(f"Patient Binary Accuracy : {np.mean(bin_accs)*100:.2f}% +/- {np.std(bin_accs)*100:.2f}%")
    print(f"Patient Binary ROC-AUC  : {np.mean(bin_aucs):.4f} +/- {np.std(bin_aucs):.4f}")
    print(f"Patient 8-Class Accuracy: {np.mean(sub_accs)*100:.2f}% +/- {np.std(sub_accs)*100:.2f}%")


def main():
    t0 = time.time()
    df = pd.read_csv(IN_CSV)
    filepaths = df["filepath"].tolist()
    n_workers = max(1, (os.cpu_count() or 4) - 1)
    print(f"Extracting 6-D nuclear morphometry for {len(filepaths)} slides using {n_workers} CPU cores...")

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(segment_and_measure, filepaths, chunksize=32))

    feat_arr = np.array(results, dtype=np.float32)
    for i, col in enumerate(NUCLEAR_COLS):
        df[col] = feat_arr[:, i]

    df.to_csv(OUT_CSV, index=False)
    print(f"Done in {time.time() - t0:.1f}s! Saved to: {OUT_CSV}")

    print("\n=== MEAN 6-D BIOMARKERS: BENIGN (0) vs MALIGNANT (1) ===")
    print(df.groupby("binary_label")[NUCLEAR_COLS].mean().round(3))

    save_visual_samples(df)
    evaluate_nuclear_only_baseline(df)


if __name__ == "__main__":
    main()
