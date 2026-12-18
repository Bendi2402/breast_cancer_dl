"""
Step 2: BreaKHis Exploratory Data Analysis (EDA) & Zero-Leakage 5-Fold Split
----------------------------------------------------------------------------
GUIDED CO-CODING (Style A):
Complete the 3 short TODO blocks below to build a bug-proof, zero-leakage
dataset table saved to `data/processed/folds.csv`.
"""

import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = Path(r"C:\Users\bened\.gemini\antigravity\scratch\breast_cancer_v2")
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_CSV = BASE_DIR / "data" / "processed" / "folds.csv"

# 8-class subtype mapping (0-3: Benign, 4-7: Malignant)
SUBTYPE_TO_ID = {
    "A":  0,  # Adenosis (Benign)
    "F":  1,  # Fibroadenoma (Benign)
    "PT": 2,  # Phyllodes Tumor (Benign)
    "TA": 3,  # Tubular Adenoma (Benign)
    "DC": 4,  # Ductal Carcinoma (Malignant)
    "LC": 5,  # Lobular Carcinoma (Malignant)
    "MC": 6,  # Mucinous Carcinoma (Malignant)
    "PC": 7,  # Papillary Carcinoma (Malignant)
}


def parse_filename(filepath: Path) -> dict:
    """
    Example filename: 'SOB_B_A-14-22549AB-100-001.png'
    Split by '-' gives:
      parts[0] = 'SOB_B_A'    (split by '_' -> ['SOB', 'B', 'A'])
      parts[1] = '14'         (year)
      parts[2] = '22549AB'    (patient slide code)
      parts[3] = '100'        (magnification: 40, 100, 200, or 400)
      parts[4] = '001'        (tile index)

    TODO 1:
    Extract and return:
      - binary_label : 0 if 'B' (Benign), 1 if 'M' (Malignant)
      - subtype_code : e.g. 'A', 'DC', 'PT'
      - patient_id   : e.g. '14-22549AB'  (combine parts[1] + '-' + parts[2])
      - magnification: int, e.g. 100
    """
    stem = filepath.stem  # filename without '.png'
    parts = stem.split("-")
    prefix = parts[0].split("_")  # ['SOB', 'B', 'A']

    binary_label = 0 if prefix[1] == "B" else 1
    subtype_code = prefix[2]
    patient_id = f"{parts[1]}-{parts[2]}"
    magnification = int(parts[3])

    return {
        "filepath": str(filepath),
        "filename": filepath.name,
        "binary_label": binary_label,
        "subtype_code": subtype_code,
        "subtype_id": SUBTYPE_TO_ID[subtype_code],
        "patient_id": patient_id,
        "magnification": magnification,
    }


def assign_patient_folds(df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """
    TODO 2:
    Use StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    to split df so that:
      - `y`      = df["subtype_id"]  (keeps 8-class subtype ratios balanced!)
      - `groups` = df["patient_id"]  (keeps ALL tiles of a patient in ONE fold!)
    Assign the fold number (0..4) to df.loc[val_idx, "fold"] = fold.
    """
    df = df.copy()
    df["fold"] = -1

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for fold, (_, val_idx) in enumerate(
        sgkf.split(df, y=df["subtype_id"], groups=df["patient_id"])
    ):
        df.loc[val_idx, "fold"] = fold

    return df


def verify_zero_leakage(df: pd.DataFrame) -> None:
    """
    TODO 3:
    For each fold in 0..4:
      - Collect the set of patient_ids in train (df["fold"] != fold)
      - Collect the set of patient_ids in val   (df["fold"] == fold)
      - Assert that their intersection is EMPTY (len(train_p & val_p) == 0)!
    """
    assert (df["fold"] >= 0).all(), "Some rows were not assigned a fold!"
    for fold in range(5):
        train_p = set(df.loc[df["fold"] != fold, "patient_id"])
        val_p = set(df.loc[df["fold"] == fold, "patient_id"])
        overlap = train_p & val_p
        assert len(overlap) == 0, f"Leakage in fold {fold}: {overlap}"
    print("[PASS] Zero patient leakage verified across all 5 folds!")


def main():
    png_files = sorted(RAW_DIR.rglob("*.png"))
    print(f"Found {len(png_files)} PNG slides in {RAW_DIR}")
    assert len(png_files) == 7909, f"Expected 7909 images, found {len(png_files)}"

    records = [parse_filename(p) for p in png_files]
    df = pd.DataFrame(records)

    df = assign_patient_folds(df, n_splits=5)
    verify_zero_leakage(df)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved clean dataset table to: {OUT_CSV}")

    print("\n=== DATASET SUMMARY ===")
    print(f"Total Images  : {len(df)}")
    print(f"Total Patients: {df['patient_id'].nunique()}")
    print("\n--- Patients & Tiles per Subtype ---")
    summary = df.groupby(["subtype_id", "subtype_code", "binary_label"]).agg(
        patients=("patient_id", "nunique"),
        tiles=("filename", "count"),
    )
    print(summary)

    print("\n--- Tiles per Fold (Patient Count & Benign/Malignant Balance) ---")
    fold_summary = df.groupby("fold").agg(
        patients=("patient_id", "nunique"),
        tiles=("filename", "count"),
        malignant_ratio=("binary_label", "mean"),
    )
    print(fold_summary)


if __name__ == "__main__":
    main()
