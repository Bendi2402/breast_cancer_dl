"""
Step 4a: PyTorch Dataset & Stain-Aware Augmentation Pipeline
------------------------------------------------------------
- Loads 224x224 RGB histopathology tiles + 6-D standardized nuclear biomarkers
  + 4-D magnification one-hot vector (= 10-D tabular input).
- Fits StandardScaler strictly on TRAINING rows only (zero leakage!).
"""

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms

NUCLEAR_COLS = [
    "nuc_count",
    "nuc_mean_area",
    "nuc_std_area",
    "pleomorphism_cv",
    "mean_eccentricity",
    "mean_chromatin_od",
]
MAG_LIST = [40, 100, 200, 400]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(is_train: bool, img_size: int = 224):
    if is_train:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomChoice([
                transforms.RandomRotation((0, 0)),
                transforms.RandomRotation((90, 90)),
                transforms.RandomRotation((180, 180)),
                transforms.RandomRotation((270, 270)),
            ]),
            # Stain-shift invariance (simulates H&E lab staining variations)
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.25, hue=0.06),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ])
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def compute_nuclear_scaler(train_df: pd.DataFrame):
    vals = train_df[NUCLEAR_COLS].values.astype(np.float32)
    mean = vals.mean(axis=0)
    std = vals.std(axis=0) + 1e-6
    return mean, std


class BreaKHisDataset(Dataset):
    def __init__(self, df: pd.DataFrame, nuc_mean: np.ndarray, nuc_std: np.ndarray,
                 is_train: bool = True, img_size: int = 224):
        self.df = df.reset_index(drop=True)
        self.paths = self.df["filepath"].tolist()
        self.bin_labels = self.df["binary_label"].values.astype(np.int64)
        self.sub_labels = self.df["subtype_id"].values.astype(np.int64)
        self.patient_ids = self.df["patient_id"].tolist()

        # Standardize 6-D nuclear biomarkers using train-only stats
        raw_nuc = self.df[NUCLEAR_COLS].values.astype(np.float32)
        norm_nuc = np.clip((raw_nuc - nuc_mean) / nuc_std, -5.0, 5.0)

        # Append 4-D magnification one-hot encoding -> 10-D tabular vector
        mags = self.df["magnification"].values
        mag_oh = np.zeros((len(self.df), 4), dtype=np.float32)
        for i, m in enumerate(MAG_LIST):
            mag_oh[mags == m, i] = 1.0

        self.tab_feats = np.concatenate([norm_nuc, mag_oh], axis=1)
        self.transform = get_transforms(is_train=is_train, img_size=img_size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        bgr = cv2.imread(self.paths[idx])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = self.transform(rgb)
        tab = torch.from_numpy(self.tab_feats[idx])
        return img, tab, int(self.bin_labels[idx]), int(self.sub_labels[idx]), self.patient_ids[idx]
