"""HR-GLDD .npy loading, per-band normalisation and augmentation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = ("train", "val", "test")


def load_split(data_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load ``{split}X.npy`` (N,H,W,C) and ``{split}Y.npy`` (N,H,W[,1]) as float32 / uint8."""
    data_dir = Path(data_dir)
    x = np.load(data_dir / f"{split}X.npy").astype(np.float32)
    y = np.load(data_dir / f"{split}Y.npy")
    if x.ndim != 4:
        raise ValueError(f"{split}X.npy should be (N,H,W,C), got {x.shape}")
    if y.ndim == 4:
        y = y[..., 0]
    if y.shape != x.shape[:3]:
        raise ValueError(f"{split}Y.npy shape {y.shape} does not match {split}X.npy {x.shape}")
    y = (y > 0.5).astype(np.uint8)
    return x, y


def compute_band_stats(x: np.ndarray) -> dict:
    """Per-band mean/std (plus range, to check new imagery is on the same scale)."""
    flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
    std = flat.std(axis=0)
    std[std < 1e-8] = 1.0
    return {
        "mean": flat.mean(axis=0).tolist(),
        "std": std.tolist(),
        "min": flat.min(axis=0).tolist(),
        "max": flat.max(axis=0).tolist(),
    }


def normalize(x: np.ndarray, stats: dict) -> np.ndarray:
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    return ((x - mean) / std).astype(np.float32)


class LandslideDataset(Dataset):
    """Returns (image CxHxW float32, mask 1xHxW float32)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, stats: dict, augment: bool = False):
        self.x = normalize(x, stats)
        self.y = y.astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        img = self.x[idx]  # H,W,C
        msk = self.y[idx]  # H,W
        if self.augment:
            img, msk = _augment(img, msk)
        img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        msk = torch.from_numpy(np.ascontiguousarray(msk[None]))
        return img, msk


def _augment(img: np.ndarray, msk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Geometric: any of the 8 dihedral transforms (landslides have no preferred orientation in a tile).
    k = np.random.randint(4)
    img, msk = np.rot90(img, k, axes=(0, 1)), np.rot90(msk, k, axes=(0, 1))
    if np.random.rand() < 0.5:
        img, msk = img[:, ::-1], msk[:, ::-1]
    # Radiometric: mild per-image contrast/brightness jitter, applied in normalised space.
    if np.random.rand() < 0.5:
        alpha = np.random.uniform(0.9, 1.1)
        beta = np.random.normal(0.0, 0.1, size=(1, 1, img.shape[-1])).astype(np.float32)
        img = img * alpha + beta
    return img, msk
