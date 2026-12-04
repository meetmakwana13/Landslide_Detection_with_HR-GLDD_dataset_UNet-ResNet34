"""Figures: training curves and prediction panels."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def stretch_rgb(img: np.ndarray, bands=(0, 1, 2)) -> np.ndarray:
    """2-98 percentile stretch of three bands of an HxWxC image, for display."""
    rgb = img[..., list(bands)].astype(np.float32)
    lo, hi = np.percentile(rgb, (2, 98), axis=(0, 1))
    return np.clip((rgb - lo) / np.maximum(hi - lo, 1e-6), 0, 1)


def plot_history(history_csv: str | Path, out_png: str | Path) -> None:
    h = pd.read_csv(history_csv)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(h["epoch"], h["train_loss"], label="train")
    axes[0].plot(h["epoch"], h["val_loss"], label="val")
    axes[0].set_title("Loss")
    for key in ("val_f1", "val_iou"):
        axes[1].plot(h["epoch"], h[key], label=key)
    axes[1].set_title("Validation F1 / IoU (thr 0.5)")
    axes[2].plot(h["epoch"], h["val_precision"], label="precision")
    axes[2].plot(h["epoch"], h["val_recall"], label="recall")
    axes[2].set_title("Validation precision / recall")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def error_overlay(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """RGB map: TP white, FP red, FN blue, TN black."""
    out = np.zeros(gt.shape + (3,), dtype=np.float32)
    out[(gt == 1) & (pred == 1)] = (1, 1, 1)
    out[(gt == 0) & (pred == 1)] = (1, 0.2, 0.2)
    out[(gt == 1) & (pred == 0)] = (0.2, 0.4, 1)
    return out


def save_prediction_panels(images, gts, probs, threshold: float, out_dir: str | Path,
                           rgb_bands=(0, 1, 2), prefix: str = "sample") -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (img, gt, prob) in enumerate(zip(images, gts, probs)):
        pred = (prob >= threshold).astype(np.uint8)
        fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
        ax[0].imshow(stretch_rgb(img, rgb_bands)); ax[0].set_title("Image")
        ax[1].imshow(gt, cmap="gray", vmin=0, vmax=1); ax[1].set_title("Ground truth")
        ax[2].imshow(prob, cmap="magma", vmin=0, vmax=1); ax[2].set_title("Probability")
        ax[3].imshow(error_overlay(gt, pred)); ax[3].set_title("TP white / FP red / FN blue")
        for a in ax:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"{prefix}_{i:03d}.png", dpi=100)
        plt.close(fig)
