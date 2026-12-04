"""Pixel-level confusion counts accumulated over a whole split, at one or many thresholds.

All scores are computed from TP/FP/FN/TN summed over every pixel of the split (micro average),
so a run's F1 does not depend on the batch size.
"""
from __future__ import annotations

import numpy as np
import torch


class ConfusionAccumulator:
    def __init__(self, thresholds=(0.5,)):
        self.thresholds = torch.as_tensor(list(thresholds), dtype=torch.float32)
        n = len(self.thresholds)
        self.tp = torch.zeros(n, dtype=torch.float64)
        self.fp = torch.zeros(n, dtype=torch.float64)
        self.fn = torch.zeros(n, dtype=torch.float64)
        self.tn = torch.zeros(n, dtype=torch.float64)

    @torch.no_grad()
    def update(self, probs: torch.Tensor, target: torch.Tensor) -> None:
        p = probs.detach().float().flatten()
        t = target.detach().flatten() > 0.5
        thr = self.thresholds.to(p.device)
        for i, th in enumerate(thr):
            pred = p >= th
            tp = (pred & t).sum().item()
            fp = (pred & ~t).sum().item()
            fn = (~pred & t).sum().item()
            self.tp[i] += tp
            self.fp[i] += fp
            self.fn[i] += fn
            self.tn[i] += p.numel() - tp - fp - fn

    def scores(self, index: int = 0) -> dict:
        return scores_from_counts(self.tp[index].item(), self.fp[index].item(),
                                  self.fn[index].item(), self.tn[index].item())

    def best(self, key: str = "f1") -> tuple[float, dict]:
        all_scores = [self.scores(i) for i in range(len(self.thresholds))]
        i = int(np.argmax([s[key] for s in all_scores]))
        return float(self.thresholds[i]), all_scores[i]

    def table(self) -> list[dict]:
        return [{"threshold": round(float(th), 4), **self.scores(i)}
                for i, th in enumerate(self.thresholds)]


def scores_from_counts(tp: float, fp: float, fn: float, tn: float) -> dict:
    eps = 1e-9
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall + eps),
        "iou": tp / (tp + fp + fn + eps),
        "accuracy": (tp + tn) / (tp + fp + fn + tn + eps),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
