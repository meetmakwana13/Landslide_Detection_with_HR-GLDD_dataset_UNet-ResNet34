"""Combined BCE + Dice (+ optional Lovasz / Focal) loss on logits."""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
from torch import nn


class CombinedLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5, lovasz_weight=0.0, focal_weight=0.0,
                 pos_weight=None):
        super().__init__()
        self.terms: list[tuple[float, nn.Module]] = []
        pw = torch.tensor([float(pos_weight)]) if pos_weight else None
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pw)
        if bce_weight:
            self.terms.append((bce_weight, self.bce))
        if dice_weight:
            self.terms.append((dice_weight, smp.losses.DiceLoss(mode="binary", from_logits=True)))
        if lovasz_weight:
            self.terms.append((lovasz_weight, smp.losses.LovaszLoss(mode="binary", from_logits=True)))
        if focal_weight:
            self.terms.append((focal_weight, smp.losses.FocalLoss(mode="binary")))
        if not self.terms:
            raise ValueError("All loss weights are zero")

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        return sum(w * fn(logits, target) for w, fn in self.terms)


def build_loss(loss_cfg: dict) -> CombinedLoss:
    return CombinedLoss(
        bce_weight=loss_cfg.get("bce_weight", 0.5),
        dice_weight=loss_cfg.get("dice_weight", 0.5),
        lovasz_weight=loss_cfg.get("lovasz_weight", 0.0),
        focal_weight=loss_cfg.get("focal_weight", 0.0),
        pos_weight=loss_cfg.get("pos_weight"),
    )
