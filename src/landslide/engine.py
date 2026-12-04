"""Training / inference loops shared by the scripts."""
from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import ConfusionAccumulator


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, scheduler=None,
                    amp: bool = True) -> float:
    model.train()
    total, n = 0.0, 0
    for img, msk in loader:
        img, msk = img.to(device, non_blocking=True), msk.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(img)
        loss = loss_fn(logits, msk)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        total += loss.item() * img.size(0)
        n += img.size(0)
    return total / max(n, 1)


def _d4_views(x: torch.Tensor):
    """Yield (view, inverse) for the 8 dihedral transforms of an NCHW batch."""
    for k in range(4):
        for flip in (False, True):
            def fwd(t, k=k, flip=flip):
                t = torch.rot90(t, k, dims=(2, 3))
                return torch.flip(t, dims=(3,)) if flip else t

            def inv(t, k=k, flip=flip):
                t = torch.flip(t, dims=(3,)) if flip else t
                return torch.rot90(t, -k, dims=(2, 3))
            yield fwd(x), inv


@torch.no_grad()
def predict_probs(model, img: torch.Tensor, tta: bool = False, amp: bool = True) -> torch.Tensor:
    """Sigmoid probabilities for an NCHW batch, optionally averaged over 8 flip/rotation views."""
    use_amp = amp and img.device.type == "cuda"
    with torch.autocast(device_type=img.device.type, enabled=use_amp):
        if not tta:
            return torch.sigmoid(model(img).float())
        acc = torch.zeros((img.size(0), 1, img.size(2), img.size(3)), device=img.device)
        for view, inv in _d4_views(img):
            acc += inv(torch.sigmoid(model(view).float()))
        return acc / 8.0


@torch.no_grad()
def evaluate(model, loader: DataLoader, device, loss_fn=None, thresholds=(0.5,),
             tta: bool = False, amp: bool = True) -> tuple[ConfusionAccumulator, float | None]:
    model.eval()
    acc = ConfusionAccumulator(thresholds)
    total, n = 0.0, 0
    for img, msk in loader:
        img, msk = img.to(device, non_blocking=True), msk.to(device, non_blocking=True)
        if loss_fn is not None:
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                logits = model(img)
            total += loss_fn(logits, msk).item() * img.size(0)
            n += img.size(0)
            probs = predict_probs(model, img, tta=True, amp=amp) if tta else torch.sigmoid(logits.float())
        else:
            probs = predict_probs(model, img, tta=tta, amp=amp)
        acc.update(probs, msk)
    return acc, (total / n if n else None)
