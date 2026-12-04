"""Model factory (segmentation_models_pytorch) and checkpoint helpers."""
from __future__ import annotations

from pathlib import Path

import segmentation_models_pytorch as smp
import torch
from torch import nn


def build_model(model_cfg: dict, in_channels: int, pretrained: bool = True) -> nn.Module:
    """U-Net with a ResNet34 encoder by default; outputs 1-channel logits.

    With ``in_channels`` != 3 smp adapts the ImageNet first conv (re-using the RGB filters for
    the extra NIR band), so the pretrained encoder still helps on 4-band PlanetScope tiles.
    """
    arch = getattr(smp, model_cfg.get("arch", "Unet"))
    kwargs = dict(
        encoder_name=model_cfg.get("encoder_name", "resnet34"),
        encoder_weights=model_cfg.get("encoder_weights", "imagenet") if pretrained else None,
        in_channels=in_channels,
        classes=1,
    )
    if arch is smp.Unet or arch is smp.UnetPlusPlus:
        if model_cfg.get("decoder_attention_type"):
            kwargs["decoder_attention_type"] = model_cfg["decoder_attention_type"]
        if model_cfg.get("decoder_channels"):
            kwargs["decoder_channels"] = list(model_cfg["decoder_channels"])
    return arch(**kwargs)


def save_checkpoint(path: str | Path, model: nn.Module, cfg: dict, stats: dict,
                    in_channels: int, threshold: float, extra: dict | None = None) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": cfg,
            "band_stats": stats,
            "in_channels": in_channels,
            "threshold": float(threshold),
            **(extra or {}),
        },
        path,
    )


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild the model from a checkpoint; returns (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"]["model"], ckpt["in_channels"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
