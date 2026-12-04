"""Evaluate a trained checkpoint on an HR-GLDD split and save prediction figures.

    python evaluate.py --checkpoint runs/<run>/best.pt --split test --n-samples 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from landslide.data import LandslideDataset, load_split  # noqa: E402
from landslide.engine import get_device, predict_probs  # noqa: E402
from landslide.metrics import ConfusionAccumulator  # noqa: E402
from landslide.model import load_checkpoint  # noqa: E402
from landslide.viz import save_prediction_panels  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--data-dir", default=None, help="defaults to the data_dir stored in the checkpoint")
    p.add_argument("--threshold", type=float, default=None, help="defaults to the tuned threshold in the checkpoint")
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-samples", type=int, default=12, help="prediction panels to save (0 = none)")
    p.add_argument("--save-probs", action="store_true", help="save probabilities as <split>_probs.npy")
    p.add_argument("--out-dir", default=None, help="defaults to <checkpoint dir>/eval_<split>")
    args = p.parse_args()

    device = get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt["config"]
    threshold = args.threshold if args.threshold is not None else ckpt["threshold"]
    tta = not args.no_tta
    data_dir = args.data_dir or cfg["data"]["data_dir"]
    out_dir = Path(args.out_dir or Path(args.checkpoint).parent / f"eval_{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)

    x, y = load_split(data_dir, args.split)
    dl = DataLoader(LandslideDataset(x, y, ckpt["band_stats"]), batch_size=args.batch_size)

    acc = ConfusionAccumulator([threshold])
    probs_all = []
    for img, msk in dl:
        probs = predict_probs(model, img.to(device), tta=tta)
        acc.update(probs, msk.to(device))
        probs_all.append(probs[:, 0].cpu().numpy())
    probs_all = np.concatenate(probs_all)
    s = acc.scores()

    print(f"{args.split} | threshold {threshold:.2f} | TTA {tta}")
    for k in ("precision", "recall", "f1", "iou", "accuracy"):
        print(f"  {k:9s} {s[k]:.4f}")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"split": args.split, "threshold": threshold, "tta": tta, **s}, f, indent=2)
    if args.save_probs:
        np.save(out_dir / f"{args.split}_probs.npy", probs_all.astype(np.float16))

    if args.n_samples:
        # Show the tiles with the most landslide pixels first: they are the informative ones.
        order = np.argsort(-y.reshape(len(y), -1).sum(1))[: args.n_samples]
        save_prediction_panels(x[order], y[order], probs_all[order], threshold, out_dir / "panels",
                               rgb_bands=cfg["data"].get("rgb_bands", [0, 1, 2]))
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    with torch.no_grad():
        main()
