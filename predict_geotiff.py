"""Map landslides in a large GeoTIFF with a trained checkpoint (sliding window, blended overlaps).

The model was trained on single-date 4-band tiles (HR-GLDD: PlanetScope R, G, B, NIR), so give it
one post-event image with the same bands in the same order, on the same value scale as the training
.npy files. If your raster is in raw reflectance (e.g. 0-10000) and the .npy files were 0-1, pass
``--scale 10000``. The script prints both ranges so you can check.

    python predict_geotiff.py --checkpoint runs/<run>/best.pt --input post_event.tif \
        --output landslide_mask.tif --bands 1 2 3 4 --save-prob
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from landslide.data import normalize  # noqa: E402
from landslide.engine import get_device, predict_probs  # noqa: E402
from landslide.model import load_checkpoint  # noqa: E402


def blend_window(size: int) -> np.ndarray:
    """2-D weight that fades towards tile edges, so overlapping tiles blend without seams."""
    ramp = np.minimum(np.arange(size) + 1, np.arange(size)[::-1] + 1).astype(np.float32)
    ramp = np.minimum(ramp / (size / 4), 1.0)
    return np.outer(ramp, ramp)


def sliding_predict(model, img: np.ndarray, tile: int, overlap: int, device, tta: bool,
                    batch_size: int = 8) -> np.ndarray:
    """img: H,W,C normalised. Returns H,W probabilities."""
    h, w, _ = img.shape
    stride = tile - overlap
    ph = max(tile, int(np.ceil((h - tile) / stride)) * stride + tile) if h > tile else tile
    pw = max(tile, int(np.ceil((w - tile) / stride)) * stride + tile) if w > tile else tile
    mode = "reflect" if (ph - h) < h and (pw - w) < w else "edge"
    padded = np.pad(img, ((0, ph - h), (0, pw - w), (0, 0)), mode=mode)
    prob = np.zeros((ph, pw), np.float32)
    weight = np.zeros((ph, pw), np.float32)
    win = blend_window(tile)
    coords = [(r, c) for r in range(0, ph - tile + 1, stride) for c in range(0, pw - tile + 1, stride)]
    for i in range(0, len(coords), batch_size):
        batch_rc = coords[i:i + batch_size]
        batch = np.stack([padded[r:r + tile, c:c + tile] for r, c in batch_rc]).transpose(0, 3, 1, 2)
        probs = predict_probs(model, torch.from_numpy(np.ascontiguousarray(batch)).to(device), tta=tta)
        probs = probs[:, 0].cpu().numpy()
        for (r, c), p in zip(batch_rc, probs):
            prob[r:r + tile, c:c + tile] += p * win
            weight[r:r + tile, c:c + tile] += win
        print(f"\r  tiles {min(i + batch_size, len(coords))}/{len(coords)}", end="", flush=True)
    print()
    return (prob / np.maximum(weight, 1e-6))[:h, :w]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True, help="post-event GeoTIFF")
    p.add_argument("--output", required=True, help="output GeoTIFF (uint8 mask: 1 = landslide)")
    p.add_argument("--bands", type=int, nargs="+", default=None,
                   help="1-based band numbers to feed the model, in training order (default: first N)")
    p.add_argument("--scale", type=float, default=1.0, help="divide raster values by this first")
    p.add_argument("--tile", type=int, default=256, help="window size, multiple of 32")
    p.add_argument("--overlap", type=int, default=64)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--save-prob", action="store_true", help="also write <output>_prob.tif (float32)")
    args = p.parse_args()
    if args.tile % 32:
        p.error("--tile must be a multiple of 32")

    device = get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    n_in = ckpt["in_channels"]
    threshold = args.threshold if args.threshold is not None else ckpt["threshold"]
    bands = args.bands or list(range(1, n_in + 1))
    if len(bands) != n_in:
        p.error(f"model expects {n_in} bands, got --bands {bands}")

    with rasterio.open(args.input) as src:
        img = src.read(bands, masked=True).astype(np.float32)  # C,H,W
        profile = src.profile
    nodata = np.ma.getmaskarray(img).any(axis=0)
    img = img.filled(0).transpose(1, 2, 0) / args.scale

    stats = ckpt["band_stats"]
    print(f"Raster {img.shape}, value range [{img[~nodata].min():.4g}, {img[~nodata].max():.4g}]; "
          f"training range [{min(stats['min']):.4g}, {max(stats['max']):.4g}]")
    tr_max, im_max = max(stats["max"]), float(np.percentile(img[~nodata], 99))
    if im_max > 10 * tr_max or im_max < tr_max / 10:
        print(f"WARNING: raster values look ~{im_max / max(tr_max, 1e-9):.0f}x the training scale - set --scale.")

    prob = sliding_predict(model, normalize(img, stats), args.tile, args.overlap, device, not args.no_tta)
    mask = (prob >= threshold).astype(np.uint8)
    mask[nodata] = 255

    profile.update(driver="GTiff", count=1, dtype="uint8", nodata=255, compress="deflate")
    profile.pop("blockxsize", None); profile.pop("blockysize", None); profile.pop("tiled", None)
    with rasterio.open(args.output, "w", **profile) as dst:
        dst.write(mask, 1)
    if args.save_prob:
        prob[nodata] = -1
        profile.update(dtype="float32", nodata=-1)
        out_prob = Path(args.output).with_name(Path(args.output).stem + "_prob.tif")
        with rasterio.open(out_prob, "w", **profile) as dst:
            dst.write(prob.astype(np.float32), 1)
        print(f"Wrote {out_prob}")
    valid = ~nodata
    print(f"Wrote {args.output}: {mask[valid].mean() * 100:.2f}% of valid pixels flagged (threshold {threshold:.2f})")


if __name__ == "__main__":
    main()
