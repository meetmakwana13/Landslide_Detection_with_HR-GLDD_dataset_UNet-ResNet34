"""End-to-end check on random data, on CPU, in a minute: train -> evaluate -> predict_geotiff.

    python tests/smoke_test.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def make_split(d: Path, split: str, n: int, rng) -> None:
    x = rng.random((n, 128, 128, 4), dtype=np.float32)
    y = np.zeros((n, 128, 128, 1), np.uint8)
    for i in range(n):  # a bright blob = "landslide", so the model has something learnable
        r, c = rng.integers(20, 90, 2)
        y[i, r:r + 30, c:c + 25] = 1
        x[i, r:r + 30, c:c + 25] += 0.8
    np.save(d / f"{split}X.npy", x)
    np.save(d / f"{split}Y.npy", y)


def run(*args):
    print(">", " ".join(map(str, args)))
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for split, n in (("train", 16), ("val", 8), ("test", 8)):
            make_split(tmp, split, n, rng)
        out = tmp / "runs"
        run("train.py", "--config", "configs/unet_resnet34.yaml", "--set",
            f"data.data_dir={tmp.as_posix()}", f"output_dir={out.as_posix()}",
            "model.encoder_weights=null", "train.epochs=2", "train.batch_size=4",
            "train.num_workers=0", "eval.tta=true")
        run_dir = next(out.glob("unet_resnet34_*"))
        res = json.loads((run_dir / "results.json").read_text())
        assert 0.0 <= res["test"]["f1"] <= 1.0
        run("evaluate.py", "--checkpoint", run_dir / "best.pt", "--split", "test", "--n-samples", "2")
        assert len(list((run_dir / "eval_test" / "panels").glob("*.png"))) == 2

        try:
            import rasterio
            from rasterio.transform import from_origin
        except ImportError:
            print("rasterio not installed: skipping predict_geotiff check")
        else:
            tif = tmp / "scene.tif"
            arr = rng.random((4, 300, 410), dtype=np.float32)
            with rasterio.open(tif, "w", driver="GTiff", width=410, height=300, count=4, dtype="float32",
                               crs="EPSG:32645", transform=from_origin(500000, 3000000, 3, 3)) as dst:
                dst.write(arr)
            run("predict_geotiff.py", "--checkpoint", run_dir / "best.pt", "--input", tif,
                "--output", tmp / "mask.tif", "--tile", "128", "--overlap", "32", "--save-prob")
            with rasterio.open(tmp / "mask.tif") as m:
                assert m.shape == (300, 410) and m.crs.to_epsg() == 32645
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
