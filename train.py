"""Train U-Net + ResNet34 on HR-GLDD, pick the best epoch on the validation set, tune the
decision threshold on validation, then report test-set precision / recall / F1 / IoU.

    python train.py --config configs/unet_resnet34.yaml
    python train.py --config configs/unet_resnet34.yaml --set train.epochs=5 data.data_dir=/path/to/npy
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from landslide.config import load_config, save_config  # noqa: E402
from landslide.data import LandslideDataset, compute_band_stats, load_split  # noqa: E402
from landslide.engine import evaluate, get_device, seed_everything, train_one_epoch  # noqa: E402
from landslide.losses import build_loss  # noqa: E402
from landslide.model import build_model, load_checkpoint, save_checkpoint  # noqa: E402
from landslide.viz import plot_history  # noqa: E402

THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.05), 2)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/unet_resnet34.yaml")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config values, e.g. train.lr=1e-4 model.encoder_name=resnet50")
    return p.parse_args()


def build_optimizer(model, tcfg):
    enc = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    lr = float(tcfg["lr"])
    groups = [
        {"params": enc, "lr": lr * float(tcfg.get("encoder_lr_mult", 1.0))},
        {"params": rest, "lr": lr},
    ]
    return torch.optim.AdamW(groups, weight_decay=float(tcfg.get("weight_decay", 1e-4)))


def build_scheduler(optimizer, tcfg, steps_per_epoch):
    name = tcfg.get("scheduler", "onecycle")
    epochs = int(tcfg["epochs"])
    if name == "onecycle":
        max_lr = [g["lr"] for g in optimizer.param_groups]
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=max_lr, epochs=epochs, steps_per_epoch=steps_per_epoch,
            pct_start=0.1), "step"
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6), "epoch"
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5), "plateau"
    raise ValueError(f"Unknown scheduler {name}")


def main():
    args = parse_args()
    cfg = load_config(args.config, args.set)
    dcfg, tcfg, ecfg = cfg["data"], cfg["train"], cfg["eval"]
    seed_everything(int(tcfg.get("seed", 42)))
    device = get_device()
    amp = bool(tcfg.get("amp", True))

    run_name = f"{cfg['experiment_name']}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = Path(cfg["output_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    print(f"Device: {device} | run dir: {run_dir}")

    # ---------------- data ----------------
    x_tr, y_tr = load_split(dcfg["data_dir"], "train")
    x_va, y_va = load_split(dcfg["data_dir"], "val")
    x_te, y_te = load_split(dcfg["data_dir"], "test")
    for name, x, y in (("train", x_tr, y_tr), ("val", x_va, y_va), ("test", x_te, y_te)):
        print(f"{name:5s} X{x.shape} Y{y.shape}  landslide pixels: {y.mean() * 100:.2f}%  "
              f"X range [{x.min():.3g}, {x.max():.3g}]")
    in_channels = x_tr.shape[-1]
    stats = compute_band_stats(x_tr)
    with open(run_dir / "band_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    bs, nw = int(tcfg["batch_size"]), int(tcfg.get("num_workers", 2))
    pin = device.type == "cuda"
    train_dl = DataLoader(LandslideDataset(x_tr, y_tr, stats, augment=bool(tcfg.get("augment", True))),
                          batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pin, drop_last=True)
    val_dl = DataLoader(LandslideDataset(x_va, y_va, stats), batch_size=bs * 2, num_workers=nw, pin_memory=pin)
    test_dl = DataLoader(LandslideDataset(x_te, y_te, stats), batch_size=bs * 2, num_workers=nw, pin_memory=pin)

    # ---------------- model ----------------
    model = build_model(cfg["model"], in_channels).to(device)
    loss_fn = build_loss(cfg["loss"]).to(device)
    optimizer = build_optimizer(model, tcfg)
    scheduler, sched_mode = build_scheduler(optimizer, tcfg, len(train_dl))
    scaler = torch.amp.GradScaler(device.type, enabled=amp and device.type == "cuda")
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: {cfg['model']['arch']} + {cfg['model']['encoder_name']} ({n_params:.1f}M params), "
          f"{in_channels} input bands")

    # ---------------- train ----------------
    history_csv = run_dir / "history.csv"
    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    patience = int(tcfg.get("early_stopping_patience") or 0)  # 0 / null = train all epochs
    with open(history_csv, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_precision", "val_recall",
                                "val_f1", "val_iou", "lr", "seconds"])

    for epoch in range(1, int(tcfg["epochs"]) + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(model, train_dl, loss_fn, optimizer, scaler, device,
                                  scheduler if sched_mode == "step" else None, amp=amp)
        acc, va_loss = evaluate(model, val_dl, device, loss_fn=loss_fn, thresholds=(0.5,), amp=amp)
        s = acc.scores()
        if sched_mode == "epoch":
            scheduler.step()
        elif sched_mode == "plateau":
            scheduler.step(s["f1"])
        lr_now = optimizer.param_groups[-1]["lr"]
        dt = time.time() - t0
        with open(history_csv, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{tr_loss:.5f}", f"{va_loss:.5f}", f"{s['precision']:.5f}",
                                    f"{s['recall']:.5f}", f"{s['f1']:.5f}", f"{s['iou']:.5f}",
                                    f"{lr_now:.2e}", f"{dt:.1f}"])
        improved = s["f1"] > best_f1
        if improved:
            best_f1, best_epoch, bad_epochs = s["f1"], epoch, 0
            save_checkpoint(run_dir / "best.pt", model, cfg, stats, in_channels, 0.5,
                            {"epoch": epoch, "val_f1@0.5": s["f1"]})
        else:
            bad_epochs += 1
        print(f"[{epoch:3d}] loss {tr_loss:.4f}/{va_loss:.4f}  val P {s['precision']:.4f} "
              f"R {s['recall']:.4f} F1 {s['f1']:.4f} IoU {s['iou']:.4f}  lr {lr_now:.1e}  "
              f"{dt:.0f}s{'  *best*' if improved else ''}")
        if patience and bad_epochs >= patience:
            print(f"Early stopping: no val F1 improvement for {patience} epochs.")
            break

    plot_history(history_csv, run_dir / "training_curves.png")
    print(f"Best val F1@0.5 = {best_f1:.4f} at epoch {best_epoch}")

    # ---------------- threshold tuning on validation ----------------
    model, ckpt = load_checkpoint(run_dir / "best.pt", device)
    tta = bool(ecfg.get("tta", True))
    threshold = float(ecfg.get("threshold", 0.5))
    if ecfg.get("tune_threshold", True):
        acc, _ = evaluate(model, val_dl, device, thresholds=THRESHOLDS, tta=tta, amp=amp)
        threshold, vbest = acc.best("f1")
        with open(run_dir / "val_threshold_sweep.json", "w") as f:
            json.dump(acc.table(), f, indent=2)
        print(f"Tuned threshold on val (TTA={tta}): {threshold:.2f} -> val F1 {vbest['f1']:.4f}")
    save_checkpoint(run_dir / "best.pt", model, cfg, stats, in_channels, threshold,
                    {"epoch": best_epoch, "val_f1@0.5": best_f1})

    # ---------------- final validation + test ----------------
    results = {"run": run_name, "best_epoch": best_epoch, "threshold": threshold, "tta": tta}
    for split, dl in (("val", val_dl), ("test", test_dl)):
        acc, _ = evaluate(model, dl, device, thresholds=(threshold,), tta=tta, amp=amp)
        s = acc.scores()
        results[split] = s
        print(f"{split.upper():5s} precision {s['precision']:.4f}  recall {s['recall']:.4f}  "
              f"F1 {s['f1']:.4f}  IoU {s['iou']:.4f}")
    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # One line per run in a shared table, to compare experiments.
    summary = Path(cfg["output_dir"]) / "results_summary.csv"
    new = not summary.exists()
    with open(summary, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run", "arch", "encoder", "epochs_trained", "best_epoch", "threshold", "tta",
                        "val_f1", "test_precision", "test_recall", "test_f1", "test_iou"])
        t = results["test"]
        w.writerow([run_name, cfg["model"]["arch"], cfg["model"]["encoder_name"], epoch, best_epoch,
                    threshold, tta, f"{results['val']['f1']:.4f}", f"{t['precision']:.4f}",
                    f"{t['recall']:.4f}", f"{t['f1']:.4f}", f"{t['iou']:.4f}"])
    print(f"Saved checkpoint, curves and results in {run_dir}")


if __name__ == "__main__":
    main()
