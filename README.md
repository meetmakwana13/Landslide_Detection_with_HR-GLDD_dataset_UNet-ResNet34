# Landslide Detection on HR-GLDD with U-Net + ResNet34

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/meetmakwana13/Landslide_Detection_with_HR-GLDD_dataset_UNet-ResNet34/blob/main/notebooks/colab_unet_resnet34.ipynb)
![Test F1](https://img.shields.io/badge/HR--GLDD%20test%20F1-0.764-brightgreen)

Pixel-wise landslide mapping from high-resolution PlanetScope imagery using a **U-Net with an
ImageNet-pretrained ResNet34 encoder**, trained on the
[HR-GLDD](https://doi.org/10.5194/essd-15-3283-2023) (High-Resolution Global Landslide Detection Dataset).

This repository replaces my earlier plain U-Net baseline (kept in [`legacy/`](legacy)) with a
stronger, reproducible pipeline: **train → validate → test → map a full GeoTIFF**.

## What changed from the U-Net baseline

| | Baseline ([`legacy/mtp_code.py`](legacy/mtp_code.py)) | This repo |
|---|---|---|
| Encoder | plain conv, random init, 16 filters | **ResNet34, ImageNet-pretrained** (4-band input adapted) |
| Decoder | U-Net | U-Net + scSE attention |
| Loss | Dice | **BCE + Dice** (Lovasz / Focal optional) |
| Validation | `validation_split=0.2` of train (the real `valX/valY` were unused) | **the official HR-GLDD validation split** |
| Normalisation | none | per-band mean/std from the training split |
| Augmentation | none | 8 flips/rotations + brightness/contrast jitter |
| Optimiser | Adam, fixed LR | AdamW, one-cycle LR, lower LR for the encoder, mixed precision |
| Model selection | lowest val loss | **highest val F1** |
| Threshold | fixed 0.5 | **tuned on validation** |
| Inference | single pass | test-time augmentation (8 views averaged) |
| Large scenes | — | sliding-window GeoTIFF prediction that keeps CRS / transform |

Scores are computed from pixel TP/FP/FN summed over the whole split, so they don't depend on batch size.

## Results

Test split of HR-GLDD, landslide class, pixel level.

Data: [HR-GLDD on Zenodo](https://zenodo.org/records/7189381), 1119 / 284 / 355 train / val / test tiles
(128 × 128 px, 4 bands, ~10 % landslide pixels).

| Model | Split | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|
| U-Net (baseline, `legacy/`) | test | – | – | – | – |
| U-Net + ResNet34, early-stopped at epoch 55, threshold 0.40 + TTA | test | 0.721 | 0.775 | 0.747 | 0.596 |
| **U-Net + ResNet34**, 100 epochs, threshold 0.5, no TTA | test | 0.755 | 0.740 | 0.747 | 0.597 |
| **U-Net + ResNet34**, 100 epochs, tuned threshold 0.45 + TTA | val | 0.724 | 0.781 | 0.751 | 0.602 |
| **U-Net + ResNet34**, 100 epochs, tuned threshold 0.45 + TTA | **test** | **0.762** | **0.766** | **0.764** | **0.618** |

Best model: default config, seed 42, all 100 epochs of the one-cycle schedule; best epoch 62 by
validation F1. Stopping early (patience 20) cut the schedule before the learning rate decayed and
cost 0.017 test F1, so early stopping is off by default. Trained in ~25 min on a 4 GB NVIDIA RTX A400
(≈15 s per epoch, batch 16, mixed precision). The threshold was chosen on validation only; the test
set was used only for the final numbers. Single seed: run more seeds before claiming small differences.

![Training curves](docs/training_curves.png)

![Example test prediction](docs/example_prediction.png)

Each run writes `results.json`, `training_curves.png`, `history.csv` and `val_threshold_sweep.json`
to its run folder and adds a row to `runs/results_summary.csv`.

## Repository layout

```
configs/unet_resnet34.yaml   all hyper-parameters
train.py                     train, select best epoch on val F1, tune threshold, report val + test
evaluate.py                  metrics + prediction figures for any split and checkpoint
predict_geotiff.py           landslide map for a whole GeoTIFF scene
src/landslide/               data, model, losses, metrics, training loop, figures
notebooks/colab_unet_resnet34.ipynb   run everything on Google Colab
tests/smoke_test.py          end-to-end check on random data (CPU, ~1 min)
legacy/                      original TensorFlow U-Net notebooks
```

## Data

Download HR-GLDD (see the paper above / its Zenodo record) and put the six arrays in one folder:

```
trainX.npy  trainY.npy   # (N, 128, 128, 4) image tiles, (N, 128, 128, 1) binary masks
valX.npy    valY.npy
testX.npy   testY.npy
```

Point `data.data_dir` in the config at that folder. The data is not stored in this repository.

## Quick start

### Google Colab (recommended, free GPU)

Open [`notebooks/colab_unet_resnet34.ipynb`](notebooks/colab_unet_resnet34.ipynb) in Colab,
set the runtime to GPU, and run the cells. It mounts Google Drive, trains, evaluates and shows predictions.

### Local / any GPU machine

```bash
pip install -r requirements.txt

# train + validate + test
python train.py --config configs/unet_resnet34.yaml --set data.data_dir=/path/to/HR_GLDD output_dir=runs

# re-evaluate a checkpoint and save figures
python evaluate.py --checkpoint runs/<run>/best.pt --split test --n-samples 20

# map a post-event scene (bands in the same order as training: R G B NIR)
python predict_geotiff.py --checkpoint runs/<run>/best.pt --input scene.tif --output landslides.tif \
    --bands 1 2 3 4 --save-prob
```

Any config value can be overridden with `--set key=value`, e.g.
`--set model.encoder_name=resnet50 train.lr=1e-4 loss.lovasz_weight=0.5`.

## Ideas to push F1 further

- Run 3–5 seeds and report mean ± std (`--set train.seed=1`, `2`, …).
- Add Lovasz loss (`loss.lovasz_weight=0.5`), which optimises IoU directly.
- Try heavier encoders (`resnet50`, `efficientnet-b4`) or `model.arch=UnetPlusPlus`.
- Average the probabilities of several checkpoints (ensemble).

## Notes on applying the model to new imagery

The model is trained on **single-date, 4-band post-event tiles**. For a new scene, pass one
post-event image with bands in the training order and values on the same scale as the `.npy`
files (`predict_geotiff.py` prints both ranges and warns on a mismatch; use `--scale`).
Stacking pre- and post-event images into 8 bands would not match what the model was trained on.

## Citation

If you use HR-GLDD, cite:

> Meena, S. R., et al. (2023). HR-GLDD: a globally distributed dataset using generalized deep learning
> (DL) for rapid landslide mapping on high-resolution (HR) satellite imagery. *Earth System Science Data*, 15, 3283–3298.

## License

MIT, see [LICENSE](LICENSE).
