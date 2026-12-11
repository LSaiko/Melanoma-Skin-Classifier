# Architecture overview — Melanoma-Skin-Classifier

## Purpose
Classify dermoscopy images as Melanoma or Non-Melanoma and show where the model looked (Grad-CAM heatmap and bounding box). Research/education only.

## Data flow
```
HAM10000 images + metadata CSV (dx == mel -> Melanoma; all other dx -> Non-Melanoma)
  -> Load_Image.py   dataset with subfolder support
  -> Augmentation.py flip, rotation ±20°, colour jitter (train); ImageNet normalisation
  -> Training_Model.py  backbone via `--arch` (resnet18 default; resnet50, efficientnet_b0, efficientnet_b3), split via `--split`
                        (grouped default 80/20; `grouped_tvt` 70/15/15 lesion-grouped with fixed split seed 42, used by experiments; `image` legacy),
                        WeightedRandomSampler, Adam 1e-4, loss via `--loss` (ce default, weighted_ce, focal), augmentation via `--aug`, early stopping (val loss)
  -> checkpoints/<run>/resnet18_best.pth (name fixed by the script; the file holds the chosen --arch), resnet18_final.pth, training_history.json, split_manifest.csv (untracked)
  -> scripts/evaluate.py  one checkpoint: val metrics, threshold chosen on val (sensitivity >= 0.65), test only with --test (once per final candidate), lesion-bootstrap CIs
  -> docs/experiments.md  every attempt, including failures
Inference.py: image -> model -> softmax -> Grad-CAM -> threshold 0.45 -> largest contour -> cv2.boundingRect
  -> 4-panel PNG: original | heatmap | lesion box | verdict + percentages
```

## Components
| File | Role |
|---|---|
| `Load_PreTrained.py` | Model loading utility |
| `Load_Image.py` | Dataset class |
| `Augmentation.py` | Train/val transforms |
| `Training_Model.py` | Training pipeline (`--arch`, `--split`, `--loss`, `--aug`, `--seed`, `--split-seed`), `make_split_tvt`, `build_model` |
| `scripts/evaluate.py` | Val/test evaluation, val-chosen threshold, lesion-level bootstrap CIs |
| `scripts/write_split_manifest.py`, `scripts/benchmark_configs.py` | Split manifest and summary; per-backbone speed and memory |
| `Inference.py` | Report generation; confidence label High > 85%, Moderate > 65%, else Low |

## Risks (ISO 14971-style, informal)
| Hazard | Control | Residual |
|---|---|---|
| False reassurance on missed melanoma | Disclaimer on every report | Sensitivity unknown (TODO) |
| Bounding box mistaken for lesion segmentation | README explains it comes from Grad-CAM, not a segmentation | Open |
| Dataset shift (non-dermoscopy photos, skin tones) | None implemented | Open; no subgroup analysis |

## Verification (IEC 62304 language)
`tests/test_melanoma.py` (synthetic data, CPU; 27 tests incl. split disjointness, threshold, bootstrap) and `.github/workflows/tests.yml` verify the code paths, not model accuracy. Training metrics are printed/saved locally in `training_history.json`, which is not tracked. Reported numbers come from training logs and `docs/runs/*.json`. The split must not depend on the training seed (fixed `--split-seed 42`).

## External validation
`scripts/external_validate.py` stages: manifest (ISIC API, seed-fixed sampling) -> download -> dedupe (isic_id, SHA-256, pHash<=6 vs all HAM10000) -> score (frozen 3-seed EfficientNet-B3 300 px, TTA6, threshold 0.5040) -> report (patient/lesion bootstrap, ECE, subgroups). Each stage resumes. Outputs `docs/external/`; images stay outside git. Finding: no transfer to ISIC 2020 (AUC 0.716, sensitivity 0.106 at the frozen threshold).

## Packaging
Checkpoints -> `scripts/export_onnx.py` (ONNX, parity-checked) -> `service/core.py` (preprocess 300 px, 6-view TTA, 3-member mean, frozen threshold 0.5040, drift check against `service/drift_reference.json`) -> `service/app.py` (FastAPI) -> `Dockerfile`. Change rules: `docs/change_control.md`.
