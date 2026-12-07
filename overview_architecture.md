# Architecture overview — Melanoma-Skin-Classifier

## Purpose
Classify dermoscopy images as Melanoma or Non-Melanoma and show where the model looked (Grad-CAM heatmap and bounding box). Research/education only.

## Data flow
```
HAM10000 images + metadata CSV (dx == mel -> Melanoma; all other dx -> Non-Melanoma)
  -> Load_Image.py   dataset with subfolder support
  -> Augmentation.py flip, rotation ±20°, colour jitter (train); ImageNet normalisation
  -> Training_Model.py  ResNet-18, 80/20 stratified split grouped by lesion_id (default; `--split image` legacy), WeightedRandomSampler,
                        Adam 1e-4, CrossEntropy, early stopping (val loss)
  -> checkpoints/resnet18_best.pth, resnet18_final.pth, training_history.json (untracked)
Inference.py: image -> model -> softmax -> Grad-CAM -> threshold 0.45 -> largest contour -> cv2.boundingRect
  -> 4-panel PNG: original | heatmap | lesion box | verdict + percentages
```

## Components
| File | Role |
|---|---|
| `Load_PreTrained.py` | Model loading utility |
| `Load_Image.py` | Dataset class |
| `Augmentation.py` | Train/val transforms |
| `Training_Model.py` | Training pipeline, metrics (accuracy, AUC-ROC, precision, recall, F1) |
| `Inference.py` | Report generation; confidence label High > 85%, Moderate > 65%, else Low |

## Risks (ISO 14971-style, informal)
| Hazard | Control | Residual |
|---|---|---|
| False reassurance on missed melanoma | Disclaimer on every report | Sensitivity unknown (TODO) |
| Bounding box mistaken for lesion segmentation | README explains it comes from Grad-CAM, not a segmentation | Open |
| Dataset shift (non-dermoscopy photos, skin tones) | None implemented | Open; no subgroup analysis |

## Verification (IEC 62304 language)
`tests/test_melanoma.py` (synthetic images, random-weight ResNet-18; 8 tests) and `.github/workflows/tests.yml` verify the code paths, not model accuracy. Training metrics are printed/saved locally in `training_history.json`, which is not tracked.
