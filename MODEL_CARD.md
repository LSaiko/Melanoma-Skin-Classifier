# Model Card — Melanoma-Skin-Classifier

> Research/educational. Not a medical device; not medical advice.

## Details
- ResNet-18, ImageNet-pretrained, fine-tuned for 2 classes (`mel` vs all other diagnoses).
- Adam lr 1e-4, CrossEntropyLoss, WeightedRandomSampler (inverse class frequency), augmentation (flip, rotation ±20°, colour jitter), early stopping patience 3 (README defaults; epochs default 10).
- Checkpoints (`checkpoints/resnet18_best.pth` = lowest val loss) are produced locally and are not tracked in git.

## Data
HAM10000 (Tschandl et al., 2018), 10,015 images over 7,470 lesions. Class counts (grouped val): 1,780 non-melanoma / 223 melanoma; full-dataset class counts: **TODO**.

**Split.** Default is a stratified 80/20 split grouped by `lesion_id` (`--split grouped`, `StratifiedGroupKFold`, seed 42, first of 5 folds). Every lesion has exactly one diagnosis, so the stratification is label-consistent. `--split image` selects the legacy stratified image-level split (`train_test_split`, `random_state=42`), which is kept only for comparison.

**Leakage measured** (`scripts/leakage_check.py`, output `docs/leakage_check.json`). Run on the metadata CSV only, so all 10,015 rows are treated as valid. No images were available, so the real run (which drops missing or corrupt images) may differ slightly.

| Metric | Image split (legacy, `--split image`) | Grouped split (default) |
|---|---|---|
| Train / val images | 8,012 / 2,003 | 8,012 / 2,003 |
| Melanoma, train / val | 890 (11.11%) / 223 (11.13%) | 890 (11.11%) / 223 (11.13%) |
| Val images whose lesion is also in train | 764 of 2,003 (38.14%) | 0 (0.00%) |
| Distinct val lesions | 1,897 | 1,494 |
| Distinct val lesions also in train | 709 (37.37%) | 0 (0.00%) |

The legacy image-level split leaks heavily: about 38% of validation images have a sibling image of the same lesion in training, so validation metrics from `--split image` runs will be optimistic. The grouped split, now the default, removes this leakage.

## Results
Single training run, single seed (42), grouped split, `python Training_Model.py --split grouped --epochs 10` (defaults otherwise). Early stopping at epoch 8 (patience 3); best checkpoint = epoch 5 (lowest val loss 0.3318). Log: `checkpoints/train_grouped.log` (untracked). Evaluation: `scripts/eval_grouped.py` -> `docs/eval_grouped.json`, decision threshold 0.5, RTX 5060.

**Important:** the lesion-grouped validation split (2,003 images, 1,494 lesions) is used for early stopping and best-checkpoint selection, and it is also the set reported here. The script has no separate test set. These are selection-set numbers and are optimistic.

| Metric (grouped val, best epoch 5) | Value |
|---|---|
| Support: non-melanoma / melanoma | 1,780 / 223 |
| Accuracy | 0.878 |
| Balanced accuracy | 0.745 |
| AUC-ROC | 0.881 |
| Melanoma sensitivity (recall) | 0.574 (128 / 223) |
| Melanoma specificity | 0.916 (1,631 / 1,780) |
| Melanoma precision (PPV) | 0.462 (128 / 277) |
| Non-melanoma precision (NPV) | 0.945 (1,631 / 1,726) |

Confusion matrix (rows = true, columns = predicted):

| | Pred non-melanoma | Pred melanoma |
|---|---|---|
| **True non-melanoma** | 1,631 | 149 |
| **True melanoma** | 95 | 128 |

Melanoma sensitivity of 57% means about 43% of melanomas in this split were missed at threshold 0.5. This is the main safety-relevant number and it is not acceptable for any clinical use. Calibration was not assessed; the probabilities are not calibrated. The README's console example (87.3% melanoma) is illustrative output, not a performance figure.

**Not measured:** external validation, independent test set, multiple seeds or confidence intervals, subgroup analysis (skin tone, age, sex, site), calibration, threshold selection on a separate set.

## Intended use
Teaching demo of transfer learning with Grad-CAM explanations.

## Out of scope
Diagnosis, triage or screening; non-dermoscopic photographs; any decision about patient care.

## Limitations
Binary collapse of seven HAM10000 diagnoses; no external validation; no skin-tone or age/sex subgroup analysis; Grad-CAM box is a heuristic from a 0.45-thresholded heatmap, not a lesion segmentation; displayed confidence is softmax probability, not calibrated.

## Risks and controls (ISO 14971-style)
| Hazard | Cause | Control | Status |
|---|---|---|---|
| Missed melanoma | Unmeasured sensitivity, class imbalance | Disclaimer only | Open |
| Over-trust in "High Confidence" label | Uncalibrated probabilities | None | Open |
| Biased performance | HAM10000 population skew | None | Open |

## Verification (IEC 62304 language)
Code-path tests and CI exist (`tests/`, synthetic data); they do not verify model accuracy.

## Next steps
Record held-out metrics here; patient/lesion-level split check; calibration; tests and CI.
