# Model Card — Melanoma-Skin-Classifier

> Research/educational. Not a medical device; not medical advice.

## Details
- **Current final candidate:** EfficientNet-B3 (ImageNet-pretrained, torchvision official weights), 2 classes (`mel` vs all other diagnoses), input 224px, **batch size 16** (deviation: bs32 does not fit 8 GB), class-weighted cross-entropy (inverse frequency on top of the sampler), base augmentation, `--split grouped_tvt`. Chosen on validation only; see Results.
- Original baseline: ResNet-18, ImageNet-pretrained, fine-tuned for 2 classes (`mel` vs all other diagnoses), kept for reference.
- Adam lr 1e-4, CrossEntropyLoss, WeightedRandomSampler (inverse class frequency), augmentation (flip, rotation ±20°, colour jitter), early stopping patience 3 (README defaults; epochs default 10).
- Checkpoints (`checkpoints/resnet18_best.pth` = lowest val loss) are produced locally and are not tracked in git.

## Data
HAM10000 (Tschandl et al., 2018), 10,015 images over 7,470 lesions. Class counts (grouped val): 1,780 non-melanoma / 223 melanoma; full-dataset class counts: **TODO**.

**Split.** Experiments use `--split grouped_tvt`: lesion-grouped ~70/15/15 train/val/test (`make_split_tvt`, 20 StratifiedGroupKFold folds, split seed 42, stratified on dx; train 7,009 / val 1,503 / test 1,503 images; 0 lesion overlap; manifest `docs/split_manifest_tvt.csv`). The split seed is fixed at 42 for all runs; `--seed` only changes initialisation, sampling and augmentation.

**Older split (reference).** Default for the CLI is still a stratified 80/20 split grouped by `lesion_id` (`--split grouped`, `StratifiedGroupKFold`, seed 42, first of 5 folds). Every lesion has exactly one diagnosis, so the stratification is label-consistent. `--split image` selects the legacy stratified image-level split (`train_test_split`, `random_state=42`), which is kept only for comparison.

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

### Final candidate: EfficientNet-B3, bs16, class-weighted CE (seed 42)
Held-out TEST, evaluated once at the threshold chosen on validation (0.7565, the highest val threshold with val melanoma sensitivity >= 0.65). Image-level metrics; 95% CIs are lesion-level bootstrap (B=2000).

| Metric (TEST, n = 1,503 images, 1,118 lesions) | Value | 95% CI |
|---|---|---|
| Accuracy | 0.894 | 0.876 to 0.912 |
| Melanoma sensitivity | 0.607 | 0.509 to 0.700 |
| Melanoma specificity | 0.930 | 0.915 to 0.946 |
| AUC-ROC | 0.909 | 0.880 to 0.933 |
| Balanced accuracy | 0.769 | 0.720 to 0.815 |

Confusion matrix at the val-chosen threshold (rows true non-melanoma / melanoma; columns predicted): [[1242, 93], [66, 102]].
At threshold 0.5 (same single test evaluation, reference only): accuracy 0.875, melanoma sensitivity 0.708 (0.613 to 0.793).

**Targets on TEST (accuracy >= 0.90 AND melanoma sensitivity >= 0.65): NOT met.** Accuracy is below 0.90 (CI upper bound 0.912); sensitivity at the val-chosen point is below 0.65 (CI upper bound 0.700). Sensitivity of 0.65 is reached at 0.5 but accuracy is then 0.875. Seed variance on test was not measured.

Validation, 3 training seeds (42, 43, 44), each at its own val-chosen threshold: accuracy 0.899 (sd 0.013), sensitivity 0.651 by construction, specificity 0.930 (sd 0.014), AUC 0.924 (sd 0.006). Only seed 42 reaches val accuracy 0.90 (0.910).

Single-seed test result; the seed 43/44 models were not evaluated on test, by design. The 3-seed check is validation only.

### Earlier reference run (ResNet-18, grouped 80/20, for comparison)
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

## Phase 2 candidate (feat/more-levers)
EfficientNet-B3 at 300 px (native), batch 16, weighted CE, Adam 1e-4; final model = 3-seed ensemble (seeds 42, 43, 44) with 6-view TTA; threshold 0.504 = highest val threshold with val melanoma sensitivity >= 0.70.
TEST (third look at the same test set; optimistic-leaning): accuracy 0.908 (95% CI 0.890-0.927), melanoma sensitivity 0.708 (0.613-0.795), specificity 0.933, AUC 0.926 (0.901-0.948). Point estimates meet both targets; the CI lower bounds do not clearly meet them. Details and the pre-declared protocol: docs/experiments.md (Phase 2).

## Cross-validation of the Phase 2 recipe (feat/cross-val)
Lesion-grouped 5-fold cross-validation over the grouped_tvt train + val lesions (8512 images, 6352 lesions; original TEST lesions excluded). Frozen recipe (EfficientNet-B3, 300 px, weighted CE, TTA6, 3-seed ensemble per fold, threshold = inner-val sensitivity >= 0.70). Out-of-fold, lesion-bootstrap 95% CIs (B=2000):

| metric | value | 95% CI |
|---|---|---|
| Accuracy | 0.884 | 0.876-0.892 |
| Melanoma sensitivity | 0.737 | 0.702-0.773 |
| Melanoma specificity | 0.902 | 0.894-0.910 |
| AUC-ROC | 0.916 | 0.904-0.927 |

Per-fold accuracy mean 0.884 (sd 0.010); per-fold sensitivity mean 0.737 (sd 0.056).

**Targets: accuracy >= 0.90 is NOT met** (pooled 0.884, CI upper bound 0.892). Sensitivity >= 0.65 is met (0.737).

**Read with the PR #5 test figure.** The test result on the earlier candidate (accuracy 0.908, sensitivity 0.708) is a third look at the original test set and is optimistic-leaning. It should not be quoted without the out-of-fold accuracy of 0.884 beside it. The CV estimate is the more conservative number. The recipe and margin were chosen using data in these folds, so the CV is not free of selection bias.

Details, interruption record and per-fold numbers: `docs/experiments.md` (Cross-validation RESULT), `docs/cv/cv_results.json`.

## Catch-rate study (branch feat/catch-rate)
Tried to raise melanoma catch rate on the CV folds: patient metadata, ConvNeXt-T rank fusion, frozen DINOv2-B features and calibration. None met the pre-declared gain rule (specificity at the same catch rate up by >= 0.01 with CI above 0). ConvNeXt-T fusion was suggestive (+0.019 at 85% caught, CI -0.003 to +0.041, AUC up in all folds) and is exploratory. DINOv2-B features made results worse. A validation-chosen threshold aiming for 80% caught gave 83.1% caught, specificity 0.840, accuracy 0.839 (out-of-fold). Details: `docs/experiments.md`, `docs/catch_rate/results.json`.

## Confirmation of ConvNeXt-T fusion (branch feat/confirmation)
Re-tested on new folds (fold seed 7, same images): specificity at 85% caught 0.812 -> 0.830 (+0.019, CI -0.007 to +0.035). Not confirmed by the pre-set rule; ConvNeXt-T fusion is not adopted. Details: `docs/experiments.md`, `docs/confirm/results.json`.

## External validation
On 5,503 ISIC 2020 images (559 melanoma) not in HAM10000, the frozen B3 ensemble reached AUC 0.716 and melanoma sensitivity 0.106 at its HAM-chosen threshold (HAM test: 0.926 / 0.708). Treat HAM10000 figures as in-distribution only. See `docs/experiments.md`.
