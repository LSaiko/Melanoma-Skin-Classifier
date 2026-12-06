# Model Card — Melanoma-Skin-Classifier

> Research/educational. Not a medical device; not medical advice.

## Details
- ResNet-18, ImageNet-pretrained, fine-tuned for 2 classes (`mel` vs all other diagnoses).
- Adam lr 1e-4, CrossEntropyLoss, WeightedRandomSampler (inverse class frequency), augmentation (flip, rotation ±20°, colour jitter), early stopping patience 3 (README defaults; epochs default 10).
- Checkpoints (`checkpoints/resnet18_best.pth` = lowest val loss) are produced locally and are not tracked in git.

## Data
HAM10000 (Tschandl et al., 2018), 80/20 stratified split. Lesion-level vs image-level splitting (HAM10000 has multiple images per lesion; leakage risk): **TODO** verify in `Training_Model.py`. Class counts: **TODO**.

## Results
**TODO.** README lists the metrics computed (accuracy, AUC-ROC, precision, recall, F1) but records no values. The README's console example (87.3% melanoma) is illustrative output, not a performance figure.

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
