# Change control note (PCCP-style, research project)

Scope: the frozen EfficientNet-B3 x3 TTA6 ensemble and its ONNX service (`service/`, `scripts/export_onnx.py`). This is a design-awareness document for a
portfolio/research project, not a regulatory submission and not a compliance claim. Research/education only.

## Current baseline (version 0.1.0)
- Members `exp_l4_b3_300_wce_s42/43/44`, 300 px, TTA6, mean of softmax(melanoma); decision threshold **0.5040419** (HAM val rule: highest t with val sensitivity >= 0.70).
- Evidence: HAM test sensitivity 0.708 / AUC 0.926 (test set looked at 4 times, optimistic); **external ISIC 2020 (5,503 images): sensitivity 0.106 (0.081-0.133), AUC 0.716 (0.688-0.743)**. Status: **failed external validation**; every output carries that warning.

## What may change without revalidation
Documentation; logging; service packaging (container base image, web framework, input size limits, endpoint names); non-numerical error handling;
re-export to ONNX provided the parity check passes (max |prob diff| < 1e-4 per member on the fixed batch, `scripts/export_onnx.py`) and the service-vs-PyTorch
check on a fixed HAM test sample agrees to <= 2e-3 on probability with identical above/below-threshold decisions.

## What requires revalidation (all steps, in order)
Any change to: weights or training recipe, members, input size or preprocessing, TTA views, ensemble rule, decision threshold, class definition, or intended
population/site/device. Required before release:
1. Pre-declared protocol committed before any scoring (as in `docs/experiments.md`).
2. Internal: lesion-grouped HAM evaluation without test-set reuse (cross-validation or a fresh split), thresholds from validation data only.
3. **External: the ISIC 2020 set from `scripts/external_validate.py` (same sampling seed and de-duplication) plus at least one further independent source**, patient-level bootstrap CIs.
4. Calibration (ECE, reliability) and age/sex/site subgroup report.
5. Drift reference (`service/drift_reference.json`) regenerated if preprocessing or the training population changes.

## Performance bounds for acceptance of a modified model (placeholders chosen by the project, to be justified before use)
- External melanoma sensitivity lower 95% CI bound >= 0.65 at the frozen threshold AND external AUC lower bound >= 0.85. The baseline fails both, so **no release claim is made**.
- No subgroup (age band, sex, site with >= 30 melanomas) may show sensitivity more than 0.15 below the overall external value without a documented risk review.
- Specificity lower bound >= 0.80 at the same threshold.

## Monitoring (simple input-drift check)
`service/core.py::drift_check` compares per-channel mean/std, aspect ratio and shorter side of each input with HAM10000 train percentiles [p1, p99]; an input is flagged when
>= 2 features fall outside. `/drift` reports the flagged fraction over the last 200 inputs. Reference check: 3% of sampled HAM test images flagged vs 89% of sampled ISIC 2020 images.
A sustained flagged fraction above 0.10 should trigger a review. This detects input shift, not performance loss; there is no outcome feedback in the service.

## Records
Changes are logged in `Changelog.md`; model files are identified by sha256 in `packaging/models/manifest.json` (generated locally, files not committed).
