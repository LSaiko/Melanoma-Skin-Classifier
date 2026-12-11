# Changelog — Melanoma-Skin-Classifier

## Unreleased (branch `feat/packaging`, from `feat/external-validation`)
- CI installs `requirements-service.txt` and new `requirements-dev.txt` (pytest, onnx, httpx) on both Python versions so `tests/test_packaging.py` runs instead of skipping.
- Packaging of the frozen ensemble, **research only, not externally validated**: `scripts/export_onnx.py` (3 B3 members -> ONNX, parity vs PyTorch max prob diff 4e-8 per member), `service/` (FastAPI `/predict`, `/health`, `/drift`; ONNX Runtime, TTA6, frozen threshold 0.5040, warning text in every response), `Dockerfile` + `requirements-service.txt` (built and smoke-tested locally; models not in git), `docs/change_control.md` (PCCP-style: allowed changes, bounds, revalidation incl. external set), input-drift check (`service/drift_reference.json` from HAM train; flags 3% of HAM test vs 89% of ISIC 2020 sample). Service ensemble vs PyTorch on 12 HAM test images: max prob diff 9e-4. 5 tests in `tests/test_packaging.py` (skip without onnx/onnxruntime/fastapi). No training.

## Unreleased (branch `feat/external-validation`, from master after PR #8)
- README: prominent failed-external-validation warning (HAM-only numbers must not be quoted without sensitivity 0.106 / AUC 0.716 on ISIC 2020; `Inference.py` ResNet-18 not evaluated).
- External validation RESULT on ISIC 2020 (5,503 images after pHash de-dup, 559 melanoma; frozen B3 x3 TTA6 ensemble, threshold 0.5040): sensitivity 0.106 (0.081-0.133), specificity 0.989, AUC 0.716 (0.688-0.743), patient-level bootstrap. HAM test reference on the same pipeline 0.708 / 0.926. The model does NOT transfer at the frozen threshold; ECE 0.067, flat reliability above p=0.4. 497 pHash removals were mostly false positives (post-hoc check); an all-6000 row is reported beside the primary. `docs/external/`, `scripts/external_validate.py` (resumable, 7 synthetic-data tests).
- Protocol for external validation on ISIC Archive (ISIC 2020 training collection, public API, no token) written to `docs/experiments.md` BEFORE any download or external scoring: frozen 3-seed EfficientNet-B3 300 px TTA6 ensemble, threshold 0.5040 from HAM val, pHash + exact-hash de-duplication against HAM10000, patient-level bootstrap CIs, calibration (ECE, reliability) and age/sex/site subgroups. No training.

## Unreleased (branch `feat/cross-val`, stacked on `feat/more-levers`, PR #5)
- Lesion-grouped 5-fold cross-validation of the frozen PR #5 recipe (EfficientNet-B3, 300 px, 3-seed TTA6 ensemble, inner-val threshold at sens >= 0.70). Pool = grouped_tvt train + val lesions (8512 images); original test lesions excluded.
- Out-of-fold results (lesion-bootstrap CI): accuracy 0.884 (0.876-0.892), NOT meeting the 0.90 target; melanoma sensitivity 0.737 (0.702-0.773), met; specificity 0.902; AUC 0.916. Details: `docs/experiments.md`, `docs/cv/cv_results.json`, `MODEL_CARD.md`.
- The PR #5 test figure (accuracy 0.908, third look) should not be quoted without this out-of-fold accuracy beside it.
- `Training_Model.py`: `--split-manifest` (fixed train/val/heldout CSV) for CV.
- `scripts/cv_runner.py`: resumable CV runner (make/train/eval/report). Waits for a free GPU before each training (scheduling only).
- Run interrupted twice (a pause for another GPU job; a machine reboot around 10:34 ET). Resumed without repeating finished work; only fold 4 seed 42 was redone.


Dates from git history (3 commits).

## Unreleased (branch `feat/test-split-and-improve`)
- Experiments (val-selected, test once): EfficientNet-B3 (bs16, deviation), class-weighted CE, base aug, grouped_tvt, split seed 42. Val (3 seeds, mean): acc 0.899, sens 0.651 (by construction), spec 0.930, AUC 0.924. Seed 42 test (single evaluation, val-chosen threshold 0.7565): acc 0.894 (CI 0.876-0.912), sens 0.607 (CI 0.509-0.700), spec 0.930, AUC 0.909. Neither 0.90 accuracy nor 0.65 sensitivity met on test. Details: `docs/experiments.md`, `docs/runs/`.
- Backbones (val only, class-weighted CE, seed 42): ResNet-50 val acc 0.891; EfficientNet-B0 0.899; EfficientNet-B3 bs16 0.910 (best on val).
- Failure recorded: first EfficientNet-B3 seeds 43/44 used the training seed for the split (split mismatch). Fixed with `--split-seed` (default 42). Invalid runs quarantined, not used.
- `--arch`, `--loss {ce,weighted_ce,focal}`, `--aug {base,strong}`, `--split-seed` added; defaults unchanged (resnet18, ce, base, seed 42).

## Unreleased (branch `feat/test-split-and-improve`, earlier entries)
- Add `make_split_tvt()` and `--split grouped_tvt`: lesion-grouped ~70/15/15 train/val/test (StratifiedGroupKFold, 20 folds, seed 42, stratified on dx; 3 folds test, 3 val, 14 train). CLI default stays `grouped` so earlier results reproduce; experiments pass `grouped_tvt` explicitly. Adds `--seed` (default 42) seeding torch and numpy.
- Split manifest `docs/split_manifest_tvt.csv` and summary `docs/split_summary_tvt.json` (`scripts/write_split_manifest.py`). Zero lesion overlap across splits. Sizes: train 7009 images / 5230 lesions; val 1503 / 1122; test 1503 / 1118. Melanoma images: 779 / 166 / 168.
- `scripts/evaluate.py`: val and test metrics for one checkpoint; threshold chosen on val (highest threshold with val melanoma sensitivity >= 0.65); lesion-bootstrap 95% CIs (B=2000). Test only with `--test`, once per output file.
- `scripts/benchmark_configs.py`: per-backbone step time, load time, peak GPU memory.
- Baseline (unchanged recipe, grouped_tvt, seed 42): best epoch 3 by val loss, early stop at 6. Test at val-chosen threshold 0.2979: accuracy 0.870, melanoma sensitivity 0.679 (CI 0.581-0.772). Test at 0.5: accuracy 0.886, sensitivity 0.583. Accuracy target 0.90 not met. Details in `docs/experiments.md` and `docs/runs/baseline_tvt.json`.
- Tests: 6 synthetic-data tests for the 3-way split, threshold picker, metrics and bootstrap (20 total).

## Unreleased (branch `feat/grouped-default-and-training`)
- `grouped` is now the default split in `make_split()` and `--split`; `image` stays selectable. Tests, README, MODEL_CARD, CLAUDE.md and overview updated to match.
- Full training run (grouped default, seed 42, 10 max epochs): early stop at epoch 8, best = epoch 5. Grouped val (selection set, optimistic): accuracy 0.878, balanced accuracy 0.745, AUC 0.881, melanoma sensitivity 0.574, specificity 0.916. Added `scripts/eval_grouped.py` and `docs/eval_grouped.json`. MODEL_CARD results filled.

## Unreleased (branch `feat/lesion-grouped-split`)
- Add `make_split()` in `Training_Model.py` and `--split {image,grouped}` (default `image`, unchanged behaviour). `grouped` uses `StratifiedGroupKFold` by `lesion_id`, seed 42.
- Add `scripts/leakage_check.py` and `docs/leakage_check.json`. Default image split: 38.14% of val images (764/2003) share a lesion with train. Grouped: 0.
- Tests: synthetic checks for grouped disjointness, ~80/20 sizes, image split equal to `train_test_split`, and unknown mode error.
- MODEL_CARD: real leakage numbers. No weights or images on this machine, so no performance metrics exist; metric tables stay TODO.

## Unreleased (branch `ci/add-tests-and-ci`)
- Tests: `tests/test_melanoma.py` (8 tests, synthetic data, CPU) and GitHub Actions workflow `tests.yml`.

## Docs (branch `docs/claude-docs-and-model-cards`)
- Docs: add `CLAUDE.md`, `overview_architecture.md`, `MODEL_CARD.md`, this changelog.

## 2026-05-17
- Fix portability, GPU support, deprecated API; sync utility modules.

## 2026-04-13
- Fix `Inference.py`: encoding declaration, unused import, `torch.load`, makedirs.
- Initial commit: HAM10000 melanoma classifier with Grad-CAM inference.
