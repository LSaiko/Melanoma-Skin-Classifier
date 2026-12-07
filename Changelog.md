# Changelog — Melanoma-Skin-Classifier

Dates from git history (3 commits).

## Unreleased (branch `feat/grouped-default-and-training`)
- `grouped` is now the default split in `make_split()` and `--split`; `image` stays selectable. Tests, README, MODEL_CARD, CLAUDE.md and overview updated to match.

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
