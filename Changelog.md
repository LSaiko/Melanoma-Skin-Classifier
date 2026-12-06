# Changelog — Melanoma-Skin-Classifier

Dates from git history (3 commits).

## Unreleased (branch `ci/add-tests-and-ci`)
- Tests: `tests/test_melanoma.py` (8 tests, synthetic data, CPU) and GitHub Actions workflow `tests.yml`.

## Docs (branch `docs/claude-docs-and-model-cards`)
- Docs: add `CLAUDE.md`, `overview_architecture.md`, `MODEL_CARD.md`, this changelog.

## 2026-05-17
- Fix portability, GPU support, deprecated API; sync utility modules.

## 2026-04-13
- Fix `Inference.py`: encoding declaration, unused import, `torch.load`, makedirs.
- Initial commit: HAM10000 melanoma classifier with Grad-CAM inference.
