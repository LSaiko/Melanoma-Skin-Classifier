# CLAUDE.md — Melanoma-Skin-Classifier

ResNet-18 (ImageNet-pretrained) binary classifier, Melanoma vs Non-Melanoma, on HAM10000, with a 4-panel Grad-CAM report. See `README.md`, `MODEL_CARD.md`, `overview_architecture.md`.

## Claude role
**Reviewer / maintainer only.** No runtime Claude call. A future Synthesizer (explain borderline cases, never reclassify) is possible but **not implemented**; if added, Claude must receive only the prediction JSON, never the image, and must never change the label.
- NEVER: state a performance number that is not in a training log/history. None is recorded in the repo: write `TODO`.
- NEVER: present output as diagnosis or medical advice; reports already say "for medical reference only".
- NEVER: commit `checkpoints/`, `results/` or `data/` (HAM10000, licence terms apply).

## Confidence
Current report labels (`Inference.py`): High > 85%, Moderate > 65%, otherwise Low. Portfolio three-band routing (HIGH >= 0.80, AMBIGUOUS 0.55–0.79, LOW < 0.55) is **not** used here. **TODO (owner):** align, and note that for a two-class model max-probability is always >= 0.50.

## Commands
```
pip install -r requirements.txt
python Training_Model.py --img-dir data/images --csv data/images/HAM10000_metadata.csv --epochs 10
python Inference.py --image path/to/lesion.jpg
```

## Conventions
Adam lr 1e-4, WeightedRandomSampler for class imbalance, early stopping on val loss (patience 3). Splits (`--split`): `grouped` = 80/20 grouped by `lesion_id` (CLI default, kept so earlier results reproduce); `grouped_tvt` = lesion-grouped ~70/15/15 train/val/test, **used by the experiments flow (pass it explicitly)**; `image` = legacy stratified image-level split, which leaks lesions into validation. Test is evaluated only by `scripts/evaluate.py --test`, once per final candidate; thresholds are chosen on val. Results: `docs/experiments.md`. Palette for new charts: `#22d3ee`, `#f97316`, `#94a3b8`.

## External validation (feat/external-validation)
Frozen B3 x3 TTA6 ensemble scored on ISIC 2020 images outside HAM10000 (`scripts/external_validate.py`, results in `docs/external/`, protocol and numbers in `docs/experiments.md`). Result: sensitivity 0.106, AUC 0.716 at the frozen threshold, i.e. no transfer; do not quote HAM-only numbers without it. Raw ISIC images live in `C:/Users/Admin/Projects/_data/isic_external` (never commit). The ResNet-18 report tool in `Inference.py` was not evaluated.

## Packaging (feat/packaging)
`python scripts/export_onnx.py` -> `packaging/models/*.onnx` (gitignored); `uvicorn service.app:app`; `docker build -t melanoma-service .`. Every response carries the not-externally-validated warning and the frozen threshold; do not remove it. Rules for changing the model: `docs/change_control.md`. No DataLoader workers or training are involved (Windows: paths via pathlib).

## Regulatory language (IEC 62304 / ISO 14971)
Research/education only. Lifecycle and risk wording is design awareness, not a compliance claim. Tests: `pytest` (synthetic data, CPU, no downloads); CI: `.github/workflows/tests.yml`.
