# Experiments log

Every attempt is recorded, including failures. Numbers come only from training logs
(`checkpoints/<run>/train.log`, `training_history.json`) or eval JSON in `docs/runs/`.
Checkpoints and logs are not committed (gitignored).

## Split and protocol

- Split: `grouped_tvt` (new in `Training_Model.py`, `make_split_tvt`): lesion-grouped
  ~70/15/15 train/val/test, StratifiedGroupKFold(20 folds, seed 42) stratified on dx,
  3 folds test, 3 folds val, 14 folds train. Manifest: `docs/split_manifest_tvt.csv`;
  summary: `docs/split_summary_tvt.json`.
- Split sizes (valid images 10015, lesions 7470):

| split | images | lesions | melanoma images | melanoma lesions |
|---|---|---|---|---|
| train | 7009 | 5230 | 779 | 430 |
| val   | 1503 | 1122 | 166 | 92 |
| test  | 1503 | 1118 | 168 | 92 |

  Lesion overlap between splits: 0 / 0 / 0.
- Selection: checkpoint (early stopping on val loss) and decision threshold
  (`scripts/evaluate.py`, highest threshold with val melanoma sensitivity >= 0.65) use VAL only.
- Test: evaluated once per final candidate with `scripts/evaluate.py --test`. Never used for tuning.
- Metrics: image-level. 95% CIs: percentile bootstrap over lesion_id, B=2000, seed 42.
- Targets (owner): accuracy >= 0.90 AND melanoma sensitivity >= 0.65, both on TEST.
  A majority-class predictor scores about 0.889 accuracy on this data (melanoma ~11%),
  so the two targets may conflict.
- Single-run caveat: one seed per recipe unless stated. Seed-to-seed variation is not yet measured.

## Results table

| run | ET start | commit | config | best epoch | val acc @0.5 | val mel sens @0.5 | val threshold | val acc @t | val mel sens @t | test acc @t | test mel sens @t | status / notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_grouped (prior, pre-tvt) | - | 1dcfc8f | ResNet-18, grouped 80/20, seed unset | 5 | 0.878 | 0.574 | - | - | - | not measured | not measured | Reference only (grouped val = selection set). From `checkpoints/train_grouped.log`. |
| baseline_tvt | 2026-12-06 21:01 (ends 21:09) | feat/test-split-and-improve (this branch) | ResNet-18 ImageNet init, Adam 1e-4, bs 32, 10 max ep, patience 3, grouped_tvt, seed 42, unchanged recipe | 3 (val loss 0.2539) | 0.9029 | 0.578 | 0.2979 (highest val t with sens >= 0.65) | 0.8796 | 0.651 | 0.8696 (CI 0.848-0.890) | 0.679 (CI 0.581-0.772) | Early stop at epoch 6. Test @0.5: acc 0.886 (CI 0.866-0.906), sens 0.583 (CI 0.486-0.680), AUC 0.892. Test AUC 0.892 (CI 0.862-0.920). Full JSON: docs/runs/baseline_tvt.json. Test evaluated once. |

## Baseline result (grouped_tvt, ResNet-18, unchanged recipe)

Source: `checkpoints/exp_baseline_tvt/train.log` (training) and `docs/runs/baseline_tvt.json` (evaluation).
Best checkpoint = epoch 3 by val loss (0.2539). Early stopping at epoch 6.

Val (1503 images, 1122 lesions) at t=0.5: accuracy 0.903, balanced 0.761, AUC 0.906, melanoma sens 0.578, spec 0.943.
Val at val-chosen t=0.2979: accuracy 0.880, balanced 0.779, sens 0.651, spec 0.908.

Test (1503 images, 1118 lesions), evaluated once:

| operating point | accuracy (95% CI) | melanoma sens (95% CI) | melanoma spec | AUC (95% CI) |
|---|---|---|---|---|
| t = 0.5 | 0.886 (0.866-0.906) | 0.583 (0.486-0.680) | 0.924 | 0.892 (0.862-0.920) |
| t = 0.2979 (val-chosen) | 0.870 (0.848-0.890) | 0.679 (0.581-0.772) | 0.894 | 0.892 (0.862-0.920) |

Target status on TEST (accuracy >= 0.90 AND melanoma sens >= 0.65):
- Accuracy target: NOT met at either point (0.886 and 0.870; CIs both sit below 0.90).
- Sensitivity target: met at the val-chosen point (0.679), but the CI lower bound is 0.581, so the result is not robust. Not met at t=0.5.
- Combined target: NOT met.
- Single run, single seed. Seed variation is not yet measured. CIs are lesion-bootstrap, not a seed CI.

Note: the test evaluation of the baseline is a measurement of the unchanged recipe, not a tuning step. Later candidates still get one test evaluation each, chosen on val.

## Benchmark (scripts/benchmark_configs.py, weights=None, fp32, num_workers=0)

Measured on this machine (RTX 5060 8 GB, 30 timed iterations after 3 warm-up), `docs/benchmark_configs.json`
and `docs/benchmark_configs_b16.json`:

| config | bs | res | train step (s) | load per batch (s) | peak GPU (GB) | fits 8 GB |
|---|---|---|---|---|---|---|
| resnet18 | 32 | 224 | 0.043 | 0.139 | 0.97 | yes |
| resnet50 | 32 | 224 | 0.122 | 0.139 | 3.20 | yes |
| efficientnet_b0 | 32 | 224 | 0.070 | 0.138 | 3.09 | yes |
| efficientnet_b3 | 32 | 300 | 4.185 | 0.149 | 10.25 | NO (spill, unusable) |
| efficientnet_b3 | 16 | 300 | 0.130 | 0.072 | 5.23 | yes (bs 16) |

Data loading dominates for the 224px backbones (num_workers=0 means load and step run in sequence).
Calibration: the baseline run took about 8 minutes including the dataset scan for 7 epochs, so the
observed epoch is about 60 s. Model estimate for ResNet-18: 220 batches x (0.139 + 0.043) + val ~7 s = 47 s, so
the observed factor is about 1.27 (scan and overhead). Used in the estimates below.

## Phase B plan and Eastern-time estimates (not started; awaiting coordinator go)

Rules: each lever is judged on VAL only (checkpoint by val loss, threshold by val sensitivity >= 0.65).
Test is evaluated once, for the final recipe only, and for the baseline already done. No test-based
selection across levers.

Estimated per run (epoch time x epochs; max 10 epochs, patience 3, so 4 to 10 epochs. Baseline
took 7 epochs):

| run | per epoch (est.) | 4-10 epochs (+ ~1 min scan) | ET if started 21:20 (typical 7 epochs) |
|---|---|---|---|
| ResNet-18 bs32 (lever: focal / class-weighted loss, stronger aug) | ~60 s | 5-11 min | ~21:29 (7 ep ~8 min) |
| EfficientNet-B0 bs32 224 | ~67 s | 5-12 min | ~21:30 |
| ResNet-50 bs32 224 | ~82 s | 6-14 min | ~21:31 |
| EfficientNet-B3 bs16 300 | ~124 s | 9-21 min | ~21:35 |
| Threshold sweep, TTA (eval only, on existing ckpt, val first) | - | ~1-3 min each | - |
| Final recipe 3-seed check (seeds 42, 43, 44) | ~60-124 s | 3 x 5-12 min (ResNet-18 or chosen backbone) | ~22:00 if ResNet-18 |

Sweep (sequential, one GPU job at a time, typical 7 epochs):
- Melanoma val-threshold lever: eval-only, no training (~2 min), done first on baseline.
- Loss lever (class-weighted or focal): 1 run, ~8 min.
- Augmentation lever (stronger torchvision transforms): 1 run, ~8 min.
- Backbone levers: EfficientNet-B0 ~9 min, ResNet-50 ~11 min, EfficientNet-B3 bs16 ~17 min.
- TTA: eval-only, ~2 min.
- 3-seed check of the final recipe: 3 x ~8-12 min.
- Total: about 75-95 min of compute for the whole sweep (ET finish ~22:40-23:00 if started 21:20). Not counting coordinator review gaps.

Notes:
- Per-run time is roughly 8-12 min for ResNet-18 scale and up to about 20 min for EfficientNet-B3. Estimates are dominated by CPU decode with num_workers=0 (per the setting). Raising num_workers would speed things up but changes the recipe's runtime, so it was not done.
- Weights needed for Phase B: torchvision ImageNet weights for resnet50, efficientnet_b0 and efficientnet_b3 (downloads, need explicit user approval). The benchmark used random init and no downloads.
- EfficientNet-B3 at bs 32 does not fit 8 GB, so Phase B B3 runs use bs 16, which changes batch size and LR scaling. This is a documented deviation.
