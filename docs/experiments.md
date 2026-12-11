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
| wce_tvt (class-weighted CE) | ~21:11 (ends ~21:20) | (this branch) | ResNet-18, loss weighted_ce (inverse-frequency weights 0.5625 / 4.4987 on top of the sampler), aug base, bs 32, seed 42, otherwise unchanged | 3 (val loss 0.5078) | 0.7844 | 0.861 | 0.9177 | 0.8995 | 0.651 | not run (not a final candidate) | not run | Early stop at epoch 6. Val AUC 0.911. Checkpoint selected by weighted val loss. Val-only, see docs/runs/wce.json. |
| effb3_wce_s43 (fixed split, rerun) | rerun (log ends 22:35) | (this branch) | EfficientNet-B3 bs16 weighted CE, split seed 42, train seed 43 | 6 (val loss 0.2585) | 0.9009 | 0.614 | 0.4683 | 0.9015 | 0.651 | not run | not run | Val-only seed check. Val AUC 0.9263. |
| effb3_wce_s44 (fixed split, rerun) | rerun (log ends 22:46) | (this branch) | EfficientNet-B3 bs16 weighted CE, split seed 42, train seed 44 | 7 (val loss 0.2959) | 0.8955 | 0.602 | 0.3885 | 0.8849 | 0.651 | not run | not run | Val-only seed check. Val AUC 0.9170. |
| INVALID effb3_wce_s43 and effb3_wce_s44 (first attempt) | ~22:03 to ~22:50 | (this branch, before fix) | EfficientNet-B3 bs16 weighted CE, seeds 43/44 | - | - | - | - | - | - | - | - | FAILURE, discarded. The trainer and evaluator tied the lesion split to --seed, so seeds 43/44 trained on a different split from the evaluator (default 42). Their 'val' sets overlapped their own training data (val AUC ~0.97 at eval vs ~0.87 in the training log). Fixed by adding --split-seed (default 42, fixed for all runs). Quarantined as checkpoints/INVALID_split_effb3_wce_s43, _s44 and docs/runs/INVALID_split_effb3_wce_s4{3,4}.json. Not used in any result. |
| aug_strong_tvt (strong torchvision aug) | ~21:20 (ends ~21:29) | (this branch) | ResNet-18, aug strong (RandomResizedCrop 0.6-1.0, rotation 90, ColorJitter 0.3/0.3/0.2/0.05), loss ce, bs 32, seed 42 | 8 (val loss 0.2694) | 0.8862 | 0.633 | 0.4953 | 0.8882 | 0.651 | not run (not a final candidate) | not run | Ran all 10 epochs, no early stop. Val AUC 0.902. Val-only, see docs/runs/aug_strong.json. |
| r50_wce_s42 (ResNet-50, weighted CE) | ~21:33 (ends 21:40) | (this branch) | ResNet-50 ImageNet init (IMAGENET1K_V2), weighted_ce, aug base, bs 32, 224px, seed 42 | 4 (val loss 0.2916); early stop epoch 7 | 0.9002 | 0.578 | 0.3536 | 0.8909 | 0.651 | not run | not run | Val-only (not final). Val AUC 0.914, spec 0.921. |
| effb0_wce_s42 (EfficientNet-B0, weighted CE) | ~21:40 (ends 21:48) | (this branch) | EfficientNet-B0 ImageNet init (IMAGENET1K_V1), weighted_ce, aug base, bs 32, 224px, seed 42 | 8 (val loss 0.3166); ran all 10 epochs, no early stop | 0.8922 | 0.657 | 0.5711 | 0.8989 | 0.651 | not run | not run | Val-only (not final). Val AUC 0.910, spec 0.930. |
| effb3_wce_s42 (EfficientNet-B3, weighted CE, bs16 deviation) | ~21:49 (ends 22:00) | (this branch) | EfficientNet-B3 ImageNet init (IMAGENET1K_V1), weighted_ce, aug base, bs 16 (confound: bs32 does not fit 8 GB), 224px input (not native 300), seed 42 | 6 (val loss 0.2857); early stop epoch 9 | 0.8916 | 0.735 | 0.7565 | 0.9102 | 0.651 | not run | not run | Val-only (not final). Val AUC 0.929, spec 0.942. |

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

## Step 1 and 2 and 3 results (val only; test NOT evaluated for these candidates)

Val accuracy and sensitivity at the val-chosen threshold (highest val threshold with val mel sens >= 0.65):

| run | val threshold | val acc | val mel sens | val mel spec | val AUC | val bal acc |
|---|---|---|---|---|---|---|
| baseline (CE, base aug) | 0.2979 | 0.8796 | 0.6506 | 0.9080 | 0.9055 | 0.7793 |
| class-weighted CE | 0.9177 | 0.8995 | 0.6506 | 0.9304 | 0.9110 | 0.7905 |
| strong aug (CE) | 0.4953 | 0.8882 | 0.6506 | 0.9177 | 0.9024 | 0.7842 |

Val sensitivity vs specificity vs accuracy frontier (thresholds 0.05 to 0.95, val only):

| t | baseline sens / spec / acc | class-weighted CE sens / spec / acc | strong aug sens / spec / acc |
|---|---|---|---|
| 0.05 | 0.873 / 0.789 / 0.798 | 0.982 / 0.571 / 0.617 | 0.940 / 0.658 / 0.689 |
| 0.10 | 0.831 / 0.832 / 0.832 | 0.952 / 0.614 / 0.651 | 0.904 / 0.722 / 0.742 |
| 0.15 | 0.741 / 0.858 / 0.845 | 0.946 / 0.648 / 0.681 | 0.843 / 0.759 / 0.768 |
| 0.20 | 0.717 / 0.873 / 0.856 | 0.934 / 0.672 / 0.701 | 0.837 / 0.797 / 0.801 |
| 0.25 | 0.681 / 0.886 / 0.863 | 0.916 / 0.689 / 0.714 | 0.789 / 0.828 / 0.824 |
| 0.30 | 0.645 / 0.908 / 0.879 | 0.898 / 0.706 / 0.727 | 0.759 / 0.851 / 0.841 |
| 0.35 | 0.614 / 0.918 / 0.885 | 0.892 / 0.728 / 0.747 | 0.735 / 0.876 / 0.860 |
| 0.40 | 0.590 / 0.926 / 0.889 | 0.880 / 0.742 / 0.757 | 0.699 / 0.893 / 0.872 |
| 0.45 | 0.590 / 0.934 / 0.896 | 0.867 / 0.760 / 0.772 | 0.681 / 0.910 / 0.885 |
| 0.50 | 0.578 / 0.943 / 0.903 | 0.861 / 0.775 / 0.784 | 0.633 / 0.918 / 0.886 |
| 0.55 | 0.554 / 0.951 / 0.907 | 0.837 / 0.785 / 0.790 | 0.620 / 0.930 / 0.896 |
| 0.60 | 0.530 / 0.958 / 0.911 | 0.831 / 0.800 / 0.804 | 0.572 / 0.938 / 0.898 |
| 0.65 | 0.494 / 0.962 / 0.910 | 0.819 / 0.820 / 0.820 | 0.536 / 0.944 / 0.899 |
| 0.70 | 0.482 / 0.968 / 0.914 | 0.813 / 0.841 / 0.838 | 0.518 / 0.952 / 0.904 |
| 0.75 | 0.470 / 0.975 / 0.919 | 0.789 / 0.858 / 0.850 | 0.476 / 0.962 / 0.908 |
| 0.80 | 0.452 / 0.981 / 0.923 | 0.765 / 0.880 / 0.867 | 0.434 / 0.971 / 0.912 |
| 0.85 | 0.416 / 0.985 / 0.922 | 0.729 / 0.897 / 0.878 | 0.380 / 0.976 / 0.910 |
| 0.90 | 0.398 / 0.990 / 0.924 | 0.687 / 0.919 / 0.894 | 0.283 / 0.985 / 0.908 |
| 0.95 | 0.319 / 0.994 / 0.919 | 0.584 / 0.951 / 0.911 | 0.235 / 0.995 / 0.911 |

Selection on val: class-weighted CE is best at the val-chosen sensitivity point (val acc 0.8995, sens 0.651, spec 0.930), ahead of strong aug (0.8882) and the baseline (0.8796). Val accuracy 0.90 is not reached by any of the three; class-weighted CE is 0.0005 short. Not yet evaluated on test (not a final candidate).

## Final candidate: EfficientNet-B3, bs16, class-weighted CE (seed 42), and 3-seed check

Recipe: ImageNet-pretrained EfficientNet-B3 (torchvision IMAGENET1K_V1, official download), 2-class head, 224px input (NOT the native 300px), Adam lr 1e-4, batch size 16 (DEVIATION: bs32 does not fit 8 GB; confound: different batch size from the bs32 backbones and the ResNet-18 baseline), inverse-frequency class-weighted CE on top of the sampler (weights 0.5625 / 4.4987), base augmentation, grouped_tvt split with split seed 42 for all runs, train seeds 42/43/44 varying init, sampler and augmentation only. Checkpoint = best val loss (weighted). Threshold = highest val threshold with val melanoma sensitivity >= 0.65.

Val (1503 images, 1122 lesions) at the val-chosen threshold, per seed:

| seed | threshold | val acc | val mel sens | val mel spec | val AUC | val bal acc |
|---|---|---|---|---|---|---|
| 42 | 0.7565 | 0.9102 | 0.6506 | 0.9424 | 0.9292 | 0.7965 |
| 43 | 0.4683 | 0.9015 | 0.6506 | 0.9327 | 0.9263 | 0.7916 |
| 44 | 0.3885 | 0.8849 | 0.6506 | 0.9140 | 0.9170 | 0.7823 |
| mean (sd, n-1) | | 0.8989 (0.0128) | 0.6506 (0.0000) | 0.9297 (0.0144) | 0.9242 (0.0063) | 0.7901 (0.0072) |

Val: the 0.90 accuracy target is met by seed 42 only; the 3-seed mean is 0.8989. Sensitivity is 0.65 by construction (threshold chosen on val).

TEST (evaluated ONCE, seed-42 candidate only, at the val-chosen threshold 0.7565; docs/runs/effb3_wce_s42.json):
- Accuracy 0.8942 (95% lesion-bootstrap CI 0.876 to 0.912). Target 0.90: NOT met.
- Melanoma sensitivity 0.6071 (CI 0.509 to 0.700). Target 0.65: NOT met.
- Melanoma specificity 0.9303 (CI 0.915 to 0.946); AUC 0.9089 (CI 0.880 to 0.933); balanced accuracy 0.7687.
- Confusion matrix (rows true non-mel, mel; cols pred): [[1242, 93], [66, 102]].
- Combined target (acc >= 0.90 AND sens >= 0.65): NOT met on test.
- For reference only, the fixed 0.5 operating point on the same single test evaluation: accuracy 0.8749 (CI 0.856 to 0.895), sensitivity 0.7083 (CI 0.613 to 0.793). Sensitivity 0.65 is met here, but accuracy is not, so no operating point on this run meets both on test.
- Single seed evaluated on test; seed variance on test is not measured (seeds 43/44 were not test-evaluated, by design).

Closest achievable operating points (from VAL only; val frontier in the JSON): the trade-off is steep. On val for seed 42, the chosen threshold gives higher accuracy (0.9102) than t=0.5 (0.8916). Test accuracy at the val-chosen point is 0.894, which is below 0.90.

Honest conclusion: on TEST neither target is met for this recipe. The val accuracy 0.90 is met only by seed 42 (3-seed mean 0.8989), and the test accuracy falls short of 0.90 by about 0.006 at the chosen point. Ranking among backbones and losses was done on val. The majority-class predictor scores about 0.889 accuracy on this split, so the accuracy target leaves almost no headroom.

## Phase 2: more levers (branch feat/more-levers, off feat/test-split-and-improve)

Protocol: every choice is made on VAL only. Test has now been looked at twice (baseline; B3 candidate
seed 42). Any test result in this section is a THIRD look at the same test set, so the number is
optimistic-leaning and not a clean held-out estimate. Single GPU job at a time. Split seed 42 for all runs.
No new downloads: all weights are already in the local torch cache.

Common recipe unless stated: EfficientNet-B3 (ImageNet IMAGENET1K_V1), weighted CE (inverse-frequency
weights on top of the sampler), Adam lr 1e-4, bs 16, base augmentation, patience 3, grouped_tvt, split seed 42.

### Levers run (train seed 42, one run each, all val-only)
| run | change vs common recipe | max epochs | input |
|---|---|---|---|
| exp_l4_b3_300_wce_s42 | lever 4: native resolution | 10 | 300 px |
| exp_l5_b3_224_adamw_cos_s42 | lever 5: AdamW wd 1e-4 + cosine LR over 15 epochs | 15 | 224 px |
| exp_ls01_b3_224_wce_s42 | label smoothing 0.1 | 10 | 224 px |
| exp_focal_b3_224_s42 | focal loss gamma 2 (no class weights; sampler kept) | 10 | 224 px |
Reference (already run): exp_effb3_wce_s42 (same as the common recipe).

### Pre-declared selection rule (val only, decided BEFORE these runs finished)
Score each run's single seed-42 model with `scripts/eval_ensemble_tta.py --tta tta6` (6 views).
Winner recipe = the run (including the reference) with the highest VAL AUC of the TTA6 model. AUC is
threshold-free, so the threshold is not used for ranking. Ties go to the lower-cost run.
The single-seed AUC noise (sd ~0.006 across seeds in the baseline sweep) is acknowledged; a small
gap is not evidence of a real improvement.

### Pre-declared final candidate (to be frozen before the test run)
- Recipe: winner of the selection rule above, trained with train seeds 42, 43, 44 (split seed 42).
- Members: those three checkpoints, `checkpoints/<winner>_s42`, `_s43`, `_s44`.
- Views: TTA6 (identity, hflip, vflip, rot90, rot180, rot270), ensemble = mean over all members x views.
- Threshold rule: highest threshold t with VAL melanoma sensitivity >= 0.70 on the ensemble (margin rule).
  Motivation, stated openly: the exact 0.65 val rule gave test sensitivity 0.607 on the earlier candidate.
  The margin was chosen AFTER seeing that test result, so it is a repeat-look choice. The val
  bootstrap (see below) supports it independently of test: the exact-0.65 rule holds sens >= 0.65 on
  a fresh lesion resample only about 45% of the time.
- Test: evaluated once, `scripts/eval_ensemble_tta.py --test`, with lesion-bootstrap 95% CIs (B=2000).
  The test result is reported as a third look at the same test set.

### Phase 2 selection results (val only, TTA6, train seed 42 for every candidate)
Source: docs/runs/phase2_val_<run>_tta6.json (val only; no test section in these files).

| run | val AUC (TTA6) | val acc @ val threshold (sens 0.65) | val threshold | rule |
|---|---|---|---|---|
| exp_effb3_wce_s42 (reference, 224) | 0.9337 | 0.9168 | 0.6834 | |
| exp_l4_b3_300_wce_s42 (300 px) | 0.9359 | 0.9255 | 0.7305 | WINNER (highest val AUC) |
| exp_l5_b3_224_adamw_cos_s42 | 0.9231 | 0.9062 | 0.6688 | |
| exp_ls01_b3_224_wce_s42 (label smoothing 0.1) | 0.9256 | 0.9049 | 0.6681 | |
| exp_focal_b3_224_s42 | 0.9201 | 0.9075 | 0.5448 | |

Winner gap to the reference is 0.0022 AUC, below the seed noise (sd ~0.006). It was selected by the
pre-declared rule, not because it is a clear improvement. Selection was done on val only.

Final candidate: exp_l4_b3_300_wce_s42 recipe, members seeds 42, 43, 44 (`checkpoints/exp_l4_b3_300_wce_s4{2,3,4}`),
TTA6 views, ensemble mean, threshold = highest t with VAL sensitivity >= 0.70 (margin rule, declared above).

### Frozen final candidate (committed before the single test run)
- Members: exp_l4_b3_300_wce_s42, exp_l4_b3_300_wce_s43, exp_l4_b3_300_wce_s44 (300 px, bs16, weighted CE, Adam 1e-4, base aug, patience 3, grouped_tvt split seed 42).
- Views: TTA6. Ensemble = mean over 3 members x 6 views of softmax(melanoma).
- Threshold rule: highest t with VAL melanoma sensitivity >= 0.70 (applied unchanged to test). Motivated by the earlier test result; a repeat-look choice.
- Val (ensemble, TTA6, for reference): AUC 0.9398 at the sens-0.65 rule (t=0.5759, acc 0.9208, docs/runs/phase2_val_ens3_l4_tta6.json). The sens-0.70 point is in the same JSON's val_frontier.
- Test: one run, `scripts/eval_ensemble_tta.py --sens-target 0.70 --test`, third look at the same test set, bootstrap CIs B=2000.

### Phase 2 TEST result (third look at the same test set; optimistic-leaning, not a clean held-out estimate)
Source: docs/runs/final_effb3_300_ens3_tta6.json. Pre-declared recipe, members, views and threshold rule above, unchanged.
Threshold = 0.5040 (highest val threshold with val melanoma sensitivity >= 0.70; val acc 0.9148, val AUC 0.9398).

| operating point | accuracy (95% CI) | melanoma sens (95% CI) | melanoma spec | AUC (95% CI) |
|---|---|---|---|---|
| t = 0.5040 (frozen val rule) | 0.908 (0.890-0.927) | 0.708 (0.613-0.795) | 0.933 | 0.926 (0.901-0.948) |
| t = 0.5 (reference only) | 0.908 (0.889-0.927) | 0.708 (0.613-0.795) | 0.933 | 0.926 |

Confusion matrix at t=0.504 (rows true non-mel / mel; cols pred): [[1246, 89], [49, 119]].
Targets on test (acc >= 0.90 AND mel sens >= 0.65): point estimates MET (0.908, 0.708). Accuracy CI lower bound is 0.890, so
the accuracy target is not established with confidence. Sensitivity CI lower bound 0.613 is below 0.65.
Reading: both targets are met at the point estimate on a test set that has been used three times, so it is optimistic-leaning.
A clean estimate needs a fresh held-out set or cross-validation (not run).

## Cross-validation of the PR #5 recipe (branch feat/cross-val; protocol committed before any held-out score)

Purpose: a less noisy estimate of the frozen PR #5 recipe than the single test look. Not free of selection
bias (see the last point below).

- Recipe, unchanged: EfficientNet-B3, 300 px, batch 16, weighted CE (inverse frequency on top of the sampler),
  Adam lr 1e-4, base augmentation, patience 3, max 10 epochs. Checkpoint = lowest inner-val loss.
  Scoring = 6-view TTA (identity, hflip, vflip, rot90/180/270), ensemble = mean over seeds and views.
  Threshold = highest inner-val threshold with melanoma sensitivity >= 0.70 (the PR #5 margin rule).
- Pool: grouped_tvt TRAIN + VAL lesions only (8512 images). The original TEST lesions are excluded from every fold
  and remain untouched, so the PR #5 test look is not reused. Interpretation: the earlier coordinator note
  "never including the test lesions" was applied to this task.
- Outer folds: StratifiedGroupKFold(5, shuffle, random_state=42), grouped by lesion_id, stratified by dx.
  Each held-out fold is scored exactly once.
- Inner val (per fold): the first fold of StratifiedGroupKFold(5, seed 42) applied to the other 4 folds
  (about 1361 images). Inner val is used only for checkpoint choice and the threshold. Train: the remaining 4 of 5.
- Lesion overlap, checked and asserted in `scripts/cv_runner.py make`: train/inner val, train/held-out and
  inner val/held-out are all 0 lesions per fold. Manifests: docs/cv/fold{k}_manifest.csv, summary: docs/cv/folds_summary.json.
- Seeds, decision rule fixed before any held-out score: 3 training seeds (42, 43, 44) per fold if the projected
  total from the fold-0 seed-42 timing is at most 8 hours; otherwise 1 seed per fold, stated plainly in the report.
- Metrics: pooled out-of-fold accuracy, melanoma sensitivity, specificity and AUC, each with lesion-level
  bootstrap 95% CI (B=2000, seed 42). Per-fold mean and sd. Targets: accuracy >= 0.90 and sensitivity >= 0.65.
- Resumable: finished (fold, seed) trainings (done.json) and finished fold evaluations (fold{k}_eval.json) are skipped.
- Bias disclosure: the recipe (300 px, weighted CE) and the 0.70 margin were chosen using data now in these folds,
  and the margin was motivated by the earlier test result. CV is therefore not free of selection bias and is not
  a clean held-out estimate.

### Cross-validation RESULT (feat/cross-val; frozen PR #5 recipe, no re-tuning after seeing these scores)
Source: docs/cv/cv_results.json, docs/cv/fold{k}_eval.json and fold{k}_eval.npz (labels, lesion ids, probabilities only).
Pool: grouped_tvt train + val lesions (8512 images, 6352 lesions, 945 melanoma). The original TEST lesions are excluded
from every fold, so the PR #5 test set was not used by CV. Each held-out fold scored once. 3-seed TTA6 ensemble per fold
(seeds 42, 43, 44; decided before any held-out score by the 8-hour rule). Threshold per fold = highest inner-val t with
sens >= 0.70.

Pooled out-of-fold (per-fold thresholds applied to each fold's rows; lesion-level bootstrap 95% CI, B=2000, seed 42):

| metric | value | 95% CI | target | status |
|---|---|---|---|---|
| accuracy | 0.8838 | 0.8758-0.8923 | >= 0.90 | NOT MET |
| melanoma sensitivity | 0.7365 | 0.7023-0.7732 | >= 0.65 | met |
| melanoma specificity | 0.9022 | 0.8945-0.9103 | - | - |
| AUC-ROC | 0.9155 | 0.9044-0.9269 | - | - |

Per fold (mean and sd across the 5 folds):

| fold | threshold | held-out acc | held-out sens | held-out spec | held-out AUC |
|---|---|---|---|---|---|
| 0 | 0.3607 | 0.8668 | 0.7725 | 0.8785 | 0.9169 |
| 1 | 0.4743 | 0.8832 | 0.8148 | 0.8917 | 0.9365 |
| 2 | 0.4987 | 0.8907 | 0.6931 | 0.9154 | 0.9075 |
| 3 | 0.4206 | 0.8854 | 0.7196 | 0.9061 | 0.9190 |
| 4 | 0.4531 | 0.8930 | 0.6825 | 0.9193 | 0.9085 |
| mean (sd) | 0.4415 (0.0535) | 0.8838 (0.0103) | 0.7365 (0.0559) | 0.9022 (0.0170) | 0.9177 (0.0117) |

Targets: accuracy >= 0.90 is NOT met (pooled 0.884, CI upper bound 0.892; no fold reaches 0.90; the best fold, fold 4, is 0.893).
Sensitivity >= 0.65 is met pooled (0.737), but fold sensitivity ranges from 0.683 to 0.815, so individual folds sit close to the target.

Comparison with the PR #5 test look (0.908 accuracy, sens 0.708, n = 1503): the CV estimate is about 2.4 points lower on accuracy.
The test figure is a third look at the original test set and is optimistic-leaning. The two should be read together, not one alone.

Interruption and changes during the CV run (recorded for transparency):
- Fold 0 seed 42 was the one-fold benchmark (12.0 min). The run was paused once for another GPU job (a P-XDD timing test) and resumed at 08:21 ET; no repeated work.
- The machine rebooted mid-run (about 10:34 ET) and killed the background chain. train/eval/report were resumed from `scripts/cv_runner.py`; only fold 4 seed 42 was redone. All 15 trainings finished with rc 0 (`checkpoints/cv/fold{k}_s{s}/done.json`).
- `scripts/cv_runner.py` gained `wait_gpu_free()`, which waits until the GPU is free before each training. This is scheduling only; the recipe, folds and threshold rule are unchanged.
- No threshold, fold or recipe was changed after the held-out scores were seen.

Selection-bias disclosure: the recipe (300 px, weighted CE) and the 0.70 margin were chosen on val using data that appears in these folds, and the margin was motivated by the earlier test result. This CV is therefore not free of selection bias and is not a clean held-out estimate.

## Catch-rate study (branch feat/catch-rate, off master incl. PRs #5 and #6)

Goal: raise the melanoma catch rate. Operating points: primary target melanoma sensitivity 0.80; "screening mode" target 0.85.
Reference operating point from earlier (0.70) is kept for continuity. Same five lesion-grouped CV folds as PR #6
(`docs/cv/fold{k}_manifest.csv`, pool = grouped_tvt train + val, original test lesions NOT used at all).

### Protocol (written and committed before any run of this study)

1. Baseline = current model: the same 3-seed EfficientNet-B3 300 px TTA6 ensemble per fold (checkpoints/cv/fold{k}_s{42,43,44}).
   Its logits are recomputed under the same rule, so baseline and new models use identical folds and inner val.
2. Score = ensemble logit z = mean over members and views of logit(p_melanoma). Ranking is by z.
3. Inner-val operating point (per fold, once, applied once to the held-out fold): for each target tau in {0.70, 0.80, 0.85},
   t_tau = highest threshold with INNER-VAL melanoma sensitivity >= tau. Report held-out achieved sensitivity, specificity, accuracy.
4. Temperature scaling (calibration only): T fit by minimising NLL of sigmoid(z/T) on inner val, per fold. Reported as
   calibration (Brier, ECE) on held-out before and after. Temperature scaling is monotone, so it does NOT change ranking
   or any operating point under rule 3. It is NOT a discrimination gain and is not presented as one.
5. PRIMARY discrimination metric: pooled out-of-fold specificity at melanoma sensitivity tau, where the threshold is the
   highest pooled held-out threshold reaching sensitivity tau (this is the post-hoc reference definition: the 0.868 and 0.812
   reference numbers for the current model are this quantity, computed post hoc from docs/cv/*.npz). It measures ranking
   quality at a sensitivity target. It is not an operating-point claim, because the threshold uses held-out labels.
   Per-fold version: same definition within each fold; report mean and sd over the 5 folds.
6. Paired comparison: new minus baseline, same lesions in each lesion-bootstrap resample (B=2000, seed 42), each model
   with its own threshold recomputed inside the resample. Report point estimate and 95% percentile CI.
7. Step 4 (metadata branch), CPU only: logistic regression (class_weight balanced, C=1) on TRAIN-fold rows only, features =
   age (train-median imputed, standardised on train), sex one-hot (male/female/unknown), localization one-hot (fixed category list
   from the metadata file, no labels used). Fused score z_new = z_cnn + w * z_meta. w in {0, 0.25, 0.5, 1, 2} chosen per fold on
   INNER-VAL AUC (pre-declared; ties go to w = 0). Diagnostic only: metadata-only held-out AUC is reported, labelled.
8. Steps 2 (ConvNeXt-T, rank average vs inner-val score distribution) and 3 (frozen DINOv2-B features + logistic regression, rank
   fused) need downloads NOT yet approved. Their rules are pre-declared here; no code for them runs until the owner approves.
   Step 5 (auxiliary 7-class head) only if time allows; not planned.

### Decision rule: what counts as a gain (fixed before any run)

- A gain at tau is declared only if BOTH hold for the paired primary difference (new - baseline):
  (a) point estimate >= +0.01 specificity, and (b) the paired 95% CI lower bound > 0.
- Otherwise the result is "no detectable gain at tau", even if the point estimate is positive.
- Operating-point results (rule 3) are reported as measured. Any change to thresholds or fusion criteria after seeing scores is
  labelled POST-HOC in the docs.
- Failures and null results are recorded here, not dropped.

### Resumability and GPU use
- `scripts/catch_rate.py infer` (GPU, one job at a time) writes checkpoints/catch_rate/fold{k}_logits.npz; skips finished folds.
- `scripts/catch_rate.py meta` (CPU) and `fit` / `report` (CPU) need no GPU and skip finished outputs.
- Runs start only after the owner frees the GPU (P-XDD is training until about 06:00 ET).

### GPU time estimates (assuming a 06:00 ET start; not measured, from the CV timing)
- Step 1 inference (3 seeds x 6 views x inner val + held-out, 5 folds): about 15 min. Temperature and thresholds: CPU, minutes.
- Step 4 metadata branch: CPU only, under 1 min.
- Step 2 ConvNeXt-T, 5 folds x 3 seeds (not approved; needs download): about 3 to 4 h if the same schedule as B3 is used. Estimate only.
- Step 3 DINOv2-B features (one forward pass over 8512 images, plus logistic regression): about 15 min after the download.
- Step 5 auxiliary head: not planned.

### Protocol addendum: steps 2 and 3 (written and committed before any run of them)

Weights: owner approved both downloads. Cached files used: `convnext_tiny-983f1562.pth` (torchvision ConvNeXt_Tiny IMAGENET1K_V1)
and `dinov2_vitb14_pretrain.pth` (official Meta DINOv2 ViT-B/14). No other downloads.

Step 2, ConvNeXt-T (fine-tuned, same data protocol as the EfficientNet members):
- Same five folds and manifests (`docs/cv/fold{k}_manifest.csv`). Same loss (weighted CE), optimiser (Adam 1e-4), base
  augmentation, batch 16, patience 3, max 10 epochs, train seeds 42/43/44 per fold (15 trainings).
- Input 224 px (ConvNeXt-T native). This is the one difference from the EfficientNet members (300 px). It is architecture-native, not tuned.
- Score: mean logit over 3 seeds x 6 TTA views (same definition as EfficientNet).

Step 3, DINOv2-B frozen features + logistic regression:
- Features: timm `vit_base_patch14_dinov2` with the official `dinov2_vitb14_pretrain.pth`, pooled CLS token after the final norm
  (768-d), 224 px, ImageNet normalisation, no augmentation, extracted once for all 8512 pool images.
- Classifier per fold: standardise features on TRAIN-fold rows only, then LogisticRegression(C=1.0, class_weight balanced,
  max_iter 2000) fit on TRAIN-fold rows only. Score = decision function. Inner val and held-out are only scored, never fit.

Fusion for steps 2 and 3 (pre-declared): rank average with the EfficientNet ensemble, equal weights 0.5 / 0.5.
Each model's score is converted to a rank in [0, 1] against that model's own INNER-VAL score distribution (empirical CDF
of inner-val scores; the held-out score is mapped with the same ECDF). Fused score = mean of the two ranks.
Operating points for fused scores use the same inner-val rule (highest threshold with inner-val sensitivity >= tau).

Variants compared with the baseline (same folds, same rule): `fused_meta` (step 4), `rank_convnext` (step 2),
`rank_dino` (step 3). Each is a separate paired comparison against the baseline at tau = 0.80 and 0.85.
Multiplicity: 3 variants x 2 targets = 6 paired comparisons. No multiplicity correction is applied; any single passing
comparison is treated as exploratory and must be confirmed before it is reported as a finding.
The gain rule above applies unchanged to every comparison.

Post-hoc status: none of these choices were made after seeing catch-rate scores. The fusion weights, ECDF rank rule and
C=1 were fixed in this addendum.

### Catch-rate study RESULTS (protocol above; run Dec 8 2026, CV folds from PR #6; test split not used)

Source: `docs/catch_rate/results.json`, `fold{k}.json`, `fold{k}_scores.npz`. All steps ran under the rules committed before the run
(0149f47 and earlier). Nothing was changed after seeing scores. Pooled out-of-fold, 8512 images, paired lesion bootstrap B=2000.

Primary metric: pooled specificity at the same melanoma sensitivity (post-hoc reference definition). Baseline re-scored with the
logit-mean ensemble used in this study (0.872 / 0.817); the earlier 0.868 / 0.812 used a probability mean. Gain needs diff >= +0.01 AND CI lower bound > 0.

| variant | tau | baseline spec | new spec | paired diff (95% CI) | per-fold diff mean (sd) | gain? |
|---|---|---|---|---|---|---|
| + patient metadata | 0.80 | 0.872 | 0.870 | -0.001 (-0.008, +0.011) | -0.002 (0.007) | no |
| + patient metadata | 0.85 | 0.817 | 0.817 | +0.001 (-0.014, +0.014) | +0.004 (0.005) | no |
| + ConvNeXt-T (rank fusion) | 0.80 | 0.872 | 0.877 | +0.005 (-0.008, +0.022) | +0.009 (0.020) | no |
| + ConvNeXt-T (rank fusion) | 0.85 | 0.817 | 0.836 | +0.019 (-0.003, +0.041) | +0.023 (0.027) | no (CI includes 0) |
| + DINOv2-B features (rank fusion) | 0.80 | 0.872 | 0.824 | -0.048 (-0.075, -0.025) | -0.045 (0.043) | no, worse |
| + DINOv2-B features (rank fusion) | 0.85 | 0.817 | 0.776 | -0.041 (-0.077, -0.008) | -0.042 (0.044) | no, worse |

Held-out AUC per fold, baseline -> ConvNeXt fusion: 0.917->0.923, 0.938->0.944, 0.910->0.918, 0.918->0.927, 0.907->0.915 (higher in all 5 folds, +0.006 to +0.009).

Operating points with the threshold chosen on INNER validation (mean over 5 folds, applied once to held-out):

| model | target | held-out sens | held-out spec | held-out acc |
|---|---|---|---|---|
| baseline | 0.70 | 0.732 | 0.905 | 0.886 |
| baseline | 0.80 | 0.831 | 0.840 | 0.839 |
| baseline | 0.85 | 0.865 | 0.797 | 0.805 |
| + ConvNeXt-T | 0.80 | 0.847 | 0.835 | 0.837 |
| + ConvNeXt-T | 0.85 | 0.899 | 0.780 | 0.793 |
| + metadata | 0.80 | 0.830 | 0.840 | 0.839 |
| + metadata | 0.85 | 0.867 | 0.801 | 0.808 |
| + DINOv2-B | 0.80 | 0.793 | 0.823 | 0.819 |
| + DINOv2-B | 0.85 | 0.862 | 0.764 | 0.775 |

Calibration (baseline, held-out, mean of folds): temperature scaling (T about 1.45-1.60) moved Brier 0.0807 -> 0.0785 and ECE
0.072 -> 0.084 (worse). It changes no ranking or operating point, as declared.

Conclusions:
1. By the pre-declared rule no variant is a detectable gain. Metadata adds nothing. DINOv2-B frozen features plus logistic regression
   are worse than the fine-tuned CNN and drag the fusion down (null/negative, kept here as a failure).
2. ConvNeXt-T fusion is the only suggestive result: AUC up in every fold and +0.019 specificity at 0.85, but the CI includes 0
   and it is one of 6 uncorrected comparisons, so it is exploratory and needs confirmation before it is claimed.
3. Inner-validation thresholds do deliver the requested catch rate: aiming for 0.80 gives 0.831 caught at specificity 0.840 and
   accuracy 0.839 (baseline). The cost is false alarms, as in the post-hoc frontier. ConvNeXt fusion overshoots (0.847 / 0.899) with slightly lower specificity,
   so its operating-point numbers are not a like-for-like gain.
4. Trade-off: Youden's J (sens + spec - 1) from the pooled frontier is about 0.646 at 0.75, 0.668 at 0.80, 0.663 at 0.85, 0.640 at 0.90.
   There is no single golden ratio; the optimum is flat between 0.80 and 0.85. Extra melanomas caught cost about 4 false alarms per
   melanoma up to 0.80 and about 10 beyond it (per 1000 images, post-hoc).
Run notes: the launcher (`checkpoints/catch_rate/run_all.cmd`, not in git) ran unattended Dec 8 18:37-21:56 ET and finished all
steps; the Claude app closed meanwhile without affecting it. No failures or reruns.

## Confirmation study: ConvNeXt-T rank fusion on new folds (branch feat/confirmation, off master incl. PR #7)

Why: PR #7 reported rank_convnext (EfficientNet-B3 + ConvNeXt-T rank average) as an exploratory fusion on the
PR #6 folds (fold seed 42). That variant was chosen after the catch-rate scores were seen, so this study re-tests
ONE comparison on new folds.

What is the same: the pool (grouped_tvt train + val, 8512 images, original test lesions excluded), the split
seed of the pool (42), the training data protocol, the seeds (42, 43, 44 per fold), the TTA6 ensemble score, the
rank fusion rule (equal weights, ranks against the inner-val ECDF) and the report code (`scripts/catch_rate.py` helpers).
IMPORTANT: the pool images are the same as in PR #6 and PR #7. This is NOT independent data. It tests the
fold-to-fold stability of the comparison, not generalisation to new patients.

What is new: outer and inner fold seed = 7 (`scripts/cv_runner.py make_folds(fold_seed=7, out_dir=docs/confirm)`).
Outputs: `docs/confirm/` and `checkpoints/confirm/`. The PR #6 outputs in `docs/cv/` and `docs/catch_rate/` are not overwritten.

Arms (fixed before any training):
- baseline: EfficientNet-B3 300 px, weighted CE, Adam 1e-4, bs16, base aug, patience 3, max 10 epochs, seeds 42/43/44 per fold (15 trainings).
- ConvNeXt-T 224 px (torchvision IMAGENET1K_V1, cached weights), same loss, optimiser, aug, bs16, patience 3, max 10 epochs, seeds 42/43/44 per fold (15 trainings).
- Scores: TTA6 ensemble mean logits (3 seeds x 6 views) for each arm, per fold.
- rank_convnext = equal-weight rank average of the baseline and ConvNeXt scores, ranks against each arm's own inner-val distribution.

PRIMARY comparison (the only confirmatory test): rank_convnext minus baseline, pooled out-of-fold specificity at melanoma sensitivity 0.85.
Metric definition: as in PR #7, the threshold for each pooled score is the highest threshold reaching sensitivity 0.85 on the pooled
held-out scores (the threshold uses held-out labels; this is a discrimination measure, not an operating-point claim).
Paired lesion bootstrap, B = 2000, seed 42, each arm's threshold recomputed inside each resample.

DECISION RULE (fixed before any training): the primary comparison is CONFIRMED only if BOTH:
(a) paired point estimate >= +0.01 specificity, and (b) paired 95% CI lower bound > 0.
Otherwise the result is NOT CONFIRMED. A CI that includes zero or a point estimate below +0.01 counts as no confirmed gain.

Reported but not confirmatory (no other comparisons are run):
- Secondary: the same paired comparison at sensitivity 0.80 (reported, not used for the decision).
- Per-fold specificity for baseline and rank_convnext at both targets (mean and sd over the 5 folds, per-fold differences).
- ConvNeXt-T alone: pooled specificity at 0.80 and 0.85 and AUC (descriptive only, no paired test).
- AUC for baseline, ConvNeXt alone and rank_convnext.
- Inner-val operating points (held-out achieved sensitivity, specificity, accuracy) for the three arms at 0.80 and 0.85.

Multiplicity: one confirmatory test. Secondary and descriptive numbers are not used for any decision.
Post-hoc status: none of these choices were made after seeing confirmation-fold scores.

Resumability and execution: `checkpoints/confirm/run_all.cmd` runs make, train eff, infer eff, train cnx, infer cnx, fit, report.
Every stage skips finished outputs. Each training waits for a free GPU before it starts, runs with num_workers=0, and writes
`done.json` on success. No downloads: the ConvNeXt weights are the cached convnext_tiny-983f1562.pth. No weights or data in git.

### Confirmation study RESULT: NOT CONFIRMED (new fold seed 7; run Dec 9-10 2026)

Source: `docs/confirm/results.json`, `fold{k}.json`, `fold{k}_scores.npz`. Rule fixed in advance (above) and unchanged: confirmed only if the paired
specificity gain at 85% caught is >= +0.01 AND the 95% lesion-bootstrap CI lower bound > 0. Same 8512 images as PR #6 and #7, so this is a re-test on a
different fold split, not independent data. 30 trainings (15 per arm), all rc 0.

| comparison (rank fusion minus baseline) | baseline spec | fused spec | paired diff (95% CI) | verdict |
|---|---|---|---|---|
| 85% caught (PRIMARY) | 0.812 | 0.830 | +0.019 (-0.007, +0.035) | NOT confirmed (CI includes 0) |
| 80% caught (secondary) | 0.861 | 0.873 | +0.012 (-0.005, +0.027) | secondary, not a confirmation |

Pooled AUC: baseline 0.919, ConvNeXt-T alone 0.906, fused 0.925.

Per fold (AUC base / fused / ConvNeXt alone; specificity at 80% and 85% caught, base / fused / alone):

| fold | AUC | spec@0.80 | spec@0.85 |
|---|---|---|---|
| 0 | 0.932 / 0.937 / 0.922 | 0.897 / 0.890 / 0.857 | 0.861 / 0.857 / 0.826 |
| 1 | 0.923 / 0.931 / 0.920 | 0.866 / 0.905 / 0.867 | 0.827 / 0.833 / 0.815 |
| 2 | 0.909 / 0.914 / 0.903 | 0.845 / 0.844 / 0.815 | 0.810 / 0.804 / 0.758 |
| 3 | 0.926 / 0.922 / 0.899 | 0.887 / 0.882 / 0.807 | 0.827 / 0.822 / 0.720 |
| 4 | 0.917 / 0.924 / 0.914 | 0.833 / 0.859 / 0.831 | 0.792 / 0.826 / 0.806 |
| mean | 0.921 / 0.925 / 0.912 | 0.866 / 0.876 / 0.835 | 0.823 / 0.828 / 0.785 |

Fused beats baseline in AUC in 4 of 5 folds, but in specificity in only 2 of 5 folds at both targets. Per-fold mean specificity gain at 85%: +0.005 (sd 0.017).
Inner-validation thresholds at the 0.85 target (mean held-out): baseline sens 0.824 / spec 0.840 / acc 0.838; fused sens 0.815 / spec 0.849 / acc 0.845.

Reading: the pooled point estimate (+0.019 at 85%) repeats the earlier one (+0.019), but the interval again includes 0, and the per-fold picture is mixed.
ConvNeXt-T fusion gives at most a small, unproven improvement. It is not adopted as a finding. A real test needs new melanoma images (for example the ISIC archive).

Run notes: all 30 trainings finished by 01:35 ET Dec 10. The ConvNeXt-T scoring step then deadlocked: `confirm.py infer` waited for a "free" GPU while its own
process held GPU memory (plus desktop apps). It was stopped, the wait was removed from the inference loop (scheduling only; commit on this branch), and the launcher
was rerun; finished work was skipped. No change to protocol, folds, recipes or decision rule.

## External validation on ISIC Archive images (branch feat/external-validation; protocol committed BEFORE any download or external score)

Purpose: a held-out estimate on images from outside HAM10000, plus calibration and subgroup reporting. Research/education only.

**Frozen model (nothing is retrained or re-tuned).** The deployment candidate is the one frozen in the "Frozen final candidate" section above and
`docs/runs/final_effb3_300_ens3_tta6.json`: EfficientNet-B3, 300 px, members `checkpoints/exp_l4_b3_300_wce_s42`, `_s43`, `_s44`
(`resnet18_best.pth`, a legacy filename), TTA6 views, ensemble = mean of softmax(melanoma) over 3 members x 6 views.
Threshold = **0.5040419101715088**, taken from that JSON (highest HAM-val threshold with val melanoma sensitivity >= 0.70). It is not changed after any
external score. Note: `Inference.py` / the README app still describe the older ResNet-18 report tool; this study scores the frozen B3 ensemble only.

**External set.** Source: ISIC Archive public API v2 (https://api.isic-archive.com, no account, no token), collection 70 "Challenge 2020: Training"
(33,126 images, 584 melanoma at time of writing; patient_id and lesion_id are in the metadata). If the sampled set is short of the cap after dedupe,
no other collection is added silently: any extension is declared in this file first.
- Label (explicit diagnoses only): melanoma = `diagnosis_3` starts with "Melanoma". Non-melanoma = `diagnosis_1` is "Benign", or `diagnosis_1` is "Malignant" with a non-melanoma `diagnosis_3`.
  Anything else (Indeterminate, missing diagnosis) is dropped, not guessed. Task = melanoma vs all other, as in HAM training.
- Cap about 6000 images: ALL available melanomas, the rest benign/other sampled uniformly at random without replacement with `numpy.random.default_rng(20261211)`;
  the sampling seed and the per-stratum sampling fractions (needed for prevalence reweighting) are recorded in `docs/external/manifest_summary.json`.
  Sampling is done on the pre-dedupe candidate list, so dedupe removals are logged and not back-filled.
- Download: <= 4 concurrent connections, a pause between API pages, retry with backoff. Files go to `C:/Users/Admin/Projects/_data/isic_external` (outside git).
  Download is resumable (existing, size-checked files are skipped).

**De-duplication against HAM10000 (all 10,015 images, train/val/test alike).** An external image is EXCLUDED if any of these holds, and each removal count is logged:
1. its `isic_id` is a member of ISIC collection 212 (HAM10000) (the same image under the same ID), or its SHA-256 of file bytes matches a HAM file, or its SHA-256 of decoded RGB pixels matches;
2. its 64-bit perceptual hash (pHash: 32x32 gray, DCT, top-left 8x8, median bit) is within Hamming distance <= 6 of any HAM image's pHash (near-duplicate).
   The distance threshold is declared here and not tuned; counts at distance <= 10 are reported for transparency only.
Duplicates inside the external set are kept but share a patient_id, which is the bootstrap cluster. HAM images are hashed from the local `_data/ham10000` copies.

**Metrics (external, and HAM reference).** Sensitivity, specificity, AUC and accuracy at the frozen threshold, with 95% percentile bootstrap CIs (B=2000, seed 42),
resampling PATIENTS (external, `patient_id`) or LESIONS (HAM, `lesion_id`) with replacement. AUC and sensitivity/specificity do not depend on class prevalence;
accuracy and PPV do, and the external set is enriched for melanoma by design, so PPV/NPV are reported only after reweighting by the benign sampling fraction (natural ISIC 2020 prevalence) and accuracy is flagged as prevalence-dependent.
No threshold tuning, model selection or re-calibration on external data. A second, clearly labelled informational row reports sensitivity/specificity at the threshold
that would give the HAM-val sensitivity on external: NOT a result, shown only to size the shift.
HAM references: the HAM test split (1503 images) scored with the same frozen ensemble (its 4th look at the test set, so optimistic-leaning) and, where available, the
lesion-joined cross-validation out-of-fold probabilities of `docs/cv` (a different 5-fold model set, so a secondary reference only).

**Calibration.** Reliability curve (10 equal-width bins on the ensemble probability, bins with n < 10 flagged) and ECE (same bins), Brier score, on HAM test and external.
The models were trained with a weighted sampler and class-weighted CE, so probabilities are not expected to be calibrated to natural prevalence; this is reported, not fixed.

**Subgroups** (HAM test, HAM OOF and external; bootstrap CI where n >= 30 melanomas, otherwise "n too small"): age band (<40, 40-59, >=60, unknown), sex (female, male, unknown),
anatomical site collapsed to head/neck, trunk, upper limb, lower limb, acral/genital/other, unknown. Reported at the same frozen threshold. Subgroups are descriptive; no multiplicity correction and no model changes follow from them.

**Outputs.** `scripts/external_validate.py` (resumable: manifest, download, hash, score each skip finished work; tests use synthetic data only), results in `docs/external/`
(aggregate JSON/markdown, per-image probabilities with isic_id only, no images). No training. Not pushed to master, no PR.

**Bias disclosure.** ISIC 2020 draws partly on the same centres as HAM10000 (Vienna, Queensland), so exact/near duplicates are expected and are removed, but
same-centre/same-device similarity can remain; the external set is therefore "external" in images, not fully in site/device. Test-set reuse of the HAM test numbers is noted above.
Labels in ISIC 2020 melanoma are histopathology-confirmed where flagged; benign labels are partly clinical consensus.

### External validation RESULT (feat/external-validation; frozen model and threshold 0.5040, no re-tuning)
Source: `docs/external/results.json` / `results.md` / `reliability.png`; pipeline `scripts/external_validate.py`; logs `docs/external/{manifest_summary,dedupe_log}.json`.
Data: ISIC 2020 training collection (33,126 candidates, 3 unlabelled dropped), all 584 melanomas + 5,416 sampled others (seed 20261211, fraction 0.166). 6,000 images downloaded, 0 failures.
De-duplication vs all HAM10000 images: 0 ID matches, 0 exact-hash matches, 497 removed by pHash distance <= 6 (472 non-melanoma, 25 melanoma) -> **5,503 images (559 melanoma, 1,650 patients) = primary set**.
Deviation note (post-hoc, not pre-declared): a spot check of 60 of the 497 pHash removals found none that was a pixel-level copy (best correlation with the HAM candidate median 0.82, none > 0.95), so most are false positives of a coarse hash on dermoscopy images (2,216 images lie within 10 bits). The pre-declared rule stays the primary result (conservative); a second row scores all 6,000 sampled images (exact-dedupe-only).

| set | n (mel) | sensitivity | specificity | AUC | accuracy* | ECE |
|---|---|---|---|---|---|---|
| **external, primary** (patient bootstrap) | 5503 (559) | **0.106 (0.081-0.133)** | 0.989 (0.986-0.992) | **0.716 (0.688-0.743)** | 0.899 | 0.067 |
| external, all 6000 sampled (post-hoc) | 6000 (584) | 0.104 (0.081-0.131) | 0.990 | 0.711 (0.685-0.737) | 0.904 | 0.064 |
| HAM test, same frozen model (4th look, optimistic) | 1503 (168) | 0.708 (0.609-0.796) | 0.933 | 0.926 (0.901-0.948) | 0.908 | 0.060 |
| HAM out-of-fold (docs/cv models, secondary) | 8512 (945) | 0.695 (0.657-0.731) | 0.920 | 0.916 | 0.895 | 0.071 |

*accuracy depends on prevalence (external set is melanoma-enriched by design). HAM test row reproduces the earlier test result exactly (0.708 / 0.926), which checks the scoring pipeline.
Reading: **the model does not transfer to this external set at the frozen threshold.** Ranking drops from AUC 0.93 to 0.72 and sensitivity from ~0.71 to ~0.11; the frozen operating point is far too conservative on these images (a threshold of 0.007 would be needed for sensitivity 0.70, at specificity 0.60; informational only, not adopted). PPV at natural ISIC 2020 prevalence (1.8%) is 0.148 (0.107-0.202).
Calibration: probabilities on external are not reliable (reliability curve flat above 0.4; the lowest bin, p<0.1, holds 4,969 images with 7.4% melanoma against mean p 0.012). Subgroups (age, sex, site, `results.md`): sensitivity is low in every external subgroup (0.02-0.14); AUC 0.67-0.74. HAM subgroup spread is larger, e.g. HAM sensitivity <40 y 0.32 (n mel 19, too small for a CI) and lower limb 0.55. Descriptive only.
Interpretation limits: ISIC 2020 images differ in source, device, resolution and labelling from HAM10000, and its melanoma labels include hard cases; this study cannot separate domain shift from label differences. No model change was made in response.
