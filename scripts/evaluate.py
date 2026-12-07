"""Evaluate one checkpoint on the lesion-grouped val and test splits (grouped_tvt).

Threshold: chosen on VAL only. It is the highest probability threshold whose val melanoma
sensitivity is >= --sens-target (default 0.65), i.e. the most specific operating point that
still meets the sensitivity target on val. It is then applied unchanged to test.
Test is evaluated only with --test, and only once per output file: an existing test
section is never overwritten.

Metrics are image-level. 95% CIs use a bootstrap over LESIONS (resample lesion_id with
replacement, keep all images of each sampled lesion), B resamples, fixed seed.

Usage:
    python scripts/evaluate.py --img-dir <HAM10000 root> --csv <metadata csv> \
        --ckpt checkpoints/exp_<name>/resnet18_best.pth --out docs/runs/<name>.json [--test]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import Training_Model as TM  # noqa: E402


def valid_rows(df_full, img_dir):
    """Same valid-row ordering as Training_Model.main(): missing or corrupt images are dropped."""
    rows, paths = [], []
    for _, row in df_full.iterrows():
        p = TM.find_image(img_dir, row.image_id)
        if p is None:
            continue
        try:
            with Image.open(p) as im:
                im.verify()
            rows.append(row)
            paths.append(p)
        except Exception:
            pass
    return pd.DataFrame(rows).reset_index(drop=True), paths


def load_tvt_split(img_dir, csv, seed=42):
    df_full = pd.read_csv(csv)
    df, paths = valid_rows(df_full, img_dir)
    tr, va, te = TM.make_split_tvt(df, seed=seed)
    return df, paths, {"train": tr, "val": va, "test": te}


def predict_probs(ckpt, df, paths, arch="resnet18", batch_size=32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TM.build_model(arch, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model = model.to(device).eval()
    loader = DataLoader(TM.SkinDataset(df, paths, TM.val_transforms),
                        batch_size=batch_size, shuffle=False, num_workers=0)
    probs = []
    with torch.no_grad():
        for imgs, _ in loader:
            out = model(imgs.to(device))
            probs.extend(torch.softmax(out, dim=1)[:, 1].cpu().numpy())
    return np.asarray(probs)


def threshold_for_sensitivity(y, p, target=0.65):
    """Highest threshold t (from the observed probabilities) with sensitivity >= target.

    Sensitivity is non-increasing in t, so the highest qualifying t gives the best
    specificity that still meets the target. Returns None if no threshold qualifies.
    Call with VAL labels/probs only.
    """
    y = np.asarray(y)
    p = np.asarray(p)
    pos = y == 1
    n_pos = pos.sum()
    if n_pos == 0:
        return None
    best = None
    for t in np.unique(p):
        sens = (p[pos] >= t).sum() / n_pos
        if sens >= target and (best is None or t > best):
            best = float(t)
    return best


def metrics(y, p, t):
    y = np.asarray(y)
    pred = (np.asarray(p) >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    return {
        "threshold": round(float(t), 6),
        "n": int(len(y)),
        "n_melanoma": int((y == 1).sum()),
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": (sens + spec) / 2 if not np.isnan(sens + spec) else float("nan"),
        "auc_roc": auc,
        "melanoma_sensitivity": sens,
        "melanoma_specificity": spec,
        "melanoma_precision_ppv": ppv,
        "non_melanoma_npv": npv,
        "confusion_matrix": {"rows_true_cols_pred": [[tn, fp], [fn, tp]],
                             "labels": ["non_melanoma", "melanoma"]},
    }


def bootstrap_ci(y, p, lesion, t, B=2000, seed=42):
    """Percentile 95% CI over lesion-level bootstrap resamples at a FIXED threshold t."""
    y = np.asarray(y)
    p = np.asarray(p)
    lesion = np.asarray(lesion)
    uniq, inv = np.unique(lesion, return_inverse=True)
    groups = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.RandomState(seed)
    keys = ["accuracy", "balanced_accuracy", "auc_roc", "melanoma_sensitivity", "melanoma_specificity"]
    draws = {k: [] for k in keys}
    for _ in range(B):
        pick = rng.randint(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        m = metrics(y[idx], p[idx], t)  # AUC is nan if the resample has one class
        for k in keys:
            if not np.isnan(m[k]):
                draws[k].append(m[k])
    out = {}
    for k in keys:
        arr = np.asarray(draws[k])
        out[k] = {"ci95": [round(float(np.percentile(arr, 2.5)), 4),
                           round(float(np.percentile(arr, 97.5)), 4)],
                  "n_valid_resamples": int(len(arr))}
    out["_B"] = B
    out["_resampling_unit"] = "lesion_id"
    return out


def split_arrays(df, idx):
    sub = df.iloc[idx]
    return (np.array([1 if d == "mel" else 0 for d in sub.dx]),
            sub.lesion_id.values, sub)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="JSON results file (created or updated)")
    ap.add_argument("--sens-target", type=float, default=0.65)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--arch", choices=TM.ARCHS, default="resnet18")
    ap.add_argument("--split-seed", type=int, default=42, help="Must match the training run split seed (default 42)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test", action="store_true",
                    help="Also evaluate TEST. Run once per final candidate; refused if already done.")
    args = ap.parse_args()

    result = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            result = json.load(f)
    if args.test and "test" in result:
        sys.exit(f"Refusing: {args.out} already has a test evaluation. Test is evaluated once.")

    df, paths, sp = load_tvt_split(args.img_dir, args.csv, seed=args.split_seed)
    y_val, les_val, val_df = split_arrays(df, sp["val"])
    val_paths = [paths[i] for i in sp["val"]]
    p_val = predict_probs(args.ckpt, val_df, val_paths, args.arch)

    t_val = threshold_for_sensitivity(y_val, p_val, args.sens_target)
    if t_val is None:
        t_val = 0.5
        t_note = f"no val threshold reaches sensitivity >= {args.sens_target}; fell back to 0.5"
    else:
        t_note = f"highest val threshold with val melanoma sensitivity >= {args.sens_target}"

    result.update({
        "checkpoint": os.path.relpath(args.ckpt, ROOT).replace("\\", "/"),
        "arch": args.arch,
        "split_seed": args.split_seed,
        "split": "grouped_tvt (make_split_tvt, seed %d, 20 StratifiedGroupKFold folds: "
                 "3 test, 3 val, 14 train)" % args.split_seed,
        "threshold_rule": t_note,
        "threshold_selected_on": "val",
        "val_threshold": t_val,
        "val_at_0.5": metrics(y_val, p_val, 0.5),
        "val_at_val_threshold": metrics(y_val, p_val, t_val),
        "val_n_lesions": int(len(np.unique(les_val))),
        "unit": "image-level metrics; CIs are lesion-level bootstrap",
    })
    result["val_at_val_threshold"]["bootstrap_ci95"] = bootstrap_ci(
        y_val, p_val, les_val, t_val, B=args.boot, seed=args.seed)
    # Val-only frontier for the plan (thresholds 0.05..0.95). Never computed on test.
    result["val_frontier"] = [
        {"t": round(t, 2), "sensitivity": metrics(y_val, p_val, t)["melanoma_sensitivity"],
         "specificity": metrics(y_val, p_val, t)["melanoma_specificity"],
         "accuracy": metrics(y_val, p_val, t)["accuracy"]}
        for t in np.round(np.arange(0.05, 0.96, 0.05), 2)]

    if args.test:
        y_te, les_te, te_df = split_arrays(df, sp["test"])
        te_paths = [paths[i] for i in sp["test"]]
        p_te = predict_probs(args.ckpt, te_df, te_paths, args.arch)
        result["test_n_lesions"] = int(len(np.unique(les_te)))
        result["test"] = {
            "at_0.5": metrics(y_te, p_te, 0.5),
            "at_val_threshold": metrics(y_te, p_te, t_val),
        }
        result["test"]["at_val_threshold"]["bootstrap_ci95"] = bootstrap_ci(
            y_te, p_te, les_te, t_val, B=args.boot, seed=args.seed)
        result["test"]["at_0.5"]["bootstrap_ci95"] = bootstrap_ci(
            y_te, p_te, les_te, 0.5, B=args.boot, seed=args.seed)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(json.dumps({k: result[k] for k in result if k in
                      ("val_threshold", "threshold_rule", "val_at_0.5", "val_at_val_threshold")},
                     indent=2, default=float))
    if args.test:
        print(json.dumps(result["test"], indent=2, default=float))


if __name__ == "__main__":
    main()
