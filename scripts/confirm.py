"""Confirmation study: ConvNeXt-T rank fusion vs EfficientNet-B3 baseline on NEW folds (fold seed 7).
Protocol: docs/experiments.md ("Confirmation study"). Pool and images are the same as PR #6 / PR #7 (grouped_tvt
train + val; original test lesions excluded). Only the outer and inner fold seed differ (7 instead of 42).

Stages (resumable; every stage skips finished outputs; GPU stages wait for a free GPU before each training):
    make   : lesion-grouped folds, seed 7 -> docs/confirm/fold{k}_manifest.csv (asserts zero lesion overlap)
    train  : EfficientNet-B3 300 px baseline (eff) and ConvNeXt-T 224 px (cnx), seeds 42/43/44 per fold (GPU)
    infer  : TTA6 ensemble logits per fold for eff or cnx (GPU) -> checkpoints/confirm/{tag}_fold{k}_logits.npz
    fit    : inner-val operating points for baseline, convnext (alone), rank_convnext (CPU) -> docs/confirm/fold{k}.json
    report : PRIMARY paired comparison rank_convnext vs baseline at sensitivity 0.85, plus 0.80 secondary (CPU)
             -> docs/confirm/results.json

Usage (launcher: checkpoints/confirm/run_all.cmd):
    python scripts/confirm.py make
    python scripts/confirm.py train --arch eff | cnx
    python scripts/confirm.py infer --arch eff | cnx
    python scripts/confirm.py fit ; python scripts/confirm.py report
"""
import argparse
import json
import os
import subprocess
import time
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import catch_rate as CR  # noqa: E402  (helpers: thr_for_sens, sens_spec_acc, rank_fuse, paired_bootstrap, ...)
import cv_runner as CVR  # noqa: E402  (make_folds with fold seed, wait_gpu_free)

IMG = "C:/Users/Admin/Projects/_data/ham10000"
CSV = IMG + "/HAM10000_metadata.csv"
FOLD_SEED = 7
N_FOLDS = 5
SEEDS = [42, 43, 44]
DIR = os.path.join(ROOT, "docs", "confirm")
CK = os.path.join(ROOT, "checkpoints", "confirm")
ARCH = {
    # tag: (arch, input size, Training_Model extra args)
    "eff": ("efficientnet_b3", 300),
    "cnx": ("convnext_tiny", 224),
}
TRAIN_COMMON = ["--loss", "weighted_ce", "--lr", "1e-4", "--epochs", "10", "--patience", "3", "--aug", "base",
                "--batch-size", "16", "--split-seed", "42"]
PRIMARY_TAU = 0.85
SECONDARY_TAU = 0.80
B = 2000


def member_ckpt(tag, k, s):
    return os.path.join(CK, tag, f"fold{k}_s{s}", "resnet18_best.pth")


def decide(point, ci_lo, min_gain=0.01):
    """Pre-declared confirmation rule: point >= +0.01 AND 95% CI lower bound > 0."""
    return bool(point >= min_gain and ci_lo > 0)


def run_make():
    CVR.make_folds(fold_seed=FOLD_SEED, out_dir=DIR)


def run_train(tag):
    arch, size = ARCH[tag]
    for k in range(N_FOLDS):
        for s in SEEDS:
            out = os.path.join(CK, tag, f"fold{k}_s{s}")
            if os.path.exists(os.path.join(out, "done.json")):
                print(f"skip train {tag} fold {k} seed {s} (done)", flush=True)
                continue
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, "-X", "utf8", "-u", os.path.join(ROOT, "Training_Model.py"),
                   "--img-dir", IMG, "--csv", CSV, "--split-manifest", os.path.join(DIR, f"fold{k}_manifest.csv"),
                   "--ckpt-dir", out, "--seed", str(s), "--arch", arch, "--img-size", str(size)] + TRAIN_COMMON
            CVR.wait_gpu_free()
            t0 = time.time()
            with open(os.path.join(out, "train.log"), "w") as logf:
                rc = subprocess.call(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
            if rc != 0:
                sys.exit(f"training failed: {tag} fold {k} seed {s} rc={rc}")
            with open(os.path.join(out, "done.json"), "w") as f:
                json.dump({"tag": tag, "fold": k, "seed": s, "rc": rc,
                           "seconds": round(time.time() - t0, 1)}, f, indent=2)
            print(f"done train {tag} fold {k} seed {s}", flush=True)


def run_infer(tag):
    import torch
    import eval_ensemble_tta as E
    import Training_Model as TM

    arch, size = ARCH[tag]
    dev = torch.device("cuda")
    for k in range(N_FOLDS):
        out = os.path.join(CK, f"{tag}_fold{k}_logits.npz")
        if os.path.exists(out):
            print(f"skip infer {tag} fold {k} (done)", flush=True)
            continue
        # no wait_gpu_free() here: this process holds GPU memory itself, so waiting for a 'free' GPU deadlocks
        man = pd.read_csv(os.path.join(DIR, f"fold{k}_manifest.csv"))
        sets = {}
        for name, split in (("inner", "val"), ("ho", "heldout")):
            rows = man[man.split == split].reset_index(drop=True)
            paths = [TM.find_image(IMG, i) for i in rows.image_id]
            assert all(p is not None for p in paths), "missing image"
            X = E.cache_images(paths, size)
            zs = [CR.logit(E.member_probs(member_ckpt(tag, k, s), arch, X, E.VIEWS["tta6"], dev)).mean(axis=0)
                  for s in SEEDS]
            sets[name] = (rows, np.mean(zs, axis=0))
        ri, zi = sets["inner"]
        rh, zh = sets["ho"]
        np.savez(out, inner_z=zi, inner_y=(ri.dx == "mel").astype(int).values,
                 inner_les=ri.lesion_id.values.astype(str), ho_z=zh,
                 ho_y=(rh.dx == "mel").astype(int).values, ho_les=rh.lesion_id.values.astype(str))
        print(f"infer {tag} fold {k}: inner {len(ri)}, held-out {len(rh)}", flush=True)


def run_fit():
    os.makedirs(DIR, exist_ok=True)
    for k in range(N_FOLDS):
        E_ = np.load(os.path.join(CK, f"eff_fold{k}_logits.npz"), allow_pickle=True)
        C_ = np.load(os.path.join(CK, f"cnx_fold{k}_logits.npz"), allow_pickle=True)
        assert (E_["inner_les"] == C_["inner_les"]).all() and (E_["ho_les"] == C_["ho_les"]).all(), "row order mismatch"
        yi, yh = E_["inner_y"], E_["ho_y"]
        ri, rh = CR.rank_fuse(E_["inner_z"], E_["ho_z"], C_["inner_z"], C_["ho_z"])
        variants = {"baseline": (E_["inner_z"], E_["ho_z"]),
                    "convnext": (C_["inner_z"], C_["ho_z"]),
                    "rank_convnext": (ri, rh)}
        rec = {"fold": k, "operating_points": {}, "heldout_auc": {}}
        scores = {"inner_y": yi, "ho_y": yh, "ho_les": E_["ho_les"]}
        for name, (si, sh) in variants.items():
            scores[f"{name}_ho"] = sh
            rec["heldout_auc"][name] = float(roc_auc_score(yh, sh))
            rec["operating_points"][name] = {}
            for tau in (SECONDARY_TAU, PRIMARY_TAU):
                t = CR.thr_for_sens(yi, si, tau)
                s_, sp_, a_ = CR.sens_spec_acc(yh, sh, t)
                rec["operating_points"][name][str(tau)] = {"inner_sens": CR.sens_spec_acc(yi, si, t)[0],
                                                          "heldout_sens": s_, "heldout_spec": sp_, "heldout_acc": a_}
        np.savez(os.path.join(DIR, f"fold{k}_scores.npz"), **scores)
        with open(os.path.join(DIR, f"fold{k}.json"), "w") as f:
            json.dump(rec, f, indent=2)
        print(f"fit fold {k}", flush=True)


def run_report():
    per = [np.load(os.path.join(DIR, f"fold{k}_scores.npz"), allow_pickle=True) for k in range(N_FOLDS)]
    y = np.concatenate([p["ho_y"] for p in per]); les = np.concatenate([p["ho_les"] for p in per])
    sb = np.concatenate([p["baseline_ho"] for p in per])
    sr = np.concatenate([p["rank_convnext_ho"] for p in per])
    sc = np.concatenate([p["convnext_ho"] for p in per])
    res = {"protocol": "docs/experiments.md Confirmation study", "fold_seed": FOLD_SEED,
           "pool_note": "same pool and images as PR #6 and PR #7 (not independent data)",
           "pooled_heldout_n": int(len(y)), "n_melanoma": int(y.sum()),
           "decision_rule": "confirmed iff paired point >= +0.01 AND paired 95% CI lower bound > 0 (sensitivity 0.85, primary)",
           "auc": {"baseline": float(roc_auc_score(y, sb)), "convnext_alone": float(roc_auc_score(y, sc)),
                   "rank_convnext": float(roc_auc_score(y, sr))},
           "comparisons": {}, "convnext_alone_descriptive": {}, "inner_val_operating_points": {}}
    for tau, role in ((PRIMARY_TAU, "primary"), (SECONDARY_TAU, "secondary")):
        pb = CR.paired_bootstrap(y, les, sr, sb, tau, B=B, seed=42)
        fold_base = [CR.pooled_spec_at_sens(p["ho_y"], p["baseline_ho"], tau) for p in per]
        fold_new = [CR.pooled_spec_at_sens(p["ho_y"], p["rank_convnext_ho"], tau) for p in per]
        fold_cnx = [CR.pooled_spec_at_sens(p["ho_y"], p["convnext_ho"], tau) for p in per]
        d = np.asarray(fold_new) - np.asarray(fold_base)
        res["comparisons"][str(tau)] = {
            "role": role, "comparison": "rank_convnext minus baseline",
            "baseline_spec": float(CR.pooled_spec_at_sens(y, sb, tau)),
            "rank_convnext_spec": float(CR.pooled_spec_at_sens(y, sr, tau)),
            "paired_diff": pb, "confirmed": decide(pb["point"], pb["ci95"][0]) if role == "primary" else None,
            "per_fold_baseline_spec_mean": float(np.mean(fold_base)), "per_fold_baseline_spec_sd": float(np.std(fold_base, ddof=1)),
            "per_fold_rank_spec_mean": float(np.mean(fold_new)), "per_fold_rank_spec_sd": float(np.std(fold_new, ddof=1)),
            "per_fold_diff_mean": float(d.mean()), "per_fold_diff_sd": float(d.std(ddof=1))}
        res["convnext_alone_descriptive"][str(tau)] = {
            "convnext_spec": float(CR.pooled_spec_at_sens(y, sc, tau)),
            "per_fold_convnext_spec_mean": float(np.mean(fold_cnx)), "per_fold_convnext_spec_sd": float(np.std(fold_cnx, ddof=1))}
    for name in ("baseline", "convnext", "rank_convnext"):
        res["inner_val_operating_points"][name] = {}
        for tau in (SECONDARY_TAU, PRIMARY_TAU):
            ops = [json.load(open(os.path.join(DIR, f"fold{k}.json")))["operating_points"][name][str(tau)]
                   for k in range(N_FOLDS)]
            res["inner_val_operating_points"][name][str(tau)] = {
                "heldout_sens_mean": float(np.mean([o["heldout_sens"] for o in ops])),
                "heldout_spec_mean": float(np.mean([o["heldout_spec"] for o in ops])),
                "heldout_acc_mean": float(np.mean([o["heldout_acc"] for o in ops])),
                "heldout_spec_sd": float(np.std([o["heldout_spec"] for o in ops], ddof=1))}
    with open(os.path.join(DIR, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res["comparisons"], indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["make", "train", "infer", "fit", "report"])
    ap.add_argument("--arch", choices=list(ARCH), default=None)
    args = ap.parse_args()
    if args.stage == "make":
        run_make()
    elif args.stage == "train":
        run_train(args.arch)
    elif args.stage == "infer":
        run_infer(args.arch)
    elif args.stage == "fit":
        run_fit()
    else:
        run_report()


if __name__ == "__main__":
    main()
