"""Catch-rate study on the PR #6 CV folds. Protocol: docs/experiments.md ("Catch-rate study").

Stages (each resumable; finished outputs are skipped):
    infer : GPU. 3-seed EfficientNet-B3 300 px TTA6 ensemble logits on inner val and held-out, per fold.
            Writes checkpoints/catch_rate/fold{k}_logits.npz (not in git). Run only when the GPU is free.
    meta  : CPU. Metadata branch (age, sex, localization) logistic regression fit on train-fold rows only.
            Writes checkpoints/catch_rate/fold{k}_meta.npz.
    fit   : CPU. Temperature scaling (calibration only), inner-val operating points for tau in {0.70, 0.80, 0.85},
            fusion weight per fold on inner-val AUC. Writes docs/catch_rate/fold{k}.json.
    report: CPU. Pooled primary metric (specificity at tau), paired lesion bootstrap (B=2000, seed 42),
            per-fold mean/sd, inner-val operating points. Writes docs/catch_rate/results.json.

Usage:
    python scripts/catch_rate.py infer  --folds 0 1 2 3 4
    python scripts/catch_rate.py meta   --folds 0 1 2 3 4
    python scripts/catch_rate.py fit    --folds 0 1 2 3 4
    python scripts/catch_rate.py report
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

IMG = "C:/Users/Admin/Projects/_data/ham10000"
CSV = IMG + "/HAM10000_metadata.csv"
CV_DIR = os.path.join(ROOT, "docs", "cv")
OUT_DIR = os.path.join(ROOT, "docs", "catch_rate")
CK_DIR = os.path.join(ROOT, "checkpoints", "catch_rate")
CV_CK = os.path.join(ROOT, "checkpoints", "cv")
SEEDS = [42, 43, 44]
N_FOLDS = 5
TARGETS = [0.70, 0.80, 0.85]
W_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
B = 2000


# ── helpers (pure numpy, unit-tested) ─────────────────────────────────────────
def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def thr_for_sens(y, s, target):
    """Highest threshold t with melanoma sensitivity mean(s[y==1] >= t) >= target.
    Equals the k-th largest positive score, k = ceil(target * n_pos). None if impossible."""
    y = np.asarray(y)
    pos = np.sort(np.asarray(s)[y == 1])[::-1]
    k = int(np.ceil(target * len(pos) - 1e-12))
    if k < 1 or k > len(pos):
        return None
    return float(pos[k - 1])


def sens_spec_acc(y, s, t):
    y = np.asarray(y)
    s = np.asarray(s)
    pred = s >= t
    sens = float(pred[y == 1].mean())
    spec = float((~pred[y == 0]).mean())
    acc = float((pred == (y == 1)).mean())
    return sens, spec, acc


def fit_temperature(y, z):
    """Temperature T > 0 minimising NLL of sigmoid(z / T) on the given labels (calibration only)."""
    from scipy.optimize import minimize_scalar

    y = np.asarray(y, dtype=float)

    def nll(logT):
        q = np.clip(sigmoid(np.asarray(z) / np.exp(logT)), 1e-7, 1 - 1e-7)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

    r = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(r.x))


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(y, p, bins=10):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def pooled_spec_at_sens(y, s, target):
    """Primary discrimination metric: specificity at the highest pooled threshold reaching sensitivity target.
    Threshold uses the labels of the set it is computed on (post-hoc reference definition)."""
    t = thr_for_sens(y, s, target)
    if t is None:
        return np.nan
    return sens_spec_acc(y, s, t)[1]


def paired_bootstrap(y, les, s_new, s_base, target, B=B, seed=42):
    """Paired lesion bootstrap of (spec_new - spec_base) at a sensitivity target. Each model's threshold is
    recomputed inside each resample. Returns point estimate, 95% CI, and the draws."""
    y = np.asarray(y)
    uniq, inv = np.unique(np.asarray(les).astype(str), return_inverse=True)
    groups = [np.where(inv == j)[0] for j in range(len(uniq))]
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(B):
        ix = np.concatenate([groups[g] for g in rng.randint(0, len(groups), len(groups))])
        yy = y[ix]
        if yy.sum() == 0 or (yy == 0).sum() == 0:
            continue
        a = pooled_spec_at_sens(yy, s_new[ix], target)
        b = pooled_spec_at_sens(yy, s_base[ix], target)
        if not (np.isnan(a) or np.isnan(b)):
            diffs.append(a - b)
    diffs = np.asarray(diffs)
    point = pooled_spec_at_sens(y, s_new, target) - pooled_spec_at_sens(y, s_base, target)
    return {"point": float(point), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "n_resamples": int(len(diffs))}


# ── metadata branch ──────────────────────────────────────────────────────────
def meta_features(meta, ref):
    """Features from the metadata rows `meta`. `ref` supplies the train-set age median and mean/std,
    so the standardisation uses train rows only. Sex and localization use fixed category lists."""
    age = meta["age"].astype(float)
    med = ref["age"].astype(float).median()
    mu = ref["age"].astype(float).fillna(med).mean()
    sd = ref["age"].astype(float).fillna(med).std(ddof=0) or 1.0
    x_age = ((age.fillna(med) - mu) / sd).values[:, None]
    sex_cats = ["male", "female", "unknown"]
    sex = meta["sex"].fillna("unknown").where(meta["sex"].isin(sex_cats), "unknown")
    loc_cats = sorted(LOC_ALL)
    loc = meta["localization"].fillna("unknown").where(meta["localization"].isin(loc_cats), "unknown")
    X_sex = pd.get_dummies(pd.Categorical(sex, categories=sex_cats)).values.astype(float)
    X_loc = pd.get_dummies(pd.Categorical(loc, categories=loc_cats)).values.astype(float)
    return np.hstack([x_age, X_sex, X_loc])


LOC_ALL = set()


def load_meta():
    m = pd.read_csv(CSV)
    global LOC_ALL
    LOC_ALL = set(m["localization"].dropna().unique()) | {"unknown"}
    return m.set_index("image_id")


def run_meta(folds):
    os.makedirs(CK_DIR, exist_ok=True)
    meta_all = load_meta()
    for k in folds:
        out = os.path.join(CK_DIR, f"fold{k}_meta.npz")
        if os.path.exists(out):
            print(f"skip meta fold {k} (done)", flush=True)
            continue
        man = pd.read_csv(os.path.join(CV_DIR, f"fold{k}_manifest.csv"))
        m = meta_all.loc[man.image_id].reset_index()
        m["split"] = man.split.values
        m["dx"] = man.dx.values
        tr = m[m.split == "train"]
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
        clf.fit(meta_features(tr, tr), (tr.dx == "mel").astype(int))
        inner = m[m.split == "val"]
        ho = m[m.split == "heldout"]
        np.savez(out,
                 inner_m=clf.decision_function(meta_features(inner, tr)), inner_y=(inner.dx == "mel").astype(int).values,
                 inner_les=inner.lesion_id.values.astype(str),
                 ho_m=clf.decision_function(meta_features(ho, tr)), ho_y=(ho.dx == "mel").astype(int).values,
                 ho_les=ho.lesion_id.values.astype(str))
        print(f"meta fold {k}: train {len(tr)}, inner val {len(inner)}, held-out {len(ho)}", flush=True)


# ── GPU inference (not run until the owner frees the GPU) ─────────────────────
def run_infer(folds):
    import torch
    import eval_ensemble_tta as E
    import Training_Model as TM

    os.makedirs(CK_DIR, exist_ok=True)
    dev = torch.device("cuda")
    for k in folds:
        out = os.path.join(CK_DIR, f"fold{k}_logits.npz")
        if os.path.exists(out):
            print(f"skip infer fold {k} (done)", flush=True)
            continue
        man = pd.read_csv(os.path.join(CV_DIR, f"fold{k}_manifest.csv"))
        sets = {}
        for name, split in (("inner", "val"), ("ho", "heldout")):
            rows = man[man.split == split].reset_index(drop=True)
            paths = [TM.find_image(IMG, i) for i in rows.image_id]
            assert all(p is not None for p in paths), "missing image"
            X = E.cache_images(paths, 300)
            zs = []
            for s in SEEDS:
                ck = os.path.join(CV_CK, f"fold{k}_s{s}", "resnet18_best.pth")
                pr = E.member_probs(ck, "efficientnet_b3", X, E.VIEWS["tta6"], dev)  # [6, N]
                zs.append(logit(pr).mean(axis=0))
            sets[name] = (rows, np.mean(zs, axis=0))
        ri, zi = sets["inner"]
        rh, zh = sets["ho"]
        np.savez(out, inner_z=zi, inner_y=(ri.dx == "mel").astype(int).values,
                 inner_les=ri.lesion_id.values.astype(str), ho_z=zh,
                 ho_y=(rh.dx == "mel").astype(int).values, ho_les=rh.lesion_id.values.astype(str))
        print(f"infer fold {k}: inner {len(ri)}, held-out {len(rh)}", flush=True)


# ── CPU fit (temperature, thresholds, fusion) ────────────────────────────────
def run_fit(folds):
    os.makedirs(OUT_DIR, exist_ok=True)
    for k in folds:
        out = os.path.join(OUT_DIR, f"fold{k}.json")
        if os.path.exists(out):
            print(f"skip fit fold {k} (done)", flush=True)
            continue
        L = np.load(os.path.join(CK_DIR, f"fold{k}_logits.npz"), allow_pickle=True)
        M = np.load(os.path.join(CK_DIR, f"fold{k}_meta.npz"), allow_pickle=True)
        yi, zi, yh, zh = L["inner_y"], L["inner_z"], L["ho_y"], L["ho_z"]
        assert (yi == M["inner_y"]).all() and (yh == M["ho_y"]).all(), "row order mismatch"
        # step 4: fusion weight by inner-val AUC (pre-declared; ties -> w = 0)
        aucs = {w: roc_auc_score(yi, zi + w * M["inner_m"]) for w in W_GRID}
        w_best = max(W_GRID, key=lambda w: (round(aucs[w], 10), -w))
        scores = {"baseline": (zi, zh), "fused": (zi + w_best * M["inner_m"], zh + w_best * M["ho_m"])}
        T = fit_temperature(yi, zi)  # calibration only
        rec = {"fold": k, "fusion_w": w_best, "inner_auc_by_w": {str(w): float(a) for w, a in aucs.items()},
               "temperature_baseline": T, "operating_points": {}}
        for name, (si, sh) in scores.items():
            rec["operating_points"][name] = {}
            for tau in TARGETS:
                t = thr_for_sens(yi, si, tau)
                if t is None:
                    rec["operating_points"][name][str(tau)] = None
                    continue
                s_, sp_, a_ = sens_spec_acc(yh, sh, t)
                rec["operating_points"][name][str(tau)] = {
                    "threshold_score": t, "inner_sens": sens_spec_acc(yi, si, t)[0],
                    "heldout_sens": s_, "heldout_spec": sp_, "heldout_acc": a_}
        rec["heldout_auc"] = {n: float(roc_auc_score(yh, sh)) for n, (_, sh) in scores.items()}
        rec["heldout_per_fold_oracle_spec"] = {
            n: {str(tau): float(pooled_spec_at_sens(yh, sh, tau)) for tau in TARGETS} for n, (_, sh) in scores.items()}
        rec["calibration_heldout_baseline"] = {
            "brier_raw": brier(yh, sigmoid(zh)), "brier_temp": brier(yh, sigmoid(zh / T)),
            "ece_raw": ece(yh, sigmoid(zh)), "ece_temp": ece(yh, sigmoid(zh / T))}
        with open(out, "w") as f:
            json.dump(rec, f, indent=2)
        print(f"fit fold {k}: w={w_best} T={T:.3f}", flush=True)


# ── report (CPU) ─────────────────────────────────────────────────────────────
def run_report():
    Ys, Ls, Sb, Sn, Yi, Ii = [], [], [], [], [], []
    per_fold = []
    for k in range(N_FOLDS):
        L = np.load(os.path.join(CK_DIR, f"fold{k}_logits.npz"), allow_pickle=True)
        M = np.load(os.path.join(CK_DIR, f"fold{k}_meta.npz"), allow_pickle=True)
        rec = json.load(open(os.path.join(OUT_DIR, f"fold{k}.json")))
        w = rec["fusion_w"]
        yh = L["ho_y"]
        zb, zn = L["ho_z"], L["ho_z"] + w * M["ho_m"]
        Ys.append(yh); Ls.append(L["ho_les"]); Sb.append(zb); Sn.append(zn)
        per_fold.append({"fold": k, "w": w,
                         "spec_base": {str(t): float(pooled_spec_at_sens(yh, zb, t)) for t in (0.80, 0.85)},
                         "spec_new": {str(t): float(pooled_spec_at_sens(yh, zn, t)) for t in (0.80, 0.85)}})
    y = np.concatenate(Ys); les = np.concatenate(Ls); sb = np.concatenate(Sb); sn = np.concatenate(Sn)
    res = {"protocol": "docs/experiments.md Catch-rate study", "pooled_heldout_n": int(len(y)),
           "primary_metric": "pooled OOF specificity at sensitivity tau, threshold from pooled held-out (post-hoc definition)",
           "primary": {}, "per_fold": per_fold, "inner_val_operating_points": {}}
    for tau in (0.80, 0.85):
        sp_b = pooled_spec_at_sens(y, sb, tau); sp_n = pooled_spec_at_sens(y, sn, tau)
        pb = paired_bootstrap(y, les, sn, sb, tau)
        d = np.array([f["spec_new"][str(tau)] - f["spec_base"][str(tau)] for f in per_fold])
        gain = bool(pb["point"] >= 0.01 and pb["ci95"][0] > 0)
        res["primary"][str(tau)] = {
            "baseline_spec": float(sp_b), "new_spec": float(sp_n), "paired_diff": pb,
            "per_fold_diff_mean": float(d.mean()), "per_fold_diff_sd": float(d.std(ddof=1)),
            "per_fold_baseline_spec_mean": float(np.mean([f["spec_base"][str(tau)] for f in per_fold])),
            "per_fold_baseline_spec_sd": float(np.std([f["spec_base"][str(tau)] for f in per_fold], ddof=1)),
            "per_fold_new_spec_mean": float(np.mean([f["spec_new"][str(tau)] for f in per_fold])),
            "per_fold_new_spec_sd": float(np.std([f["spec_new"][str(tau)] for f in per_fold], ddof=1)),
            "declared_gain": gain}
    for name in ("baseline", "fused"):
        res["inner_val_operating_points"][name] = {}
        for tau in TARGETS:
            ops = [json.load(open(os.path.join(OUT_DIR, f"fold{k}.json")))["operating_points"][name][str(tau)]
                   for k in range(N_FOLDS)]
            ops = [o for o in ops if o is not None]
            res["inner_val_operating_points"][name][str(tau)] = {
                "heldout_sens_mean": float(np.mean([o["heldout_sens"] for o in ops])),
                "heldout_spec_mean": float(np.mean([o["heldout_spec"] for o in ops])),
                "heldout_acc_mean": float(np.mean([o["heldout_acc"] for o in ops])),
                "heldout_spec_sd": float(np.std([o["heldout_spec"] for o in ops], ddof=1)),
                "heldout_sens_sd": float(np.std([o["heldout_sens"] for o in ops], ddof=1))}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res["primary"], indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["infer", "meta", "fit", "report"])
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS)))
    args = ap.parse_args()
    if args.stage == "infer":
        run_infer(args.folds)
    elif args.stage == "meta":
        run_meta(args.folds)
    elif args.stage == "fit":
        run_fit(args.folds)
    else:
        run_report()


if __name__ == "__main__":
    main()
