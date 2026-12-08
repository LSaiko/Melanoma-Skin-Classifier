"""Catch-rate study on the PR #6 CV folds. Protocol: docs/experiments.md ("Catch-rate study" and addendum).

Stages (each resumable; finished outputs are skipped). GPU stages run only when the GPU is free.
    infer      : GPU. EfficientNet-B3 300 px 3-seed TTA6 ensemble logits (baseline), per fold.
                 -> checkpoints/catch_rate/fold{k}_logits.npz
    meta       : CPU. Metadata branch (age, sex, localization) logistic regression on train-fold rows.
                 -> checkpoints/catch_rate/fold{k}_meta.npz
    train_cnx  : GPU. ConvNeXt-T 224 px, 3 seeds per fold, same data protocol. -> checkpoints/catch_rate/cnx/fold{k}_s{s}
    infer_cnx  : GPU. ConvNeXt-T TTA6 ensemble logits. -> checkpoints/catch_rate/fold{k}_cnx_logits.npz
    dino_feats : GPU (CPU works, slow). DINOv2-B CLS features for all pool images, once.
                 -> checkpoints/catch_rate/dino_feats.npz
    dino       : CPU. Logistic regression on DINOv2 features, train-fold rows only. -> checkpoints/catch_rate/fold{k}_dino.npz
    fit        : CPU. Temperature (calibration only), inner-val operating points, fused variants. -> docs/catch_rate/fold{k}.json
                 and docs/catch_rate/fold{k}_scores.npz
    report     : CPU. Primary metric (specificity at tau), paired lesion bootstrap (B=2000, seed 42), per-fold mean/sd.
                 -> docs/catch_rate/results.json

Usage:
    python scripts/catch_rate.py meta
    python scripts/catch_rate.py infer --folds 0 1 2 3 4        (GPU)
    python scripts/catch_rate.py train_cnx --folds 0 1 2 3 4    (GPU)
    python scripts/catch_rate.py infer_cnx --folds 0 1 2 3 4    (GPU)
    python scripts/catch_rate.py dino_feats                     (GPU)
    python scripts/catch_rate.py dino                           (CPU)
    python scripts/catch_rate.py fit ; python scripts/catch_rate.py report
"""
import argparse
import json
import os
import subprocess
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
CNX_CK = os.path.join(CK_DIR, "cnx")
SEEDS = [42, 43, 44]
N_FOLDS = 5
TARGETS = [0.70, 0.80, 0.85]
REPORT_TARGETS = (0.80, 0.85)
W_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
B = 2000
DINO_CKPT = os.path.expanduser("~/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth")
CNX_CKPT = os.path.expanduser("~/.cache/torch/hub/checkpoints/convnext_tiny-983f1562.pth")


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
    return float(pred[y == 1].mean()), float((~pred[y == 0]).mean()), float((pred == (y == 1)).mean())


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


def ecdf_rank(ref, s):
    """Rank of scores s against the reference distribution ref (empirical CDF, in [0, 1])."""
    return np.searchsorted(np.sort(np.asarray(ref, dtype=float)), np.asarray(s, dtype=float), side="right") / len(ref)


def rank_fuse(zi_a, zh_a, zi_b, zh_b):
    """Equal-weight rank average of two score sets. Ranks use each model's INNER-VAL distribution.
    Returns (inner fused, held-out fused)."""
    inner = 0.5 * ecdf_rank(zi_a, zi_a) + 0.5 * ecdf_rank(zi_b, zi_b)
    held = 0.5 * ecdf_rank(zi_a, zh_a) + 0.5 * ecdf_rank(zi_b, zh_b)
    return inner, held


def pooled_spec_at_sens(y, s, target):
    """Primary discrimination metric: specificity at the highest pooled threshold reaching sensitivity target.
    Threshold uses the labels of the set it is computed on (post-hoc reference definition)."""
    t = thr_for_sens(y, s, target)
    if t is None:
        return np.nan
    return sens_spec_acc(y, s, t)[1]


def paired_bootstrap(y, les, s_new, s_base, target, B=B, seed=42):
    """Paired lesion bootstrap of (spec_new - spec_base) at a sensitivity target. Each model's threshold is
    recomputed inside each resample. Returns point estimate, 95% CI and the number of valid resamples."""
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


# ── metadata branch (step 4) ─────────────────────────────────────────────────
LOC_ALL = set()


def meta_features(meta, ref):
    """Features from metadata rows `meta`. Standardisation and age median come from `ref` (train rows only).
    Sex and localization use fixed category lists (no labels used)."""
    med = ref["age"].astype(float).median()
    filled = ref["age"].astype(float).fillna(med)
    mu, sd = filled.mean(), (filled.std(ddof=0) or 1.0)
    x_age = ((meta["age"].astype(float).fillna(med) - mu) / sd).values[:, None]
    sex_cats = ["male", "female", "unknown"]
    sex = meta["sex"].fillna("unknown").where(meta["sex"].isin(sex_cats), "unknown")
    loc_cats = sorted(LOC_ALL)
    loc = meta["localization"].fillna("unknown").where(meta["localization"].isin(loc_cats), "unknown")
    X_sex = pd.get_dummies(pd.Categorical(sex, categories=sex_cats)).values.astype(float)
    X_loc = pd.get_dummies(pd.Categorical(loc, categories=loc_cats)).values.astype(float)
    return np.hstack([x_age, X_sex, X_loc])


def load_meta():
    global LOC_ALL
    m = pd.read_csv(CSV)
    LOC_ALL = set(m["localization"].dropna().unique()) | {"unknown"}
    return m.set_index("image_id")


def manifest(k):
    return pd.read_csv(os.path.join(CV_DIR, f"fold{k}_manifest.csv"))


def run_meta(folds):
    os.makedirs(CK_DIR, exist_ok=True)
    meta_all = load_meta()
    for k in folds:
        out = os.path.join(CK_DIR, f"fold{k}_meta.npz")
        if os.path.exists(out):
            print(f"skip meta fold {k} (done)", flush=True)
            continue
        man = manifest(k)
        m = meta_all.loc[man.image_id].reset_index()
        m["split"], m["dx"] = man.split.values, man.dx.values
        tr = m[m.split == "train"]
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
        clf.fit(meta_features(tr, tr), (tr.dx == "mel").astype(int))
        inner, ho = m[m.split == "val"], m[m.split == "heldout"]
        np.savez(out, inner_m=clf.decision_function(meta_features(inner, tr)),
                 ho_m=clf.decision_function(meta_features(ho, tr)))
        print(f"meta fold {k}: train {len(tr)}, inner val {len(inner)}, held-out {len(ho)}", flush=True)


# ── GPU inference: ensembles (baseline EfficientNet and ConvNeXt) ─────────────
def run_ensemble_infer(folds, arch, size, member_path, out_name):
    import torch
    import eval_ensemble_tta as E
    import Training_Model as TM

    os.makedirs(CK_DIR, exist_ok=True)
    dev = torch.device("cuda")
    for k in folds:
        out = os.path.join(CK_DIR, f"fold{k}_{out_name}.npz")
        if os.path.exists(out):
            print(f"skip {out_name} fold {k} (done)", flush=True)
            continue
        man = manifest(k)
        sets = {}
        for name, split in (("inner", "val"), ("ho", "heldout")):
            rows = man[man.split == split].reset_index(drop=True)
            paths = [TM.find_image(IMG, i) for i in rows.image_id]
            assert all(p is not None for p in paths), "missing image"
            X = E.cache_images(paths, size)
            zs = [logit(E.member_probs(member_path(k, s), arch, X, E.VIEWS["tta6"], dev)).mean(axis=0) for s in SEEDS]
            sets[name] = (rows, np.mean(zs, axis=0))
        ri, zi = sets["inner"]
        rh, zh = sets["ho"]
        np.savez(out, inner_z=zi, inner_y=(ri.dx == "mel").astype(int).values,
                 inner_les=ri.lesion_id.values.astype(str), ho_z=zh,
                 ho_y=(rh.dx == "mel").astype(int).values, ho_les=rh.lesion_id.values.astype(str))
        print(f"{out_name} fold {k}: inner {len(ri)}, held-out {len(rh)}", flush=True)


def baseline_member(k, s):
    return os.path.join(CV_CK, f"fold{k}_s{s}", "resnet18_best.pth")


def cnx_member(k, s):
    return os.path.join(CNX_CK, f"fold{k}_s{s}", "resnet18_best.pth")


def run_infer(folds):
    run_ensemble_infer(folds, "efficientnet_b3", 300, baseline_member, "logits")


def run_infer_cnx(folds):
    run_ensemble_infer(folds, "convnext_tiny", 224, cnx_member, "cnx_logits")


def run_train_cnx(folds):
    import cv_runner as CVR

    for k in folds:
        for s in SEEDS:
            out = os.path.join(CNX_CK, f"fold{k}_s{s}")
            if os.path.exists(os.path.join(out, "done.json")):
                print(f"skip cnx fold {k} seed {s} (done)", flush=True)
                continue
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, "-X", "utf8", "-u", os.path.join(ROOT, "Training_Model.py"),
                   "--img-dir", IMG, "--csv", CSV, "--split-manifest", os.path.join(CV_DIR, f"fold{k}_manifest.csv"),
                   "--ckpt-dir", out, "--seed", str(s), "--split-seed", "42", "--arch", "convnext_tiny",
                   "--img-size", "224", "--batch-size", "16", "--loss", "weighted_ce", "--lr", "1e-4",
                   "--epochs", "10", "--patience", "3", "--aug", "base"]
            CVR.wait_gpu_free()
            with open(os.path.join(out, "train.log"), "w") as logf:
                rc = subprocess.call(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
            if rc != 0:
                sys.exit(f"convnext training failed: fold {k} seed {s} rc={rc}")
            with open(os.path.join(out, "done.json"), "w") as f:
                json.dump({"fold": k, "seed": s, "rc": rc}, f)
            print(f"done cnx fold {k} seed {s}", flush=True)


# ── DINOv2-B frozen features (step 3) ────────────────────────────────────────
def load_dinov2(device):
    import timm
    import torch

    m = timm.create_model("vit_base_patch14_dinov2", pretrained=False, num_classes=0, img_size=224)
    from timm.layers import resample_abs_pos_embed

    sd = torch.load(DINO_CKPT, map_location="cpu")
    sd = {k: v for k, v in sd.items() if k != "mask_token"}  # masked-pretraining token, unused for features
    # Checkpoint was pretrained at 518 px (37x37 patches); resample the position embedding to 224 px (16x16).
    sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], new_size=[16, 16], old_size=[37, 37], num_prefix_tokens=1)
    m.load_state_dict(sd, strict=True)  # any other mismatch raises
    return m.eval().to(device)


def run_dino_feats(device_name="cuda"):
    import torch
    import Training_Model as TM
    from PIL import Image
    from torchvision import transforms

    os.makedirs(CK_DIR, exist_ok=True)
    out = os.path.join(CK_DIR, "dino_feats.npz")
    if os.path.exists(out):
        print("skip dino_feats (done)", flush=True)
        return
    man = manifest(0)  # every fold manifest lists all pool images
    dev = torch.device(device_name)
    model = load_dinov2(dev)
    tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    feats = []
    with torch.no_grad():
        for i in range(0, len(man), 32):
            batch = [tfm(Image.open(TM.find_image(IMG, iid)).convert("RGB")) for iid in man.image_id.iloc[i:i + 32]]
            feats.append(model(torch.stack(batch).to(dev)).float().cpu().numpy())
    np.savez(out, image_id=man.image_id.values.astype(str), X=np.concatenate(feats))
    print(f"dino_feats: {len(man)} images", flush=True)


def run_dino(folds):
    feats = np.load(os.path.join(CK_DIR, "dino_feats.npz"), allow_pickle=True)
    idx_of = {iid: i for i, iid in enumerate(feats["image_id"])}
    X_all = feats["X"]
    for k in folds:
        out = os.path.join(CK_DIR, f"fold{k}_dino.npz")
        if os.path.exists(out):
            print(f"skip dino fold {k} (done)", flush=True)
            continue
        man = manifest(k)
        X = X_all[[idx_of[i] for i in man.image_id]]
        tr = (man.split == "train").values
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        Xs = (X - mu) / sd
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
        clf.fit(Xs[tr], (man.dx.values[tr] == "mel").astype(int))
        d = clf.decision_function(Xs)
        np.savez(out, inner_d=d[(man.split == "val").values], ho_d=d[(man.split == "heldout").values])
        print(f"dino fold {k}: fit on {tr.sum()} train rows", flush=True)


# ── fit (CPU): operating points and variants ─────────────────────────────────
def run_fit(folds):
    os.makedirs(OUT_DIR, exist_ok=True)
    for k in folds:
        L = np.load(os.path.join(CK_DIR, f"fold{k}_logits.npz"), allow_pickle=True)
        M = np.load(os.path.join(CK_DIR, f"fold{k}_meta.npz"), allow_pickle=True)
        yi, zi, yh, zh = L["inner_y"], L["inner_z"], L["ho_y"], L["ho_z"]
        assert len(M["inner_m"]) == len(zi) and len(M["ho_m"]) == len(zh), "row count mismatch"
        aucs = {w: roc_auc_score(yi, zi + w * M["inner_m"]) for w in W_GRID}
        w_best = max(W_GRID, key=lambda w: (round(aucs[w], 10), -w))
        variants = {"baseline": (zi, zh), "fused_meta": (zi + w_best * M["inner_m"], zh + w_best * M["ho_m"])}
        if os.path.exists(os.path.join(CK_DIR, f"fold{k}_cnx_logits.npz")):
            C_ = np.load(os.path.join(CK_DIR, f"fold{k}_cnx_logits.npz"), allow_pickle=True)
            variants["rank_convnext"] = rank_fuse(zi, zh, C_["inner_z"], C_["ho_z"])
        if os.path.exists(os.path.join(CK_DIR, f"fold{k}_dino.npz")):
            D = np.load(os.path.join(CK_DIR, f"fold{k}_dino.npz"), allow_pickle=True)
            di, dh = rank_fuse(zi, zh, D["inner_d"], D["ho_d"])
            variants["rank_dino"] = (di, dh)
        T = fit_temperature(yi, zi)  # calibration only
        rec = {"fold": k, "fusion_w": w_best, "inner_auc_by_w": {str(w): float(a) for w, a in aucs.items()},
               "temperature_baseline": T, "variants": list(variants), "operating_points": {}}
        scores_out = {"inner_y": yi, "ho_y": yh, "ho_les": L["ho_les"], "inner_les": L["inner_les"]}
        for name, (si, sh) in variants.items():
            scores_out[f"{name}_inner"], scores_out[f"{name}_ho"] = si, sh
            rec["operating_points"][name] = {}
            for tau in TARGETS:
                t = thr_for_sens(yi, si, tau)
                if t is None:
                    rec["operating_points"][name][str(tau)] = None
                    continue
                s_, sp_, a_ = sens_spec_acc(yh, sh, t)
                rec["operating_points"][name][str(tau)] = {
                    "inner_sens": sens_spec_acc(yi, si, t)[0], "heldout_sens": s_,
                    "heldout_spec": sp_, "heldout_acc": a_}
        rec["heldout_auc"] = {n: float(roc_auc_score(yh, sh)) for n, (_, sh) in variants.items()}
        rec["calibration_heldout_baseline"] = {"brier_raw": brier(yh, sigmoid(zh)), "brier_temp": brier(yh, sigmoid(zh / T)),
                                               "ece_raw": ece(yh, sigmoid(zh)), "ece_temp": ece(yh, sigmoid(zh / T))}
        np.savez(os.path.join(OUT_DIR, f"fold{k}_scores.npz"), **scores_out)
        with open(os.path.join(OUT_DIR, f"fold{k}.json"), "w") as f:
            json.dump(rec, f, indent=2)
        print(f"fit fold {k}: w={w_best} T={T:.3f} variants={list(variants)}", flush=True)


# ── report (CPU) ─────────────────────────────────────────────────────────────
def run_report():
    per = [np.load(os.path.join(OUT_DIR, f"fold{k}_scores.npz"), allow_pickle=True) for k in range(N_FOLDS)]
    variants = [v for v in ["fused_meta", "rank_convnext", "rank_dino"] if f"{v}_ho" in per[0].files]
    y = np.concatenate([p["ho_y"] for p in per]); les = np.concatenate([p["ho_les"] for p in per])
    sb = np.concatenate([p["baseline_ho"] for p in per])
    res = {"protocol": "docs/experiments.md Catch-rate study and addendum",
           "pooled_heldout_n": int(len(y)), "variants_compared": variants,
           "primary_metric": "pooled OOF specificity at sensitivity tau, threshold from pooled held-out (post-hoc definition)",
           "gain_rule": "point >= +0.01 AND paired 95% CI lower bound > 0", "primary": {}, "inner_val_operating_points": {}}
    for v in variants:
        sv = np.concatenate([p[f"{v}_ho"] for p in per])
        res["primary"][v] = {}
        for tau in REPORT_TARGETS:
            pb = paired_bootstrap(y, les, sv, sb, tau)
            fold_base = [pooled_spec_at_sens(p["ho_y"], p["baseline_ho"], tau) for p in per]
            fold_new = [pooled_spec_at_sens(p["ho_y"], p[f"{v}_ho"], tau) for p in per]
            d = np.asarray(fold_new) - np.asarray(fold_base)
            res["primary"][v][str(tau)] = {
                "baseline_spec": float(pooled_spec_at_sens(y, sb, tau)), "new_spec": float(pooled_spec_at_sens(y, sv, tau)),
                "paired_diff": pb,
                "per_fold_baseline_spec_mean": float(np.mean(fold_base)), "per_fold_baseline_spec_sd": float(np.std(fold_base, ddof=1)),
                "per_fold_new_spec_mean": float(np.mean(fold_new)), "per_fold_new_spec_sd": float(np.std(fold_new, ddof=1)),
                "per_fold_diff_mean": float(d.mean()), "per_fold_diff_sd": float(d.std(ddof=1)),
                "declared_gain": bool(pb["point"] >= 0.01 and pb["ci95"][0] > 0)}
    for name in ["baseline"] + variants:
        res["inner_val_operating_points"][name] = {}
        for tau in TARGETS:
            ops = [json.load(open(os.path.join(OUT_DIR, f"fold{k}.json")))["operating_points"].get(name, {}).get(str(tau))
                   for k in range(N_FOLDS)]
            ops = [o for o in ops if o is not None]
            if not ops:
                continue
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
    ap.add_argument("stage", choices=["meta", "infer", "train_cnx", "infer_cnx", "dino_feats", "dino", "fit", "report"])
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS)))
    args = ap.parse_args()
    {"meta": lambda: run_meta(args.folds), "infer": lambda: run_infer(args.folds),
     "train_cnx": lambda: run_train_cnx(args.folds), "infer_cnx": lambda: run_infer_cnx(args.folds),
     "dino_feats": run_dino_feats, "dino": lambda: run_dino(args.folds),
     "fit": lambda: run_fit(args.folds), "report": run_report}[args.stage]()


if __name__ == "__main__":
    main()
