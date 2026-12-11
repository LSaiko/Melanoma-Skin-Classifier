"""Lesion-grouped 5-fold cross-validation of the frozen PR #5 recipe (EfficientNet-B3, 300 px, bs16,
weighted CE, Adam 1e-4, base aug, patience 3, 6-view TTA, threshold = highest inner-val t with
melanoma sensitivity >= 0.70).

Data for CV = grouped_tvt TRAIN + VAL lesions only. The original TEST lesions are excluded from all
CV folds (they stay reserved for the single PR #5 test look). Split seed 42 throughout.

Stages (resumable; finished work is skipped):
    make   : write docs/cv/fold{k}_manifest.csv (image_id,lesion_id,dx,split) + docs/cv/folds_summary.json,
             asserts zero lesion overlap between train, inner val and held-out, and zero overlap with test.
    train  : train each (fold, seed) with Training_Model.py --split-manifest; skip if done.json exists.
    eval   : per fold, TTA6 ensemble over the finished seeds. Threshold from inner val only; the held-out
             fold is scored once and written to docs/cv/fold{k}_eval.{json,npz}. Skips finished folds.
    report : pooled out-of-fold metrics with lesion-bootstrap 95% CIs (B=2000) and per-fold mean/sd.

Usage:
    python scripts/cv_runner.py make
    python scripts/cv_runner.py train --folds 0 1 2 3 4 --seeds 42 43 44
    python scripts/cv_runner.py eval  --folds 0 1 2 3 4 --seeds 42 43 44
    python scripts/cv_runner.py report --seeds 42 43 44
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import Training_Model as TM  # noqa: E402
import evaluate  # noqa: E402
import eval_ensemble_tta as E  # noqa: E402

IMG = "C:/Users/Admin/Projects/_data/ham10000"
CSV = IMG + "/HAM10000_metadata.csv"
CV_DIR = os.path.join(ROOT, "docs", "cv")
CK_DIR = os.path.join(ROOT, "checkpoints", "cv")
N_FOLDS = 5
SPLIT_SEED = 42
SENS_TARGET = 0.70


def cv_pool():
    """Return (dev_df, dev_paths, test_lesions). dev = grouped_tvt train + val (test excluded)."""
    df, paths = evaluate.valid_rows(pd.read_csv(CSV), IMG)
    tr, va, te = TM.make_split_tvt(df, seed=SPLIT_SEED)
    dev_idx = sorted(list(tr) + list(va))
    dev = df.iloc[dev_idx].reset_index(drop=True)
    dev_paths = [paths[i] for i in dev_idx]
    test_lesions = set(df.iloc[te].lesion_id)
    return dev, dev_paths, test_lesions


def make_folds(fold_seed=SPLIT_SEED, out_dir=None):
    """Write outer and inner lesion-grouped folds for the pool. fold_seed drives both splits (default 42 = PR #6 folds).
    out_dir defaults to docs/cv. The pool itself (grouped_tvt train+val, split seed 42) is unchanged."""
    out_dir = out_dir or CV_DIR
    dev, dev_paths, test_lesions = cv_pool()
    y = (dev.dx == "mel").astype(int).values
    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=fold_seed)
    fold_of = np.full(len(dev), -1)
    for k, (_, h) in enumerate(outer.split(np.zeros(len(dev)), dev.dx.values, groups=dev.lesion_id.values)):
        fold_of[h] = k
    assert (fold_of >= 0).all()
    assert not (set(dev.lesion_id) & test_lesions), "CV pool overlaps test lesions"

    os.makedirs(out_dir, exist_ok=True)
    summary = {"pool": "grouped_tvt train+val (test lesions excluded)", "pool_images": int(len(dev)),
               "pool_lesions": int(dev.lesion_id.nunique()), "split_seed": fold_seed,
               "inner_val_rule": f"first fold of StratifiedGroupKFold(5, seed {fold_seed}) over the 4 non-held-out folds",
               "folds": []}
    for k in range(N_FOLDS):
        held = fold_of == k
        rest_idx = np.where(~held)[0]
        inner = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=fold_seed)
        ri, vi = next(inner.split(np.zeros(len(rest_idx)), dev.dx.values[rest_idx],
                                  groups=dev.lesion_id.values[rest_idx]))
        inner_val = rest_idx[vi]
        train = rest_idx[ri]
        split = np.array(["heldout"] * len(dev), dtype=object)
        split[train] = "train"
        split[inner_val] = "val"
        split[held] = "heldout"

        L = {s: set(dev.lesion_id.values[split == s]) for s in ("train", "val", "heldout")}
        overlap = {"train_val": len(L["train"] & L["val"]), "train_heldout": len(L["train"] & L["heldout"]),
                   "val_heldout": len(L["val"] & L["heldout"])}
        assert all(v == 0 for v in overlap.values()), overlap
        assert not (L["train"] | L["val"] | L["heldout"]) & test_lesions
        man = dev[["image_id", "lesion_id", "dx"]].copy()
        man["split"] = split
        man.to_csv(os.path.join(out_dir, f"fold{k}_manifest.csv"), index=False)
        ho_mel = int((dev.dx.values[held] == "mel").sum())
        summary["folds"].append({
            "fold": k, "train_images": int((split == "train").sum()), "inner_val_images": int((split == "val").sum()),
            "heldout_images": int((split == "heldout").sum()), "heldout_melanoma": ho_mel,
            "train_lesions": len(L["train"]), "inner_val_lesions": len(L["val"]),
            "heldout_lesions": len(L["heldout"]), "lesion_overlap": overlap})
        print(f"fold {k}: train {int((split=='train').sum())} / inner val {int((split=='val').sum())} / "
              f"held-out {int((split=='heldout').sum())} images; overlap {overlap}", flush=True)
    with open(os.path.join(out_dir, "folds_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def gpu_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return int(out[0].strip()) if out else 0


def wait_gpu_free(threshold_mib=1000, poll_s=60):
    """Block until no other process holds the GPU (scheduling only; does not change the protocol)."""
    while gpu_used_mib() >= threshold_mib:
        print(f"GPU busy ({gpu_used_mib()} MiB); waiting", flush=True)
        time.sleep(poll_s)


def train_jobs(folds, seeds):
    for k in folds:
        for s in seeds:
            out = os.path.join(CK_DIR, f"fold{k}_s{s}")
            done = os.path.join(out, "done.json")
            if os.path.exists(done):
                print(f"skip fold {k} seed {s} (done)", flush=True)
                continue
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, "-X", "utf8", "-u", os.path.join(ROOT, "Training_Model.py"),
                   "--img-dir", IMG, "--csv", CSV,
                   "--split-manifest", os.path.join(CV_DIR, f"fold{k}_manifest.csv"),
                   "--ckpt-dir", out, "--seed", str(s), "--split-seed", str(SPLIT_SEED),
                   "--arch", "efficientnet_b3", "--img-size", "300", "--batch-size", "16",
                   "--loss", "weighted_ce", "--lr", "1e-4", "--epochs", "10", "--patience", "3", "--aug", "base"]
            wait_gpu_free()
            t0 = time.time()
            with open(os.path.join(out, "train.log"), "w") as logf:
                rc = subprocess.call(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
            secs = round(time.time() - t0, 1)
            if rc != 0:
                sys.exit(f"training failed: fold {k} seed {s} rc={rc}; see {out}/train.log")
            with open(done, "w") as f:
                json.dump({"fold": k, "seed": s, "rc": rc, "seconds": secs}, f, indent=2)
            print(f"done fold {k} seed {s} in {secs/60:.1f} min", flush=True)


def eval_folds(folds, seeds):
    dev, dev_paths, _ = cv_pool()
    for k in folds:
        out_json = os.path.join(CV_DIR, f"fold{k}_eval.json")
        if os.path.exists(out_json):
            print(f"skip eval fold {k} (done)", flush=True)
            continue
        man = pd.read_csv(os.path.join(CV_DIR, f"fold{k}_manifest.csv"))
        tag = dict(zip(man.image_id, man.split))
        ids = dev.image_id.values
        sp = np.array([tag[i] for i in ids])
        dev_path_by_id = dict(zip(ids, dev_paths))
        ck = [os.path.join(CK_DIR, f"fold{k}_s{s}", "resnet18_best.pth") for s in seeds]
        for c in ck:
            assert os.path.exists(c), f"missing checkpoint {c}"
        sets = {}
        for name in ("val", "heldout"):
            rows = np.where(sp == name)[0]
            ps = [dev_path_by_id[ids[r]] for r in rows]
            X = E.cache_images(ps, 300)
            pm = [E.member_probs(c, "efficientnet_b3", X, E.VIEWS["tta6"], torch.device("cuda"))
                  for c in ck]
            p = np.mean([m.mean(0) for m in pm], axis=0)
            y = (dev.dx.values[rows] == "mel").astype(int)
            sets[name] = (y, dev.lesion_id.values[rows], p)
        y_in, les_in, p_in = sets["val"]
        t = evaluate.threshold_for_sensitivity(y_in, p_in, SENS_TARGET)
        note = "highest inner-val t with sens >= 0.70"
        if t is None:
            t, note = 0.5, "no inner-val t reaches 0.70; fell back to 0.5"
        y_ho, les_ho, p_ho = sets["heldout"]
        m_ho = evaluate.metrics(y_ho, p_ho, t)
        m_ho["auc_roc"] = float(roc_auc_score(y_ho, p_ho))
        np.savez(os.path.join(CV_DIR, f"fold{k}_eval.npz"), y=y_ho, lesion=les_ho.astype(str), p=p_ho,
                 threshold=np.full(len(y_ho), t), fold=np.full(len(y_ho), k))
        rec = {"fold": k, "seeds": seeds, "views": "tta6", "threshold": t, "threshold_rule": note,
               "inner_val_at_threshold": evaluate.metrics(y_in, p_in, t),
               "heldout_at_threshold": m_ho}
        with open(out_json, "w") as f:
            json.dump(rec, f, indent=2, default=float)
        print(f"fold {k}: t={t:.4f} held-out acc={m_ho['accuracy']:.4f} sens={m_ho['melanoma_sensitivity']:.4f} "
              f"spec={m_ho['melanoma_specificity']:.4f} auc={m_ho['auc_roc']:.4f}", flush=True)


def report(seeds, B=2000):
    P = {"y": [], "lesion": [], "p": [], "t": [], "fold": []}
    per_fold = []
    for k in range(N_FOLDS):
        z = np.load(os.path.join(CV_DIR, f"fold{k}_eval.npz"), allow_pickle=True)
        for key, arr in (("y", z["y"]), ("lesion", z["lesion"]), ("p", z["p"]), ("t", z["threshold"]),
                         ("fold", z["fold"])):
            P[key].append(arr)
        rec = json.load(open(os.path.join(CV_DIR, f"fold{k}_eval.json")))
        per_fold.append(rec["heldout_at_threshold"] | {"fold": k, "threshold": rec["threshold"]})
    y = np.concatenate(P["y"]); les = np.concatenate(P["lesion"]); p = np.concatenate(P["p"])
    t = np.concatenate(P["t"])

    def pooled(yy, pp, tt):
        pred = (pp >= tt).astype(int)
        tp = ((pred == 1) & (yy == 1)).sum(); tn = ((pred == 0) & (yy == 0)).sum()
        fp = ((pred == 1) & (yy == 0)).sum(); fn = ((pred == 0) & (yy == 1)).sum()
        acc = (tp + tn) / len(yy)
        sens = tp / (tp + fn) if (tp + fn) else np.nan
        spec = tn / (tn + fp) if (tn + fp) else np.nan
        return acc, sens, spec

    acc, sens, spec = pooled(y, p, t)
    auc = float(roc_auc_score(y, p))
    uniq, inv = np.unique(les, return_inverse=True)
    groups = [np.where(inv == j)[0] for j in range(len(uniq))]
    rng = np.random.RandomState(42)
    draws = {"acc": [], "sens": [], "spec": [], "auc": []}
    for _ in range(B):
        ix = np.concatenate([groups[g] for g in rng.randint(0, len(groups), len(groups))])
        a, s_, sp_ = pooled(y[ix], p[ix], t[ix])
        draws["acc"].append(a); draws["sens"].append(s_); draws["spec"].append(sp_)
        if len(np.unique(y[ix])) == 2:
            draws["auc"].append(roc_auc_score(y[ix], p[ix]))
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in draws.items()}

    def stat(key):
        arr = np.array([f[key] for f in per_fold], dtype=float)
        return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)), "per_fold": arr.tolist()}

    res = {
        "recipe": "PR #5 frozen recipe, EfficientNet-B3 300px bs16 weighted CE, TTA6, seeds " + str(seeds),
        "pooled_out_of_fold": {"n_images": int(len(y)), "n_lesions": int(len(uniq)),
                               "n_melanoma": int(y.sum()), "accuracy": float(acc), "accuracy_ci95": ci["acc"],
                               "melanoma_sensitivity": float(sens), "sensitivity_ci95": ci["sens"],
                               "melanoma_specificity": float(spec), "specificity_ci95": ci["spec"],
                               "auc_roc": auc, "auc_ci95": ci["auc"], "bootstrap": f"lesion-level, B={B}, seed 42"},
        "per_fold": {"accuracy": stat("accuracy"), "sensitivity": stat("melanoma_sensitivity"),
                     "specificity": stat("melanoma_specificity"), "auc": stat("auc_roc"),
                     "threshold": stat("threshold")},
        "targets": {"accuracy_ge_0.90": bool(acc >= 0.90), "sensitivity_ge_0.65": bool(sens >= 0.65)},
    }
    with open(os.path.join(CV_DIR, "cv_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["make", "train", "eval", "report"])
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS)))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = ap.parse_args()
    if args.stage == "make":
        make_folds()
    elif args.stage == "train":
        train_jobs(args.folds, args.seeds)
    elif args.stage == "eval":
        eval_folds(args.folds, args.seeds)
    else:
        report(args.seeds)


if __name__ == "__main__":
    main()
