"""Evaluate an ensemble of checkpoints with optional test-time augmentation (grouped_tvt split).

Views: "orig" = identity only; "tta6" = identity, hflip, vflip, rot90, rot180, rot270.
Ensemble = mean of softmax(melanoma) over all members and all views.
Threshold: highest probability threshold with VAL melanoma sensitivity >= --sens-target
(same rule as scripts/evaluate.py). Chosen on VAL only, then applied unchanged to TEST.
TEST is evaluated only with --test, and refused if the output JSON already has a test section.

Usage:
    python scripts/eval_ensemble_tta.py --img-dir <root> --csv <csv> --tta tta6 \
        --members checkpoints/exp_x/resnet18_best.pth:224 checkpoints/exp_y/resnet18_best.pth:224 \
        --out docs/runs/<name>.json [--sens-target 0.65] [--test]
Member format: <ckpt>[:<input size>], default size 224. Arch is efficientnet_b3 unless --arch is given.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import Training_Model as TM  # noqa: E402
import evaluate  # noqa: E402
import pandas as pd  # noqa: E402

VIEWS = {
    "orig": [lambda x: x],
    "tta6": [lambda x: x,
             lambda x: torch.flip(x, [3]),
             lambda x: torch.flip(x, [2]),
             lambda x: torch.rot90(x, 1, [2, 3]),
             lambda x: torch.rot90(x, 2, [2, 3]),
             lambda x: torch.rot90(x, 3, [2, 3])],
}


def cache_images(paths, size):
    arr = np.stack([np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR))
                    for p in paths])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()  # uint8 N,3,H,W


def member_probs(ckpt, arch, X, views, dev):
    """Return array [n_views, N] of melanoma probabilities for one checkpoint."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    m = TM.build_model(arch, pretrained=False)
    m.load_state_dict(torch.load(ckpt, map_location=dev))
    m = m.to(dev).eval()
    out = [[] for _ in views]
    with torch.no_grad():
        for i in range(0, len(X), 32):
            xb = (X[i:i + 32].to(dev).float() / 255 - mean) / std
            for k, v in enumerate(views):
                out[k].append(torch.softmax(m(v(xb)), 1)[:, 1].cpu().numpy())
    del m
    torch.cuda.empty_cache()
    return np.stack([np.concatenate(o) for o in out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--tta", choices=list(VIEWS), default="tta6")
    ap.add_argument("--arch", choices=TM.ARCHS, default="efficientnet_b3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sens-target", type=float, default=0.65)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--test", action="store_true", help="Also evaluate TEST once (refused if already present).")
    args = ap.parse_args()

    result = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            result = json.load(f)
    if args.test and "test" in result:
        sys.exit(f"Refusing: {args.out} already has a test evaluation. Test is evaluated once.")

    dev = torch.device("cuda")
    df, paths = evaluate.valid_rows(pd.read_csv(args.csv), args.img_dir)
    tr, va, te = TM.make_split_tvt(df, seed=args.split_seed)
    splits = {"val": va}
    if args.test:
        splits["test"] = te
    views = VIEWS[args.tta]

    members = []
    for spec in args.members:
        ck, _, sz = spec.partition(":")
        members.append((ck, int(sz) if sz else 224))

    probs = {}  # split -> list over members of [n_views, N]
    labels, lesions = {}, {}
    for name, idx in splits.items():
        sub = df.iloc[idx]
        labels[name] = np.array([1 if d == "mel" else 0 for d in sub.dx])
        lesions[name] = sub.lesion_id.values
        sub_paths = [paths[i] for i in idx]
        probs[name] = []
        cache = {}
        for ck, size in members:
            if size not in cache:
                cache[size] = cache_images(sub_paths, size)
            probs[name].append(member_probs(os.path.join(ROOT, ck) if not os.path.isabs(ck) else ck,
                                            args.arch, cache[size], views, dev))
        print(f"{name}: n={len(idx)} members={len(members)} views={len(views)}", flush=True)

    def ens(name, view_idx=None):
        arr = np.stack(probs[name])  # M, V, N
        if view_idx is not None:
            arr = arr[:, view_idx:view_idx + 1]
        return arr.reshape(-1, arr.shape[-1]).mean(0)

    y_val, les_val = labels["val"], lesions["val"]
    p_val = ens("val")
    t_val = evaluate.threshold_for_sensitivity(y_val, p_val, args.sens_target)
    if t_val is None:
        t_val, t_note = 0.5, f"no val threshold reaches sens >= {args.sens_target}; fell back to 0.5"
    else:
        t_note = f"highest val threshold with val melanoma sensitivity >= {args.sens_target}"

    per_member = []
    for k, (ck, size) in enumerate(members):
        pm_val = np.stack(probs["val"][k]).mean(0)
        per_member.append({"checkpoint": ck, "size": size,
                           "val_auc_views_avg": evaluate.roc_auc_score(y_val, pm_val),
                           "val_acc_at_0.5_orig_view": evaluate.metrics(y_val, probs["val"][k][0], 0.5)["accuracy"]})

    result.update({
        "arch": args.arch, "tta": args.tta,
        "members": [{"checkpoint": ck, "size": sz} for ck, sz in members],
        "split": "grouped_tvt (seed %d)" % args.split_seed,
        "sens_target": args.sens_target,
        "threshold_rule": t_note,
        "threshold_selected_on": "val",
        "val_threshold": t_val,
        "val_n_lesions": int(len(np.unique(les_val))),
        "per_member_val": per_member,
        "val_ensemble_at_0.5": evaluate.metrics(y_val, p_val, 0.5),
        "val_ensemble_at_val_threshold": evaluate.metrics(y_val, p_val, t_val),
    })
    result["val_ensemble_at_val_threshold"]["bootstrap_ci95"] = evaluate.bootstrap_ci(
        y_val, p_val, les_val, t_val, B=args.boot, seed=42)
    result["val_frontier"] = [
        {"t": round(t, 2), "sensitivity": evaluate.metrics(y_val, p_val, t)["melanoma_sensitivity"],
         "accuracy": evaluate.metrics(y_val, p_val, t)["accuracy"]}
        for t in np.round(np.arange(0.05, 0.96, 0.05), 2)]

    if args.test:
        y_te, les_te = labels["test"], lesions["test"]
        p_te = ens("test")
        result["test_n_lesions"] = int(len(np.unique(les_te)))
        result["test"] = {"at_val_threshold": evaluate.metrics(y_te, p_te, t_val),
                          "at_0.5": evaluate.metrics(y_te, p_te, 0.5)}
        result["test"]["at_val_threshold"]["bootstrap_ci95"] = evaluate.bootstrap_ci(
            y_te, p_te, les_te, t_val, B=args.boot, seed=42)
        result["test"]["at_0.5"]["bootstrap_ci95"] = evaluate.bootstrap_ci(
            y_te, p_te, les_te, 0.5, B=args.boot, seed=42)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, default=float)
    v = result["val_ensemble_at_val_threshold"]
    print(f"VAL threshold {t_val:.4f} ({t_note}): acc {v['accuracy']:.4f} sens {v['melanoma_sensitivity']:.4f} "
          f"spec {v['melanoma_specificity']:.4f} auc {v['auc_roc']:.4f}", flush=True)
    if args.test:
        for k in ("at_val_threshold", "at_0.5"):
            t = result["test"][k]
            print(f"TEST {k}: acc {t['accuracy']:.4f} sens {t['melanoma_sensitivity']:.4f} "
                  f"auc {t['auc_roc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
