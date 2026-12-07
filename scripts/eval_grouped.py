"""Evaluate a checkpoint on the lesion-grouped validation split used by Training_Model.py.

The split is rebuilt with Training_Model.make_split(mode="grouped", seed=42) over the same
valid-row ordering the training script uses. There is no separate test set in the training
script: this validation split is also the early-stopping / best-checkpoint selection set, so
the numbers are selection-set numbers and are optimistic.

Usage:
    python scripts/eval_grouped.py --img-dir <HAM10000 root> --csv <metadata csv> \
        --ckpt checkpoints/resnet18_best.pth --out docs/eval_grouped.json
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
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, roc_auc_score,
                             accuracy_score, precision_score, recall_score)
from torch.utils.data import DataLoader
from torchvision import models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import Training_Model as TM  # noqa: E402


def valid_rows(df_full, img_dir):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "resnet18_best.pth"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "eval_grouped.json"))
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    df_full = pd.read_csv(args.csv)
    df, paths = valid_rows(df_full, args.img_dir)
    _, val_idx = TM.make_split(df, mode="grouped", seed=42)
    val_df = df.iloc[val_idx]
    val_paths = [paths[i] for i in val_idx]
    y_true = np.array([1 if d == "mel" else 0 for d in val_df.dx])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model = model.to(device).eval()

    loader = DataLoader(TM.SkinDataset(val_df, val_paths, TM.val_transforms),
                        batch_size=args.batch_size, shuffle=False, num_workers=0)
    probs, preds = [], []
    with torch.no_grad():
        for imgs, _ in loader:
            out = model(imgs.to(device))
            p = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
            probs.extend(p)
            preds.extend((p >= 0.5).astype(int))
    y_pred = np.array(preds)
    y_prob = np.array(probs)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result = {
        "checkpoint": os.path.relpath(args.ckpt, ROOT).replace("\\", "/"),
        "split": "grouped (make_split mode=grouped, seed=42, StratifiedGroupKFold fold 1 of 5)",
        "selection_caveat": "Same set used for early stopping and best-checkpoint selection in "
                            "Training_Model.py; no separate test set. Numbers are optimistic.",
        "decision_threshold": 0.5,
        "n_val_images": int(len(y_true)),
        "n_val_lesions": int(val_df.lesion_id.nunique()),
        "support": {"non_melanoma": int((y_true == 0).sum()), "melanoma": int((y_true == 1).sum())},
        "confusion_matrix": {"labels": ["non_melanoma", "melanoma"],
                             "rows_true_cols_pred": [[int(tn), int(fp)], [int(fn), int(tp)]]},
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred), 4),
        "auc_roc": round(roc_auc_score(y_true, y_prob), 4),
        "melanoma_sensitivity_recall": round(recall_score(y_true, y_pred, pos_label=1), 4),
        "melanoma_specificity": round(tn / (tn + fp), 4),
        "melanoma_precision_ppv": round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "non_melanoma_recall": round(recall_score(y_true, y_pred, pos_label=0), 4),
        "non_melanoma_precision_npv": round(precision_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        "device": str(device),
        "torch": torch.__version__,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
