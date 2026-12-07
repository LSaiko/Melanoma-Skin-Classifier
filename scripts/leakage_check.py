"""Measure lesion-level leakage between train and val under each split mode.

Uses Training_Model.make_split (the same function the training script uses).
Images are NOT required: all metadata rows are treated as valid. The real
training run drops rows whose image is missing or corrupt, so its split can
differ slightly from this one.

Usage:
    python scripts/leakage_check.py --csv path/to/HAM10000_metadata.csv --out docs/leakage_check.json
"""
import argparse
import json
import os
import sys

import pandas as pd
import sklearn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import Training_Model  # noqa: E402


def summarise(df, mode):
    train_idx, val_idx = Training_Model.make_split(df, mode=mode)
    tr, va = df.iloc[train_idx], df.iloc[val_idx]
    train_lesions = set(tr.lesion_id)
    val_lesions = set(va.lesion_id)
    leaked_lesions = val_lesions & train_lesions
    leaked_rows = int(va.lesion_id.isin(train_lesions).sum())
    return {
        "mode": mode,
        "train_size": len(tr),
        "val_size": len(va),
        "val_fraction": round(len(va) / len(df), 4),
        "train_mel": int((tr.dx == "mel").sum()),
        "val_mel": int((va.dx == "mel").sum()),
        "train_mel_pct": round(100 * (tr.dx == "mel").mean(), 2),
        "val_mel_pct": round(100 * (va.dx == "mel").mean(), 2),
        "val_images_with_lesion_in_train": leaked_rows,
        "val_images_with_lesion_in_train_pct": round(100 * leaked_rows / len(va), 2),
        "distinct_val_lesions": len(val_lesions),
        "distinct_leaked_lesions": len(leaked_lesions),
        "distinct_leaked_lesions_pct": round(100 * len(leaked_lesions) / len(val_lesions), 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="Path to HAM10000_metadata.csv")
    p.add_argument("--out", default=os.path.join(ROOT, "docs", "leakage_check.json"))
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    result = {
        "source_csv": os.path.basename(args.csv),
        "rows": len(df),
        "unique_lesions": int(df.lesion_id.nunique()),
        "assumption": "all metadata rows treated as valid (no images available); "
                      "real run drops missing/corrupt images",
        "versions": {"pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "splits": {m: summarise(df, m) for m in ("image", "grouped")},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["splits"], indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
