"""Write the lesion-grouped 3-way split manifest (image_id, lesion_id, dx, split) and a summary.

Usage:
    python scripts/write_split_manifest.py --img-dir <HAM10000 root> --csv <metadata csv>
"""
import argparse
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import evaluate  # noqa: E402
import Training_Model as TM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "docs"))
    args = ap.parse_args()

    df, _ = evaluate.valid_rows(pd.read_csv(args.csv), args.img_dir)
    tr, va, te = TM.make_split_tvt(df, seed=args.seed)
    rows = df[["image_id", "lesion_id", "dx"]].copy()
    rows["split"] = "train"
    rows.iloc[va, rows.columns.get_loc("split")] = "val"
    rows.iloc[te, rows.columns.get_loc("split")] = "test"
    rows.to_csv(os.path.join(args.out_dir, "split_manifest_tvt.csv"), index=False)

    summary = {"split_mode": "grouped_tvt", "seed": args.seed, "n_images_valid": int(len(df)), "splits": {}}
    for name in ("train", "val", "test"):
        sub = rows[rows.split == name]
        summary["splits"][name] = {
            "images": int(len(sub)),
            "lesions": int(sub.lesion_id.nunique()),
            "melanoma_images": int((sub.dx == "mel").sum()),
            "melanoma_lesions": int(sub[sub.dx == "mel"].lesion_id.nunique()),
            "dx_counts": {k: int(v) for k, v in sub.dx.value_counts().sort_index().items()},
        }
    lesion_sets = {n: set(rows[rows.split == n].lesion_id) for n in ("train", "val", "test")}
    summary["lesion_overlap"] = {
        "train_val": len(lesion_sets["train"] & lesion_sets["val"]),
        "train_test": len(lesion_sets["train"] & lesion_sets["test"]),
        "val_test": len(lesion_sets["val"] & lesion_sets["test"]),
    }
    assert all(v == 0 for v in summary["lesion_overlap"].values()), summary["lesion_overlap"]
    with open(os.path.join(args.out_dir, "split_summary_tvt.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
