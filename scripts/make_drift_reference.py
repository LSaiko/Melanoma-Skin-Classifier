"""Reference input statistics for the drift check, from HAM10000 TRAIN images only (seeded sample of 1500). No training."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import Training_Model as TM  # noqa: E402
from service.core import image_stats  # noqa: E402

IMG = "C:/Users/Admin/Projects/_data/ham10000"


def main():
    spl = pd.read_csv(ROOT / "docs" / "split_manifest_tvt.csv")
    ids = spl[spl.split == "train"].image_id.sample(1500, random_state=42)
    rows = []
    for i in ids:
        with Image.open(TM.find_image(IMG, i)) as im:
            rows.append(image_stats(im))
    df = pd.DataFrame(rows)
    ref = dict(source="HAM10000 train split, 1500 images, sample seed 42", rule="flag when >= 2 features outside [p1, p99]",
               ranges={c: [float(np.percentile(df[c], 1)), float(np.percentile(df[c], 99))] for c in df.columns})
    (ROOT / "service" / "drift_reference.json").write_text(json.dumps(ref, indent=1))
    print(json.dumps(ref, indent=1))


if __name__ == "__main__":
    main()
