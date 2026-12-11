import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import external_validate as X  # noqa: E402


def test_label_rules_explicit_only():
    assert X.label_of({"diagnosis_1": "Malignant", "diagnosis_3": "Melanoma Invasive"}) == 1
    assert X.label_of({"diagnosis_1": "Benign", "diagnosis_3": "Nevus"}) == 0
    assert X.label_of({"diagnosis_1": "Malignant", "diagnosis_3": "Basal cell carcinoma"}) == 0
    assert X.label_of({"diagnosis_1": "Indeterminate"}) is None
    assert X.label_of({}) is None


def test_sampling_keeps_all_melanoma_caps_and_is_seeded():
    df = pd.DataFrame({"isic_id": [f"I{i:05d}" for i in range(2000)], "label": [1] * 100 + [0] * 1900})
    a, fa = X.sample_manifest(df, cap=500, seed=1)
    b, _ = X.sample_manifest(df, cap=500, seed=1)
    assert len(a) == 500 and a.label.sum() == 100 and a.equals(b)
    assert abs(fa - 400 / 1900) < 1e-9
    small, f = X.sample_manifest(df.iloc[:150], cap=500, seed=1)
    assert len(small) == 150 and f == 1.0


def _img(seed, noise=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (64, 64, 3)).astype(np.uint8)
    base = np.kron(base[::8, ::8], np.ones((8, 8, 1), np.uint8))   # blocky: stable phash
    if noise:
        base = np.clip(base.astype(int) + rng.integers(-noise, noise + 1, base.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(base)


def test_phash_near_duplicate_vs_different():
    a, a2, b = _img(1), _img(1, noise=3), _img(2)
    ha, ha2, hb = X.phash64(a), X.phash64(a2), X.phash64(b)
    arr = np.array([ha], dtype=np.uint64)
    assert X.hamming_min(ha2, arr) <= X.PHASH_MAX
    assert X.hamming_min(hb, arr) > X.PHASH_MAX


def test_dedupe_decision_reasons():
    ham = pd.DataFrame({"isic_id": ["H1"], "sha_file": ["f1"], "sha_pix": ["p1"], "phash": np.array([0], dtype=np.uint64)})
    far = np.uint64(2 ** 64 - 1)
    ext = pd.DataFrame({"isic_id": ["same_id", "E2", "E3", "E4"], "sha_file": ["x", "f1", "x", "x"],
                        "sha_pix": ["x", "x", "x", "x"], "phash": np.array([far, far, 3, far], dtype=np.uint64)})
    keep, reasons, _ = X.dedupe_decision(ext, ham, ham_ids=["same_id"])
    assert list(keep) == [False, False, False, True]
    assert reasons[0] == "id_in_ham" and reasons[1] == "exact_hash" and reasons[2].startswith("phash")


def test_metrics_perfect_and_calibration():
    y = np.array([0] * 50 + [1] * 50)
    p = np.where(y == 1, 0.9, 0.1)
    m = X.full_metrics(y, p, np.arange(100), t=0.5, B=50)
    assert m["sensitivity"]["value"] == 1 and m["specificity"]["value"] == 1 and m["auc"]["value"] == 1
    rng = np.random.default_rng(0)
    pp = rng.random(20000)
    yy = (rng.random(20000) < pp).astype(int)
    assert X.ece_bins(yy, pp)[0] < 0.03          # calibrated by construction


def test_cluster_bootstrap_uses_clusters_and_ppv_shift():
    y = np.array([0, 1] * 40)
    p = np.where(y == 1, 0.8, 0.2)
    ci = X.cluster_boot(y, p, 0.5, np.repeat(np.arange(8), 10), B=20)
    assert ci["sensitivity"][0] <= 1 <= ci["sensitivity"][1]
    f = X.make_ppv(0.02)({"sensitivity": 0.7, "specificity": 0.9})
    assert 0.1 < f["ppv_natural"] < 0.2


def test_subgroups_and_site_mapping():
    assert X.age_band(39) == "<40" and X.age_band(60) == ">=60" and X.age_band(None) == "unknown"
    assert X.site_group("Head and neck") == "head_neck" and X.site_group("scalp") == "head_neck"
    assert X.site_group("Lower extremity") == "lower_limb" and X.site_group("Palms and soles") == "acral_genital_other"
    rng = np.random.default_rng(0)
    n = 1000
    y = (rng.random(n) < 0.3).astype(int)
    df = pd.DataFrame(dict(label=y, p=np.clip(y * 0.6 + rng.random(n) * 0.4, 0, 1), cluster=np.arange(n),
                           age=rng.integers(20, 80, n), sex=rng.choice(["male", "female"], n),
                           site=rng.choice(["Trunk", "Head and neck"], n)))
    t = X.subgroup_table(df, B=20)
    assert t["sex_g=male"]["n"] + t["sex_g=female"]["n"] == n
    assert t["sex_g=male"]["ci95"] != "n too small"
