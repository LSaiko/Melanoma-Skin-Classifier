import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import catch_rate as C  # noqa: E402


def _data(seed=0, n=400):
    rng = np.random.RandomState(seed)
    y = (rng.rand(n) < 0.15).astype(int)
    z = rng.randn(n) + 1.2 * y
    return y, z


def test_thr_for_sens_matches_brute_force():
    y, z = _data()
    for tau in (0.70, 0.80, 0.85):
        t = C.thr_for_sens(y, z, tau)
        assert (z[y == 1] >= t).mean() >= tau
        higher = z[y == 1][z[y == 1] > t]
        assert len(higher) == 0 or (z[y == 1] >= np.nextafter(t, np.inf)).mean() < tau


def test_temperature_keeps_ranking_and_operating_points():
    y, z = _data(1)
    T = C.fit_temperature(y, z)
    assert np.isfinite(T) and T > 0
    t_raw = C.thr_for_sens(y, z, 0.80)
    p_cal = C.sigmoid(z / T)
    t_cal = C.thr_for_sens(y, p_cal, 0.80)
    assert C.sens_spec_acc(y, z, t_raw) == C.sens_spec_acc(y, p_cal, t_cal)


def test_paired_bootstrap_structure():
    y, z = _data(2, n=300)
    les = np.arange(len(y)) // 2  # lesion ids: pairs of images
    res = C.paired_bootstrap(y, les, z, z + 0.01 * np.random.RandomState(3).randn(len(z)), 0.80, B=60)
    assert set(res) == {"point", "ci95", "n_resamples"}
    assert res["n_resamples"] > 0 and len(res["ci95"]) == 2


def test_meta_features_width_and_standardisation():
    C.LOC_ALL = {"back", "face", "unknown"}
    df = pd.DataFrame({"age": [40.0, np.nan, 60.0], "sex": ["male", "female", "other"],
                       "localization": ["back", "face", "weird"]})
    X = C.meta_features(df, df)
    assert X.shape == (3, 1 + 3 + 3)
    assert np.isfinite(X).all()
