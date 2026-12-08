import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import catch_rate as C  # noqa: E402
import Training_Model as TM  # noqa: E402


def test_ecdf_rank_range_and_monotone():
    ref = np.array([0.1, 0.5, 0.9, 0.3])
    s = np.array([0.0, 0.2, 0.5, 1.0])
    r = C.ecdf_rank(ref, s)
    assert np.all((r >= 0) & (r <= 1))
    assert np.all(np.diff(r) >= 0)
    assert r[0] == 0.0 and r[-1] == 1.0


def test_rank_fuse_equal_weights_and_shape():
    rng = np.random.RandomState(0)
    zi_a, zh_a = rng.randn(200), rng.randn(150)
    zi_b, zh_b = rng.randn(200), rng.randn(150)
    fi, fh = C.rank_fuse(zi_a, zh_a, zi_b, zh_b)
    assert fi.shape == (200,) and fh.shape == (150,)
    expected = 0.5 * C.ecdf_rank(zi_a, zh_a) + 0.5 * C.ecdf_rank(zi_b, zh_b)
    assert np.allclose(fh, expected)


def test_rank_fuse_identity_when_both_equal():
    rng = np.random.RandomState(1)
    zi, zh = rng.randn(100), rng.randn(80)
    fi, fh = C.rank_fuse(zi, zh, zi, zh)
    assert np.allclose(fh, C.ecdf_rank(zi, zh))


def test_convnext_tiny_head_is_two_class():
    m = TM.build_model("convnext_tiny", pretrained=False).eval()
    with torch.no_grad():
        out = m(torch.zeros(1, 3, 224, 224))
    assert out.shape == (1, 2)


@pytest.mark.skipif(not os.path.exists(C.DINO_CKPT), reason="DINOv2 cache file not present")
def test_dinov2_checkpoint_keys_match_timm_model():
    torch.set_num_threads(1)
    m = C.load_dinov2(torch.device("cpu"))
    assert m.num_features == 768
