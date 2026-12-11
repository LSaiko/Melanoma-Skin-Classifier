import io
import os
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

import export_onnx as X  # noqa: E402
import Training_Model as TM  # noqa: E402
from service import core  # noqa: E402


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    torch.manual_seed(0)
    m = TM.build_model("efficientnet_b3", pretrained=False).eval()
    p = X.export_model(m, d / "member_s42.onnx")
    return d, m, p


def test_onnx_parity_with_pytorch(model_dir):
    _, m, p = model_dir
    assert X.parity(m, p, n=2) < 1e-4


def test_numpy_views_match_torch_views():
    a = np.random.default_rng(0).standard_normal((1, 3, 8, 8)).astype(np.float32)
    t = torch.from_numpy(a)
    tv = [lambda x: x, lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [2]), lambda x: torch.rot90(x, 1, [2, 3]),
          lambda x: torch.rot90(x, 2, [2, 3]), lambda x: torch.rot90(x, 3, [2, 3])]
    for nv, tf in zip(core.VIEWS, tv):
        assert np.array_equal(np.ascontiguousarray(nv(a)), tf(t).numpy())


def test_drift_check_flags_two_features_out():
    ref = {"ranges": {"mean_r": [0.4, 0.9], "aspect": [1.3, 1.4], "min_side": [400, 500]}}
    ok = {"mean_r": 0.5, "aspect": 1.33, "min_side": 450}
    assert core.drift_check(ok, ref)["flag"] is False
    one = dict(ok, min_side=3000)
    assert core.drift_check(one, ref)["flag"] is False
    two = dict(one, aspect=0.5)
    r = core.drift_check(two, ref)
    assert r["flag"] is True and set(r["features_out_of_range"]) == {"aspect", "min_side"}


def _jpeg(size=(120, 90)):
    b = io.BytesIO()
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(b, "JPEG")
    return b.getvalue()


def test_api_returns_probability_threshold_and_warning(model_dir, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from service import app as A
    monkeypatch.setenv("MODEL_DIR", str(model_dir[0]))
    A._state["ens"] = None
    c = TestClient(A.app)
    r = c.post("/predict", files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200
    j = r.json()
    assert 0 <= j["probability"] <= 1 and j["threshold"] == core.THRESHOLD
    assert "NOT VALIDATED EXTERNALLY" in j["warning"] and j["model"]["tta_views"] == 6
    assert c.post("/predict", files={"file": ("x.jpg", b"not an image", "image/jpeg")}).status_code == 400
    assert "NOT VALIDATED EXTERNALLY" in c.get("/health").json()["warning"]
    assert c.get("/drift").json()["window"] >= 0


def test_health_503_without_models(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from service import app as A
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    A._state["ens"] = None
    assert TestClient(A.app).get("/health").status_code == 503
