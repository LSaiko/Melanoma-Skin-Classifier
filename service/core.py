"""Inference core: frozen 3-member EfficientNet-B3 ONNX ensemble, 6-view TTA, frozen threshold, drift check.

Mirrors scripts/eval_ensemble_tta.py: PIL RGB -> 300x300 bilinear -> ImageNet normalisation; mean of softmax(melanoma)
over members x views (identity, hflip, vflip, rot90, rot180, rot270). Research/education only.
"""
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 300
THRESHOLD = 0.5040419101715088          # frozen from HAM val (docs/runs/final_effb3_300_ens3_tta6.json)
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)
WARNING = ("NOT VALIDATED EXTERNALLY / RESEARCH USE ONLY. On 5,503 ISIC 2020 images outside HAM10000 this model reached melanoma "
           "sensitivity 0.106 and AUC 0.716 at the threshold returned here (HAM10000 test: 0.708 / 0.926). A low score does NOT "
           "exclude melanoma. Not a medical device; do not use for diagnosis, screening or any clinical decision.")
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS = ROOT / "packaging" / "models"
DRIFT_REF = Path(__file__).resolve().parent / "drift_reference.json"
VIEWS = [lambda x: x,
         lambda x: x[:, :, :, ::-1],
         lambda x: x[:, :, ::-1, :],
         lambda x: np.rot90(x, 1, (2, 3)),
         lambda x: np.rot90(x, 2, (2, 3)),
         lambda x: np.rot90(x, 3, (2, 3))]


def preprocess(img):
    """PIL image -> float32 [1,3,SIZE,SIZE], normalised."""
    a = np.asarray(img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255.0
    return (a.transpose(2, 0, 1)[None] - MEAN) / STD


def image_stats(img):
    """Cheap input features for drift: per-channel mean/std in [0,1], aspect ratio, shorter side in pixels."""
    a = np.asarray(img.convert("RGB").resize((128, 128)), np.float32) / 255.0
    f = {f"mean_{c}": float(a[..., i].mean()) for i, c in enumerate("rgb")}
    f.update({f"std_{c}": float(a[..., i].std()) for i, c in enumerate("rgb")})
    w, h = img.size
    f["aspect"], f["min_side"] = w / h, float(min(w, h))
    return f


def drift_check(stats, ref, min_out=2):
    """Flag features outside the reference [p1, p99] range; image flagged when >= min_out features are out."""
    out = [k for k, (lo, hi) in ref["ranges"].items() if not lo <= stats[k] <= hi]
    return dict(flag=len(out) >= min_out, features_out_of_range=out)


class Ensemble:
    def __init__(self, model_dir=DEFAULT_MODELS, providers=("CPUExecutionProvider",)):
        import onnxruntime as ort
        files = sorted(Path(model_dir).glob("member_s*.onnx"))
        if not files:
            raise FileNotFoundError(f"no member_s*.onnx in {model_dir}; run scripts/export_onnx.py")
        self.names = [f.name for f in files]
        self.sessions = [ort.InferenceSession(str(f), providers=list(providers)) for f in files]
        self.ref = json.loads(DRIFT_REF.read_text()) if DRIFT_REF.exists() else None

    def probability(self, img):
        x = preprocess(img)
        batch = np.ascontiguousarray(np.concatenate([v(x) for v in VIEWS]), np.float32)   # [6,3,H,W]
        ps = []
        for s in self.sessions:
            z = s.run(None, {"input": batch})[0]
            e = np.exp(z - z.max(1, keepdims=True))
            ps.append((e / e.sum(1, keepdims=True))[:, 1])
        return float(np.mean(ps))

    def predict(self, img):
        p = self.probability(img)
        st = image_stats(img)
        return dict(probability=p, threshold=THRESHOLD, above_threshold=bool(p >= THRESHOLD), warning=WARNING,
                    model=dict(arch="efficientnet_b3", input_px=SIZE, members=self.names, tta_views=len(VIEWS)),
                    input_drift=drift_check(st, self.ref) if self.ref else None)


def open_image(data):
    img = Image.open(io.BytesIO(data))
    img.load()
    return img
