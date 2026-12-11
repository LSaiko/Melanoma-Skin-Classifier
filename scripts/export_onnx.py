"""Export the frozen ensemble members (EfficientNet-B3, 300 px) to ONNX and check parity with PyTorch.

    python scripts/export_onnx.py            # exports exp_l4_b3_300_wce_s42/43/44 -> packaging/models/member_s{N}.onnx
Writes packaging/models/manifest.json (sha256 of each file + max |prob diff| vs PyTorch on a fixed random batch).
No training. Weights stay out of git (packaging/models/ is ignored).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import Training_Model as TM  # noqa: E402

SIZE = 300
SEEDS = (42, 43, 44)
OUT = ROOT / "packaging" / "models"


def export_model(model, path, size=SIZE):
    """Legacy (TorchScript) exporter, dynamic batch axis. Returns path."""
    model = model.eval().cpu()
    torch.onnx.export(model, torch.zeros(1, 3, size, size), str(path), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    return Path(path)


def parity(model, onnx_path, size=SIZE, n=4, seed=0):
    """Max abs difference of melanoma PROBABILITY between PyTorch and ONNX Runtime on a fixed random batch."""
    import onnxruntime as ort
    x = np.random.default_rng(seed).standard_normal((n, 3, size, size)).astype(np.float32)
    with torch.no_grad():
        ref = torch.softmax(model.eval().cpu()(torch.from_numpy(x)), 1)[:, 1].numpy()
    out = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    got = np.exp(out - out.max(1, keepdims=True))
    got = (got / got.sum(1, keepdims=True))[:, 1]
    return float(np.abs(ref - got).max())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = {}
    for s in SEEDS:
        ck = ROOT / "checkpoints" / f"exp_l4_b3_300_wce_s{s}" / "resnet18_best.pth"   # legacy filename, B3 weights
        m = TM.build_model("efficientnet_b3", pretrained=False)
        m.load_state_dict(torch.load(ck, map_location="cpu"))
        p = export_model(m, OUT / f"member_s{s}.onnx")
        d = parity(m, p)
        assert d < 1e-4, f"parity failed for seed {s}: {d}"
        man[p.name] = dict(source=str(ck.relative_to(ROOT)).replace("\\", "/"), sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                           max_abs_prob_diff_vs_pytorch=d, bytes=p.stat().st_size)
        print(p.name, man[p.name])
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
