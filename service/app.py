"""FastAPI service. Run: uvicorn service.app:app --host 0.0.0.0 --port 8000   (MODEL_DIR env overrides the model folder)."""
import os
import threading
from collections import deque

from fastapi import FastAPI, File, HTTPException, UploadFile

from service.core import DEFAULT_MODELS, THRESHOLD, WARNING, Ensemble, open_image

app = FastAPI(title="Melanoma classifier (research only, NOT externally validated)", version="0.1.0",
              description=WARNING)
_state = {"ens": None}
_window = deque(maxlen=200)          # recent drift flags (rolling window)
_lock = threading.Lock()
MAX_BYTES = 15 * 1024 * 1024


def ensemble():
    if _state["ens"] is None:
        _state["ens"] = Ensemble(os.environ.get("MODEL_DIR", DEFAULT_MODELS))
    return _state["ens"]


@app.get("/health")
def health():
    try:
        e = ensemble()
        return {"status": "ok", "members": e.names, "threshold": THRESHOLD, "warning": WARNING}
    except FileNotFoundError as ex:
        raise HTTPException(503, str(ex))


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image too large")
    try:
        img = open_image(data)
    except Exception:
        raise HTTPException(400, "not a readable image")
    res = ensemble().predict(img)
    if res["input_drift"]:
        with _lock:
            _window.append(res["input_drift"]["flag"])
    return res


@app.get("/drift")
def drift():
    with _lock:
        n = len(_window)
        return {"window": n, "flagged_fraction": (sum(_window) / n) if n else None,
                "note": "fraction of recent inputs with >=2 features outside the HAM10000 train 1st-99th percentile range"}
