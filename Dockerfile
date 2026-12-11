# Research-only inference service. NOT externally validated (see README). No PyTorch needed at runtime.
# Build after: python scripts/export_onnx.py   (creates packaging/models/member_s*.onnx, not tracked by git)
FROM python:3.12-slim
WORKDIR /app
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt
COPY service/ service/
COPY packaging/models/ packaging/models/
ENV MODEL_DIR=/app/packaging/models
EXPOSE 8000
USER nobody
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
