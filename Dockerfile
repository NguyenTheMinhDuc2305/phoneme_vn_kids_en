FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PHONEME_MODEL_KEY=vn_kids_hubert_gopt_v2 \
    PHONEME_MODELS_DIR=/app/models \
    ORT_NUM_THREADS=4 \
    MAX_CONCURRENT_INFER=2

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts/run_api.py ./scripts/run_api.py

RUN pip install --no-cache-dir \
    fastapi uvicorn python-multipart \
    onnxruntime numpy scipy soundfile cmudict tabulate requests

# Mount models/vn_kids_hubert_gopt_v2 and models/vad/silero_vad.onnx at runtime or COPY them in
EXPOSE 8000
CMD ["python", "scripts/run_api.py", "--host", "0.0.0.0", "--port", "8000"]
