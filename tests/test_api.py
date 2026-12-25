"""Unit & integration tests for the CPU-only FastAPI `/check` and `/health` endpoints."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from phoneme_vn_kids.api import create_app
from phoneme_vn_kids.audio import TARGET_SR


def test_fastapi_health_and_check_real_model():
    models_dir = Path(__file__).resolve().parents[1] / "models"
    if not (models_dir / "vn_kids_hubert_gopt_v2" / "encoder_ctc_superb_int8.onnx").exists():
        pytest.skip("vn_kids_hubert_gopt_v2 ONNX bundle not present locally")

    app = create_app(model_key="vn_kids_hubert_gopt_v2", models_dir=models_dir, num_threads=2, max_concurrent=1)
    with TestClient(app) as client:
        # 1. Health endpoint
        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["model_key"] == "vn_kids_hubert_gopt_v2"
        assert h["ipa_standard"] == "US-IPA-41"

        # 2. Validation error when transcript is missing
        buf = io.BytesIO()
        t = np.arange(TARGET_SR * 2, dtype=np.float32) / TARGET_SR
        wav = (0.15 * np.sin(2 * np.pi * 260 * t)).astype(np.float32)
        sf.write(buf, wav, TARGET_SR, format="WAV", subtype="PCM_16")
        wav_bytes = buf.getvalue()

        r_err = client.post("/check", files={"file": ("test.wav", wav_bytes, "audio/wav")})
        assert r_err.status_code == 422

        # 3. Valid POST /check with real Educa audio if available, else synthetic WAV
        educa_wavs = sorted((Path(__file__).resolve().parents[1] / "data" / "educa_vn_kids" / "wavs").glob("*.wav"))
        payload_bytes = educa_wavs[0].read_bytes() if educa_wavs else wav_bytes
        r_ok = client.post(
            "/check",
            files={"file": ("sample.wav", payload_bytes, "audio/wav")},
            data={"transcript": "I have a stomach ache", "use_vad": "true", "calibration": "v2"},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["status"] == "ok"
        assert body["ipa_standard"] == "US-IPA-41"
        assert 0.0 <= body["total_score_100"] <= 100.0
        assert 1 <= body["star"] <= 5
        assert len(body["words"]) == 5
        assert all("phonemes" in w and len(w["phonemes"]) > 0 for w in body["words"])
