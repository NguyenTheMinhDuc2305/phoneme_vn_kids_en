"""Production CPU-only FastAPI service for English phoneme pronunciation assessment.

Matches Educa's `POST /check` multipart/form-data contract (`file` + `transcript`), runs
100% on CPU via ONNX Runtime (`vn_kids_hubert_gopt_v2` + Kids-Safe Hybrid Silero VAD ONNX),
and outputs 3-level (sentence -> word -> phoneme) scores using 41 standard US-IPA symbols.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from phoneme_vn_kids.audio import TARGET_SR, resample_to_16k
from phoneme_vn_kids.engines import BasePhonemeEngine, load_engine
from phoneme_vn_kids.g2p import text_to_word_phones
from phoneme_vn_kids.postprocess import CALIBRATION_PROFILES, postprocess_utterance_result
from phoneme_vn_kids.vad import SileroVadOnnx, load_default_vad

logger = logging.getLogger("phoneme_vn_kids.api")

_MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB upload safety cap


class _RuntimeState:
    engine: Optional[BasePhonemeEngine] = None
    vad: Optional[SileroVadOnnx] = None
    semaphore: Optional[asyncio.Semaphore] = None
    model_key: str = "vn_kids_hubert_gopt_v2"
    num_threads: int = 4
    max_concurrent: int = 2
    models_dir: Path = Path(__file__).resolve().parents[2] / "models"


state = _RuntimeState()


def decode_audio_bytes_to_16k(raw_bytes: bytes, filename: str = "audio.wav") -> np.ndarray:
    """Decode WAV/FLAC/OGG directly in memory, or MP3/M4A/WEBM/AAC via ffmpeg -> 16kHz mono float32."""
    if not raw_bytes or len(raw_bytes) < 256:
        raise ValueError("Uploaded audio file is empty or too small.")

    suffix = Path(filename or "audio.wav").suffix.lower() or ".wav"
    if suffix in (".wav", ".flac", ".ogg"):
        try:
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            return resample_to_16k(wav, int(sr))
        except Exception:
            pass  # Fall through to ffmpeg if container header is non-standard

    tmp_in = None
    tmp_out = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f_in:
            f_in.write(raw_bytes)
            tmp_in = Path(f_in.name)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f_out:
            tmp_out = Path(f_out.name)

        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(tmp_in),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(TARGET_SR),
                "-acodec",
                "pcm_s16le",
                str(tmp_out),
            ],
            capture_output=True,
            timeout=25,
        )
        if proc.returncode != 0 or not tmp_out.exists() or tmp_out.stat().st_size < 512:
            err = (proc.stderr or b"").decode("utf-8", errors="ignore").strip()
            raise ValueError(f"Audio decode failed via ffmpeg: {err[:160]}")

        wav, sr = sf.read(str(tmp_out), dtype="float32", always_2d=False)
        return resample_to_16k(wav, int(sr))
    finally:
        if tmp_in is not None:
            tmp_in.unlink(missing_ok=True)
        if tmp_out is not None:
            tmp_out.unlink(missing_ok=True)


def _run_scoring_sync(
    *,
    raw_bytes: bytes,
    filename: str,
    transcript: str,
    use_vad: bool,
    calibration: str,
    vad_threshold: float,
    vad_pad_ms: float,
) -> Dict[str, Any]:
    if state.engine is None:
        raise RuntimeError("Phoneme scoring engine is not initialized.")

    t0 = time.perf_counter()
    wav = decode_audio_bytes_to_16k(raw_bytes, filename=filename)
    orig_sec = round(len(wav) / TARGET_SR, 3)
    if orig_sec < 0.25:
        raise ValueError("Audio is too short (< 0.25s).")
    if orig_sec > 30.0:
        wav = wav[: int(30.0 * TARGET_SR)]

    vad_meta: Dict[str, Any] = {
        "enabled": bool(use_vad and state.vad is not None),
        "orig_sec": orig_sec,
        "trimmed_sec": orig_sec,
        "vad_ms": 0.0,
    }
    score_wav = wav
    score_dur = len(wav) / TARGET_SR

    if use_vad and state.vad is not None:
        tr = state.vad.trim_audio(wav, threshold=vad_threshold, pad_ms=vad_pad_ms)
        score_wav = tr.wav
        score_dur = tr.trimmed_sec
        vad_meta = {
            "enabled": True,
            "orig_sec": tr.orig_sec,
            "trimmed_sec": tr.trimmed_sec,
            "leading_trimmed_sec": tr.leading_trimmed_sec,
            "trailing_trimmed_sec": tr.trailing_trimmed_sec,
            "vad_ms": tr.vad_ms,
        }

    word_phones = text_to_word_phones(transcript, strip_stress_digits=False)
    if not word_phones:
        raise ValueError("Transcript contains no valid English words.")
    words = [w for w, _ in word_phones]
    word_phone_counts = [len(phs) for _, phs in word_phones]
    canonical_phones = [ph for _, phs in word_phones for ph in phs]

    res = state.engine.score_utterance(
        wav=score_wav,
        duration_sec=score_dur,
        canonical_phones=canonical_phones,
        words=words,
        word_phone_counts=word_phone_counts,
    )

    cal_profile = CALIBRATION_PROFILES.get(calibration, CALIBRATION_PROFILES["v2"])
    payload = postprocess_utterance_result(res, profile=cal_profile)
    e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "status": "ok",
        "transcript": transcript.strip(),
        "e2e_ms": e2e_ms,
        "vad": vad_meta,
        **payload,
    }


def create_app(
    *,
    model_key: Optional[str] = None,
    models_dir: Optional[Path] = None,
    num_threads: Optional[int] = None,
    max_concurrent: Optional[int] = None,
) -> FastAPI:
    """Create FastAPI application with single-load ONNX engine & Silero VAD lifespan."""
    resolved_model = model_key or os.getenv("PHONEME_MODEL_KEY", "vn_kids_hubert_gopt_v2")
    resolved_models_dir = Path(models_dir or os.getenv("PHONEME_MODELS_DIR", str(state.models_dir)))
    resolved_threads = int(num_threads or os.getenv("ORT_NUM_THREADS", "4"))
    resolved_conc = int(max_concurrent or os.getenv("MAX_CONCURRENT_INFER", "2"))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.model_key = resolved_model
        state.models_dir = resolved_models_dir
        state.num_threads = resolved_threads
        state.max_concurrent = resolved_conc
        state.semaphore = asyncio.Semaphore(resolved_conc)

        logger.info(
            "Loading CPU ONNX model '%s' from %s (threads=%d, max_concurrent=%d)...",
            resolved_model,
            resolved_models_dir,
            resolved_threads,
            resolved_conc,
        )
        state.engine = load_engine(resolved_model, models_dir=resolved_models_dir, num_threads=resolved_threads)
        state.vad = load_default_vad(resolved_models_dir, num_threads=1)
        # Warmup one tiny dummy pass so first user request is already fast
        dummy_wav = np.zeros(TARGET_SR, dtype=np.float32)
        state.engine.score_utterance(
            wav=dummy_wav,
            duration_sec=1.0,
            canonical_phones=["HH", "EH1", "L", "OW1"],
            words=["hello"],
            word_phone_counts=[4],
        )
        logger.info(
            "API ready! model=%s (%.1f MB) | vad=%s",
            state.engine.model_key,
            state.engine.model_size_mb,
            state.vad is not None,
        )
        yield
        state.engine = None
        state.vad = None

    app = FastAPI(
        title="phoneme_vn_kids — CPU ONNX English Phoneme Pronunciation API",
        description=(
            "CPU-only ONNX English phoneme pronunciation assessment API for Vietnamese students "
            "(HuBERT-Base + Mini-GOPT Selective INT8 + Kids-Safe Hybrid Silero VAD, 41 Standard US-IPA)."
        ),
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/")
    async def root() -> Dict[str, Any]:
        return {
            "service": "phoneme_vn_kids",
            "version": "2.0.0",
            "model": state.model_key,
            "ipa_standard": "US-IPA-41",
            "endpoints": {"check": "POST /check", "health": "GET /health", "docs": "GET /docs"},
        }

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        if state.engine is None:
            raise HTTPException(status_code=503, detail="Engine not loaded")
        return {
            "status": "ok",
            "model_key": state.engine.model_key,
            "model_name": state.engine.model_name,
            "model_size_mb": round(state.engine.model_size_mb, 2),
            "vad_loaded": state.vad is not None,
            "cpu_threads": state.num_threads,
            "max_concurrent": state.max_concurrent,
            "ipa_standard": "US-IPA-41",
        }

    @app.post("/check")
    async def check_pronunciation(
        file: UploadFile = File(..., description="Audio file (.wav, .mp3, .m4a, .webm, .flac, .ogg)"),
        transcript: Optional[str] = Form(None, description="Target English sentence read by the student"),
        text: Optional[str] = Form(None, description="Optional alias for `transcript`"),
        use_vad: bool = Form(True, description="Enable Kids-Safe Hybrid Silero VAD edge trimming"),
        calibration: str = Form("v2", description="Calibration profile: v2 | ver1 | gentle | raw"),
        vad_threshold: float = Form(0.35),
        vad_pad_ms: float = Form(200.0),
    ) -> Dict[str, Any]:
        target_text = (transcript or text or "").strip()
        if not target_text:
            raise HTTPException(status_code=422, detail="Field 'transcript' (or 'text') is required.")
        if calibration not in CALIBRATION_PROFILES:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid calibration '{calibration}'. Choose one of: {list(CALIBRATION_PROFILES.keys())}",
            )

        raw_bytes = await file.read()
        if len(raw_bytes) > _MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="Audio file exceeds 25 MB limit.")

        assert state.semaphore is not None
        async with state.semaphore:
            try:
                return await asyncio.to_thread(
                    _run_scoring_sync,
                    raw_bytes=raw_bytes,
                    filename=file.filename or "audio.wav",
                    transcript=target_text,
                    use_vad=use_vad,
                    calibration=calibration,
                    vad_threshold=vad_threshold,
                    vad_pad_ms=vad_pad_ms,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("Inference error on /check")
                raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    return app


app = create_app()
