"""Fast CPU audio loading, resampling to 16kHz mono, and waveform normalization."""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000


def resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Resample 1D float32 audio array to 16kHz using polyphase filtering."""
    wav = np.asarray(audio, dtype=np.float32)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1, dtype=np.float32)
    if sr == TARGET_SR:
        return wav
    g = gcd(int(sr), TARGET_SR)
    up = TARGET_SR // g
    down = int(sr) // g
    return resample_poly(wav, up, down).astype(np.float32)


def load_audio_16k(path: str | Path) -> Tuple[np.ndarray, float]:
    """Load WAV/FLAC/OGG audio file as 16kHz mono float32 waveform and return (wav, duration_sec)."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    wav = resample_to_16k(wav, sr)
    duration_sec = float(len(wav) / TARGET_SR)
    return wav, duration_sec


def normalize_waveform(wav: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Zero-mean, unit-variance normalization used by Wav2Vec2/HuBERT/WavLM encoders."""
    x = np.asarray(wav, dtype=np.float32)
    mean = float(np.mean(x))
    std = float(np.sqrt(np.var(x) + eps))
    return ((x - mean) / std).astype(np.float32)
