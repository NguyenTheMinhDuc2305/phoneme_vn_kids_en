"""Unit tests for audio resampling/normalization and candidate model registry."""

import numpy as np

from phoneme_vn_kids.audio import TARGET_SR, normalize_waveform, resample_to_16k
from phoneme_vn_kids.registry import CANDIDATE_MODELS, get_model_spec


def test_resample_and_normalize() -> None:
    # 1 second of 48kHz stereo sine wave -> 16kHz mono
    t = np.linspace(0.0, 1.0, 48000, endpoint=False, dtype=np.float32)
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)], axis=1)
    mono_16k = resample_to_16k(stereo, 48000)
    assert mono_16k.ndim == 1
    assert abs(len(mono_16k) - TARGET_SR) <= 2

    norm = normalize_waveform(mono_16k)
    assert abs(float(np.mean(norm))) < 1e-4
    assert abs(float(np.std(norm)) - 1.0) < 1e-2


def test_registry_specs_unique() -> None:
    keys = [s.key for s in CANDIDATE_MODELS]
    assert len(keys) == len(set(keys))
    spec = get_model_spec("opengop_distilhubert_int8")
    assert spec.hf_repo_id == "hoangkhaiminh/opengop-distilhubert-int8"
