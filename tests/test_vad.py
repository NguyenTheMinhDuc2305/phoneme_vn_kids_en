"""Unit test for Silero VAD ONNX trimming."""

from pathlib import Path

import numpy as np

from phoneme_vn_kids.audio import TARGET_SR
from phoneme_vn_kids.vad import load_default_vad


def test_silero_vad_trims_leading_trailing_silence() -> None:
    models_dir = Path(__file__).resolve().parents[1] / "models"
    vad = load_default_vad(models_dir, num_threads=1)
    if vad is None:
        return  # Skip if silero_vad.onnx not downloaded yet

    # Load a real Educa WAV clip if cached, else skip
    wav_dir = Path(__file__).resolve().parents[1] / "data" / "educa_vn_kids" / "wavs"
    wavs = sorted(wav_dir.glob("*.wav"))
    if not wavs:
        return

    from phoneme_vn_kids.audio import load_audio_16k

    wav, orig_dur = load_audio_16k(wavs[0])
    # Pad extra 1.5s pure silence at start and end
    pad = np.zeros(int(1.5 * TARGET_SR), dtype=np.float32)
    padded = np.concatenate([pad, wav, pad])
    res = vad.trim_audio(padded, threshold=0.35, pad_ms=200.0)
    assert res.trimmed_sec < len(padded) / TARGET_SR - 2.0
    assert res.leading_trimmed_sec >= 1.0
    assert res.trailing_trimmed_sec >= 1.0

    # Internal long silence compression (insert 2.0s silence between two copies of clip)
    gap = np.zeros(int(2.0 * TARGET_SR), dtype=np.float32)
    with_gap = np.concatenate([wav, gap, wav])
    res_c = vad.trim_audio(with_gap, threshold=0.35, pad_ms=200.0, max_internal_silence_ms=800.0)
    assert res_c.trimmed_sec < len(with_gap) / TARGET_SR - 1.2
