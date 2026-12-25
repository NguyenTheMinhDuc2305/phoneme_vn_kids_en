"""5-layer audio & alignment quality cleaner for Educa VN-Kids pronunciation training data."""

from __future__ import annotations

import hashlib
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import requests
import soundfile as sf

from phoneme_vn_kids.audio import TARGET_SR
from phoneme_vn_kids.engines import BasePhonemeEngine
from phoneme_vn_kids.vad import SileroVadOnnx


def compute_audio_sha256(wav: np.ndarray) -> str:
    """Stable SHA-256 fingerprint of quantized 16-bit PCM waveform for exact-duplicate audio detection."""
    pcm16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")
    return hashlib.sha256(pcm16.tobytes()).hexdigest()[:24]


@dataclass(frozen=True)
class CleaningThresholds:
    min_trimmed_sec: float = 0.7
    max_trimmed_sec: float = 10.0
    min_phones_per_sec: float = 2.2       # Rejects repeated-attempt / parent-prompt long clips
    max_phones_per_sec: float = 16.0      # Rejects severely truncated clips
    min_speech_ratio: float = 0.40        # Rejects clips dominated by dead air
    max_vad_segments: int = 6             # After merging gaps <= 0.35s
    min_mean_db: float = -35.0
    min_peak_db: float = -20.0
    max_clip_ratio: float = 0.02          # Max 2% clipped samples
    min_snr_db: float = 8.0
    vad_threshold: float = 0.35
    vad_pad_ms: float = 200.0
    # Layer 4: Soft CTC alignment health gate (keeps mispronounced English, rejects Vietnamese/wrong sentence)
    min_ctc_match_ratio: float = 0.35     # Fraction of canonical phones with reasonable GOP (> -4.5)
    min_ctc_mean_gop: float = -6.5


@dataclass
class CleanedClipResult:
    kept: bool
    status: str                           # "clean_kept" | "failed_http" | "failed_decode" | "rejected_*"
    reject_reason: str
    orig_sec: float = 0.0
    trimmed_sec: float = 0.0
    speech_ratio: float = 0.0
    n_vad_segs: int = 0
    phones_per_sec: float = 0.0
    mean_db: float = -60.0
    peak_db: float = -60.0
    snr_db: float = 0.0
    clip_ratio: float = 0.0
    ctc_match_ratio: float = 0.0
    ctc_mean_gop: float = -10.0
    clean_wav: Optional[np.ndarray] = None


def _merge_close_segments(
    segments: List[Tuple[float, float]],
    merge_gap_sec: float = 0.35,
) -> List[Tuple[float, float]]:
    if not segments:
        return []
    merged: List[Tuple[float, float]] = [segments[0]]
    for s, e in segments[1:]:
        ps, pe = merged[-1]
        if s - pe <= merge_gap_sec:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def estimate_snr_db(wav: np.ndarray, speech_segments_sec: List[Tuple[float, float]], sr: int = TARGET_SR) -> float:
    """Estimate SNR (dB) comparing speech-segment RMS vs non-speech noise floor RMS."""
    if len(wav) < 1600:
        return 0.0
    mask = np.zeros(len(wav), dtype=bool)
    for s, e in speech_segments_sec:
        i0 = max(0, int(s * sr))
        i1 = min(len(wav), int(e * sr))
        mask[i0:i1] = True

    sp = wav[mask]
    ns = wav[~mask]
    if len(sp) < 320:
        return 0.0
    sp_rms = float(np.sqrt(np.mean(sp * sp) + 1e-12))

    if len(ns) >= 320:
        ns_rms = float(np.sqrt(np.mean(ns * ns) + 1e-12))
    else:
        # Fallback: 10th percentile 32ms frame RMS as noise floor estimate
        win = 512
        n_fr = len(wav) // win
        if n_fr < 4:
            return 15.0
        fr = wav[: n_fr * win].reshape(n_fr, win)
        fr_rms = np.sqrt(np.mean(fr * fr, axis=1) + 1e-12)
        ns_rms = max(float(np.percentile(fr_rms, 10)), 1e-5)

    return float(20.0 * math.log10(max(sp_rms, 1e-6) / max(ns_rms, 1e-6)))


def download_and_decode_16k(url: str, timeout: int = 25) -> Tuple[Optional[np.ndarray], str]:
    """Download media URL (.m4a/.webm/.wav) and decode to 16kHz mono float32 via ffmpeg."""
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code != 200 or len(resp.content) < 800:
            return None, f"http_{resp.status_code}"
    except Exception as e:
        return None, f"http_err:{type(e).__name__}"

    suffix = ".webm" if ".webm" in url.lower() else ".m4a"
    tmp_in = None
    tmp_out = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f_in:
            f_in.write(resp.content)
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
        if proc.returncode != 0 or not tmp_out.exists() or tmp_out.stat().st_size < 1000:
            return None, "ffmpeg_decode_failed"

        wav, sr = sf.read(str(tmp_out), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1, dtype=np.float32)
        if sr != TARGET_SR or len(wav) < 1600:
            return None, "invalid_wav"
        return wav.astype(np.float32, copy=False), "ok"
    except Exception as e:
        return None, f"decode_err:{type(e).__name__}"
    finally:
        if tmp_in is not None:
            tmp_in.unlink(missing_ok=True)
        if tmp_out is not None:
            tmp_out.unlink(missing_ok=True)


def clean_and_validate_clip(
    wav: np.ndarray,
    *,
    canonical_phones: List[str],
    words: List[str],
    word_phone_counts: List[int],
    vad: SileroVadOnnx,
    ctc_gate_engine: Optional[BasePhonemeEngine] = None,
    thresholds: CleaningThresholds = CleaningThresholds(),
) -> CleanedClipResult:
    """Run Layers 2, 3, and 4 quality gates on a decoded 16kHz mono waveform."""
    orig_sec = round(len(wav) / TARGET_SR, 3)

    # Layer 3a: Hybrid Silero VAD edge trimming
    tr = vad.trim_audio(wav, threshold=thresholds.vad_threshold, pad_ms=thresholds.vad_pad_ms)
    trimmed = tr.wav
    trimmed_sec = tr.trimmed_sec

    merged_segs = _merge_close_segments(tr.speech_segments_sec, merge_gap_sec=0.35)
    n_segs = len(merged_segs)
    speech_dur = sum(e - s for s, e in tr.speech_segments_sec)
    speech_ratio = round(min(1.0, speech_dur / max(trimmed_sec, 1e-3)), 3)

    # Layer 2: Technical acoustic quality metrics
    rms = float(np.sqrt(np.mean(trimmed * trimmed) + 1e-12))
    peak = float(np.max(np.abs(trimmed))) if len(trimmed) else 0.0
    mean_db = round(20.0 * math.log10(max(rms, 1e-6)), 2)
    peak_db = round(20.0 * math.log10(max(peak, 1e-6)), 2)
    clip_ratio = round(float(np.mean(np.abs(trimmed) >= 0.99)), 4)
    snr_db = round(estimate_snr_db(wav, tr.speech_segments_sec, sr=TARGET_SR), 2)

    n_phones = len(canonical_phones)
    pps = round(n_phones / max(trimmed_sec, 1e-3), 3)

    def _reject(status: str, reason: str, ctc_mr: float = 0.0, ctc_mg: float = -10.0) -> CleanedClipResult:
        return CleanedClipResult(
            kept=False,
            status=status,
            reject_reason=reason,
            orig_sec=orig_sec,
            trimmed_sec=trimmed_sec,
            speech_ratio=speech_ratio,
            n_vad_segs=n_segs,
            phones_per_sec=pps,
            mean_db=mean_db,
            peak_db=peak_db,
            snr_db=snr_db,
            clip_ratio=clip_ratio,
            ctc_match_ratio=ctc_mr,
            ctc_mean_gop=ctc_mg,
        )

    # Technical audio checks
    if mean_db < thresholds.min_mean_db or peak_db < thresholds.min_peak_db:
        return _reject("rejected_audio", "too_quiet")
    if clip_ratio > thresholds.max_clip_ratio:
        return _reject("rejected_audio", "heavy_clipping")
    if snr_db < thresholds.min_snr_db:
        return _reject("rejected_audio", "low_snr")

    # VAD & multi-repeat / parent-prompt checks
    if trimmed_sec < thresholds.min_trimmed_sec:
        return _reject("rejected_vad", "too_short")
    if trimmed_sec > thresholds.max_trimmed_sec:
        return _reject("rejected_vad", "too_long_multi_turn")
    if pps < thresholds.min_phones_per_sec:
        return _reject("rejected_vad", "low_phones_per_sec_repeat_or_parent")
    if pps > thresholds.max_phones_per_sec:
        return _reject("rejected_vad", "high_phones_per_sec_truncated")
    if speech_ratio < thresholds.min_speech_ratio:
        return _reject("rejected_vad", "low_speech_ratio")
    if n_segs > thresholds.max_vad_segments:
        return _reject("rejected_vad", "fragmented_many_segments")

    # Layer 4: Soft CTC Alignment Health Gate (rejects wrong sentence / Vietnamese chatter)
    ctc_match_ratio = 1.0
    ctc_mean_gop = 0.0
    if ctc_gate_engine is not None and n_phones > 0:
        res = ctc_gate_engine.score_utterance(
            wav=trimmed,
            duration_sec=trimmed_sec,
            canonical_phones=canonical_phones,
            words=words,
            word_phone_counts=word_phone_counts,
        )
        gops = [p.gop_raw for p in res.phoneme_results]
        if gops:
            ctc_mean_gop = round(float(np.mean(gops)), 3)
            ctc_match_ratio = round(float(np.mean([g > -4.5 for g in gops])), 3)
            if ctc_match_ratio < thresholds.min_ctc_match_ratio or ctc_mean_gop < thresholds.min_ctc_mean_gop:
                return _reject("rejected_content", "ctc_alignment_mismatch", ctc_match_ratio, ctc_mean_gop)

    return CleanedClipResult(
        kept=True,
        status="clean_kept",
        reject_reason="",
        orig_sec=orig_sec,
        trimmed_sec=trimmed_sec,
        speech_ratio=speech_ratio,
        n_vad_segs=n_segs,
        phones_per_sec=pps,
        mean_db=mean_db,
        peak_db=peak_db,
        snr_db=snr_db,
        clip_ratio=clip_ratio,
        ctc_match_ratio=ctc_match_ratio,
        ctc_mean_gop=ctc_mean_gop,
        clean_wav=trimmed,
    )
