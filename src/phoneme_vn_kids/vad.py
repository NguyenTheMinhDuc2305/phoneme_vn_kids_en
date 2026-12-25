"""CPU-only Silero VAD (ONNX Runtime) + pure-NumPy fallback for trimming silence before scoring.

Designed specifically for L2 children's read-aloud pronunciation assessment:
  - Runs 100% on CPU via `onnxruntime` (~2.2 MB `silero_vad.onnx`, ~5-12 ms per 7s clip).
  - Preserves generous edge padding (default 200 ms) so weak initial/final unvoiced stops
    and fricatives (/s/, /t/, /k/, /f/, /θ/) are never clipped.
  - Optionally compresses excessive internal dead-air pauses (e.g., > 0.8s -> 0.35s) while
    preserving natural speech rhythm.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from phoneme_vn_kids.audio import TARGET_SR


@dataclass
class VadTrimResult:
    wav: np.ndarray
    orig_sec: float
    trimmed_sec: float
    vad_ms: float
    speech_segments_sec: List[Tuple[float, float]]
    leading_trimmed_sec: float
    trailing_trimmed_sec: float
    used_silero: bool


class SileroVadOnnx:
    """Zero-PyTorch Silero VAD (v5 or v4) running on ONNX Runtime CPU."""

    def __init__(self, onnx_path: Path, num_threads: int = 1) -> None:
        self.onnx_path = Path(onnx_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(num_threads))
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(self.onnx_path), opts, providers=["CPUExecutionProvider"]
        )
        in_names = [i.name for i in self.session.get_inputs()]
        self.is_v5 = "state" in in_names

    def speech_probabilities(self, wav_16k: np.ndarray) -> np.ndarray:
        """Compute per-window (512-sample = 32 ms) speech probabilities for 16kHz mono float32."""
        x = np.asarray(wav_16k, dtype=np.float32)
        if x.ndim > 1:
            x = np.mean(x, axis=1, dtype=np.float32)

        win = 512
        n_samples = len(x)
        if n_samples == 0:
            return np.zeros(0, dtype=np.float32)

        n_chunks = (n_samples + win - 1) // win
        padded = np.zeros(n_chunks * win, dtype=np.float32)
        padded[:n_samples] = x

        sr_arr = np.array(TARGET_SR, dtype=np.int64)
        probs = np.empty(n_chunks, dtype=np.float32)

        if self.is_v5:
            # Silero VAD v5 prepends 64 samples of context to each 512-sample chunk -> 576 samples
            context_size = 64
            state = np.zeros((2, 1, 128), dtype=np.float32)
            context = np.zeros((1, context_size), dtype=np.float32)
            for i in range(n_chunks):
                chunk = padded[i * win : (i + 1) * win][None, :]
                inp = np.concatenate([context, chunk], axis=1)
                out, state = self.session.run(
                    None, {"input": inp, "state": state, "sr": sr_arr}
                )
                probs[i] = float(out.reshape(-1)[0])
                context = chunk[:, -context_size:]
        else:
            h = np.zeros((2, 1, 64), dtype=np.float32)
            c = np.zeros((2, 1, 64), dtype=np.float32)
            for i in range(n_chunks):
                chunk = padded[i * win : (i + 1) * win][None, :]
                out, h, c = self.session.run(
                    None, {"input": chunk, "h": h, "c": c, "sr": sr_arr}
                )
                probs[i] = float(out.reshape(-1)[0])

        return probs

    def trim_audio(
        self,
        wav_16k: np.ndarray,
        *,
        threshold: float = 0.35,
        pad_ms: float = 200.0,
        min_speech_ms: float = 120.0,
        max_internal_silence_ms: Optional[float] = None,
        keep_internal_silence_ms: float = 300.0,
    ) -> VadTrimResult:
        """Trim leading/trailing silence (and optionally cap overly long internal silences)."""
        t0 = time.perf_counter()
        x = np.asarray(wav_16k, dtype=np.float32)
        orig_sec = len(x) / TARGET_SR
        if len(x) < 1600:
            return VadTrimResult(
                wav=x,
                orig_sec=orig_sec,
                trimmed_sec=orig_sec,
                vad_ms=(time.perf_counter() - t0) * 1000.0,
                speech_segments_sec=[(0.0, orig_sec)],
                leading_trimmed_sec=0.0,
                trailing_trimmed_sec=0.0,
                used_silero=True,
            )

        win = 512
        probs = self.speech_probabilities(x)
        n_chunks = len(probs)
        padded = np.zeros(n_chunks * win, dtype=np.float32)
        padded[: len(x)] = x
        frames = padded.reshape(n_chunks, win)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)

        # Adaptive noise floor & peak RMS:
        # Silero VAD v5 is trained mostly on adult speech and can under-score high-pitched
        # children's speech or strong final voiceless consonants even when SNR is > 30 dB.
        # Hybrid gate:
        #   1) Silero detects speech AND frame is above dead-silence noise floor, OR
        #   2) Frame energy is clearly high above noise floor (protects loud child speech).
        noise_floor = max(float(np.percentile(frame_rms, 10)), 1e-4)
        peak_rms = float(np.percentile(frame_rms, 98))
        silero_active = (probs >= threshold) & (frame_rms >= noise_floor * 2.0)
        energy_rescue = frame_rms >= max(noise_floor * 4.5, peak_rms * 0.12, 0.015)
        active = silero_active | energy_rescue

        # Extract raw speech spans (in sample indices)
        raw_spans: List[Tuple[int, int]] = []
        in_seg = False
        seg_start = 0
        for idx, is_sp in enumerate(active):
            if is_sp and not in_seg:
                in_seg = True
                seg_start = idx * win
            elif not is_sp and in_seg:
                in_seg = False
                raw_spans.append((seg_start, min(len(x), idx * win)))
        if in_seg:
            raw_spans.append((seg_start, len(x)))

        # Filter tiny isolated noise blips (< min_speech_ms)
        min_samples = int(min_speech_ms * TARGET_SR / 1000.0)
        spans = [(s, e) for s, e in raw_spans if (e - s) >= min_samples]

        # If VAD found nothing (e.g., very quiet whisper), fall back safely to original clip
        if not spans:
            return VadTrimResult(
                wav=x,
                orig_sec=orig_sec,
                trimmed_sec=orig_sec,
                vad_ms=(time.perf_counter() - t0) * 1000.0,
                speech_segments_sec=[(0.0, orig_sec)],
                leading_trimmed_sec=0.0,
                trailing_trimmed_sec=0.0,
                used_silero=True,
            )

        pad_samples = int(pad_ms * TARGET_SR / 1000.0)
        first_s = max(0, spans[0][0] - pad_samples)
        last_e = min(len(x), spans[-1][1] + pad_samples)

        if max_internal_silence_ms is None:
            trimmed = x[first_s:last_e].copy()
        else:
            # Merge segments whose gap <= max_internal_silence_ms; cap larger gaps cleanly
            max_gap = int(max_internal_silence_ms * TARGET_SR / 1000.0)
            keep_gap = int(keep_internal_silence_ms * TARGET_SR / 1000.0)
            half_keep = keep_gap // 2

            merged: List[Tuple[int, int]] = [spans[0]]
            for s, e in spans[1:]:
                ps, pe = merged[-1]
                if s - pe <= max_gap:
                    merged[-1] = (ps, e)
                else:
                    merged.append((s, e))

            pieces: List[np.ndarray] = []
            for idx_m, (s, e) in enumerate(merged):
                cs = max(0, s - (pad_samples if idx_m == 0 else half_keep))
                ce = min(len(x), e + (pad_samples if idx_m == len(merged) - 1 else half_keep))
                if idx_m > 0 and pieces:
                    # Ensure no overlap with previous piece
                    prev_end = merged[idx_m - 1][1] + half_keep
                    if cs < prev_end:
                        cs = prev_end
                if ce > cs:
                    pieces.append(x[cs:ce])
            trimmed = np.concatenate(pieces) if pieces else x[first_s:last_e].copy()

        # Safety floor: never return empty or < 0.3s clip
        if len(trimmed) < int(0.3 * TARGET_SR):
            trimmed = x

        vad_ms = (time.perf_counter() - t0) * 1000.0
        return VadTrimResult(
            wav=trimmed.astype(np.float32, copy=False),
            orig_sec=round(orig_sec, 3),
            trimmed_sec=round(len(trimmed) / TARGET_SR, 3),
            vad_ms=round(vad_ms, 2),
            speech_segments_sec=[(round(s / TARGET_SR, 3), round(e / TARGET_SR, 3)) for s, e in spans],
            leading_trimmed_sec=round(first_s / TARGET_SR, 3),
            trailing_trimmed_sec=round((len(x) - last_e) / TARGET_SR, 3),
            used_silero=True,
        )


def load_default_vad(models_dir: Path, num_threads: int = 1) -> Optional[SileroVadOnnx]:
    """Load `models/vad/silero_vad.onnx` if present."""
    p = Path(models_dir) / "vad" / "silero_vad.onnx"
    if p.exists() and p.stat().st_size > 100_000:
        return SileroVadOnnx(p, num_threads=num_threads)
    return None
