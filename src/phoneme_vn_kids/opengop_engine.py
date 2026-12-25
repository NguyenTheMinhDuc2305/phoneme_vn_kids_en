"""Pure-NumPy + ONNX Runtime CPU engine for OpenGOP (Selective INT8 Encoder + Mini-GOPT Scorer).

Implements the exact Apache-2.0 `opengop_v1` runtime contract:
  1. RMS normalization (-20 dBFS) + zero-mean unit-variance normalization
  2. Unified CTC + SUPERB Selective INT8 ONNX encoder (`encoder_ctc_superb_int8.onnx`)
  3. Exact CTC Viterbi forced alignment + Alignment-Free CTC Forward-Backward GOP (`gop_af`)
  4. 52-dim phoneme acoustic/prosodic/position/stress features + mean-pooled SUPERB embeddings
  5. Pre-LN Transformer `mini_gopt_scorer.onnx` multi-granularity scorer (phoneme/word/utterance)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from phoneme_vn_kids.alignment import ctc_viterbi_align, log_softmax
from phoneme_vn_kids.engines import (
    BasePhonemeEngine,
    PhonemeScoreItem,
    UtteranceScoreResult,
    WordScoreItem,
    _make_cpu_session,
)
from phoneme_vn_kids.g2p import arpabet_to_ipa, strip_stress
from phoneme_vn_kids.registry import ModelSpec

BLANK_ID = 0
SIL_ID = 1
UNK_ID = 2
PHONE_OFFSET = 3
VOCAB_SIZE = 42
NEG_INF = -1e30

PHONES_39 = [
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P",
    "R", "S", "SH", "T", "TH", "UH", "UW",
    "V", "W", "Y", "Z", "ZH",
]
PHONE_TO_ID: Dict[str, int] = {p: PHONE_OFFSET + i for i, p in enumerate(PHONES_39)}
PHONE_ALIASES: Dict[str, str] = {
    "AX": "AH", "AXR": "ER", "IX": "IH", "UX": "UW",
    "EL": "L", "EM": "M", "EN": "N", "DX": "D", "NX": "N",
    "Q": "T", "WH": "W", "H": "HH",
}


def _parse_phone_and_stress(raw_phone: str) -> Tuple[str, int, int]:
    """Return (base_phone, stress_level, token_id)."""
    p = raw_phone.strip().upper()
    stress = -1
    if p and p[-1] in ("0", "1", "2"):
        stress = int(p[-1])
        base = p[:-1]
    else:
        base = p
    base = PHONE_ALIASES.get(base, base)
    tid = PHONE_TO_ID.get(base, UNK_ID)
    return base, stress, tid


def _rms_and_z_normalize(wav: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (rms_normalized_wav, z_normalized_wav) matching OpenGOP preprocessing."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size == 0:
        return x, x
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    if rms < 1e-4:
        rms_wav = np.clip(x, -0.99, 0.99).astype(np.float32)
    else:
        target_rms = 10.0 ** (-20.0 / 20.0)
        max_gain = 10.0 ** (24.0 / 20.0)
        gain = min(target_rms / rms, max_gain, 0.99 / max(peak, 1e-7))
        rms_wav = np.clip(x * gain, -0.99, 0.99).astype(np.float32)

    mean = float(np.mean(rms_wav))
    std = float(np.sqrt(np.mean((rms_wav - mean) ** 2) + 1e-7))
    z_wav = ((rms_wav - mean) / std).astype(np.float32)
    return rms_wav, z_wav


def _extract_energy_f0(
    rms_wav: np.ndarray,
    num_frames: int,
    sr: int = 16000,
    frame_ms: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast frame-level energy (dB) and autocorrelation F0 (Hz) aligned to encoder frames."""
    hop = max(1, int(round(sr * frame_ms / 1000.0)))
    win_len = hop * 2
    energy_db = np.full(num_frames, -60.0, dtype=np.float32)
    f0_hz = np.zeros(num_frames, dtype=np.float32)
    voiced = np.zeros(num_frames, dtype=np.float32)

    if num_frames == 0 or rms_wav.size == 0:
        return energy_db, f0_hz, voiced

    min_lag = max(1, sr // 450)
    max_lag = min(win_len - 1, sr // 75)
    hann = np.hanning(win_len).astype(np.float32) if win_len > 1 else np.ones(1, dtype=np.float32)
    pad_left = win_len // 2
    padded = np.zeros(pad_left + len(rms_wav) + win_len, dtype=np.float32)
    padded[pad_left : pad_left + len(rms_wav)] = rms_wav

    # Vectorized framing
    starts = np.arange(num_frames) * hop
    valid_n = int(np.sum(starts + win_len <= len(padded)))
    if valid_n <= 0:
        return energy_db, f0_hz, voiced

    idx = starts[:valid_n, None] + np.arange(win_len)[None, :]
    frames = padded[idx]  # [valid_n, win_len]
    rms_vals = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    energy_db[:valid_n] = np.maximum(-60.0, 20.0 * np.log10(np.maximum(rms_vals, 1e-6)))

    # Autocorrelation via FFT for voiced frames only (much faster than O(L^2) loop in Python)
    nfft = 1 << int(math.ceil(math.log2(2 * win_len)))
    active = np.nonzero(rms_vals >= 0.015)[0]
    if len(active) > 0 and min_lag <= max_lag:
        sub = frames[active]
        sub = (sub - np.mean(sub, axis=1, keepdims=True)) * hann[None, :]
        denom = np.sum(sub * sub, axis=1)
        ok = denom > 1e-9
        if np.any(ok):
            sub_ok = sub[ok]
            den_ok = denom[ok]
            idx_ok = active[ok]
            spec = np.fft.rfft(sub_ok, n=nfft, axis=1)
            ac = np.fft.irfft(spec * np.conj(spec), n=nfft, axis=1)[:, min_lag : max_lag + 1]
            norm_ac = ac / den_ok[:, None]
            best_rel = np.argmax(norm_ac, axis=1)
            best_val = norm_ac[np.arange(len(idx_ok)), best_rel]
            is_v = best_val >= 0.45
            if np.any(is_v):
                v_frames = idx_ok[is_v]
                f0_hz[v_frames] = sr / (min_lag + best_rel[is_v]).astype(np.float32)
                voiced[v_frames] = 1.0

    return energy_db, f0_hz, voiced


def _logaddexp_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = np.maximum(a, b)
    res = m + np.log(np.exp(a - m) + np.exp(b - m))
    return np.where(m <= NEG_INF * 0.5, NEG_INF, res)


def _logsumexp_1d(arr: np.ndarray) -> float:
    m = float(np.max(arr))
    if m <= NEG_INF * 0.5:
        return NEG_INF
    return m + float(np.log(np.sum(np.exp(arr - m))))


def _compute_gop_af(log_probs: np.ndarray, target_ids: Sequence[int], blank_id: int = BLANK_ID) -> np.ndarray:
    """Exact Alignment-Free CTC Forward-Backward GOP (`gop_af = full_LL - deleted_LL`)."""
    T, _ = log_probs.shape
    L = len(target_ids)
    gop_af = np.zeros(L, dtype=np.float64)
    if L == 0 or T == 0:
        return gop_af

    S = 2 * L + 1
    states = np.full(S, blank_id, dtype=np.int32)
    for i, tid in enumerate(target_ids):
        states[2 * i + 1] = tid

    can_skip_fwd = np.zeros(S, dtype=bool)
    can_skip_bwd = np.zeros(S, dtype=bool)
    for s in range(3, S, 2):
        if states[s] != states[s - 2]:
            can_skip_fwd[s] = True
    for s in range(1, S - 2, 2):
        if states[s] != states[s + 2]:
            can_skip_bwd[s] = True

    # Forward alpha [T, S]
    alpha = np.full((T, S), NEG_INF, dtype=np.float64)
    alpha[0, 0] = log_probs[0, states[0]]
    if S > 1:
        alpha[0, 1] = log_probs[0, states[1]]

    for t in range(1, T):
        prev = alpha[t - 1]
        cur = prev.copy()
        cur[1:] = _logaddexp_vec(cur[1:], prev[:-1])
        if S > 2:
            skip_vals = np.full(S, NEG_INF, dtype=np.float64)
            skip_vals[2:] = prev[:-2]
            cur = np.where(can_skip_fwd, _logaddexp_vec(cur, skip_vals), cur)
        alpha[t] = cur + log_probs[t, states]

    full_ll = float(alpha[T - 1, 0]) if S == 1 else float(np.logaddexp(alpha[T - 1, S - 1], alpha[T - 1, S - 2]))
    if full_ll <= NEG_INF * 0.5:
        return gop_af

    if L == 1:
        blank_ll = float(np.sum(log_probs[:, blank_id]))
        if blank_ll > NEG_INF * 0.5:
            gop_af[0] = full_ll - blank_ll
        return gop_af

    # Backward beta [T, S] (includes emission at t)
    beta = np.full((T, S), NEG_INF, dtype=np.float64)
    beta[T - 1, S - 1] = log_probs[T - 1, states[S - 1]]
    beta[T - 1, S - 2] = log_probs[T - 1, states[S - 2]]
    for t in range(T - 2, -1, -1):
        nxt = beta[t + 1]
        cur = nxt.copy()
        cur[:-1] = _logaddexp_vec(cur[:-1], nxt[1:])
        if S > 2:
            skip_vals = np.full(S, NEG_INF, dtype=np.float64)
            skip_vals[:-2] = nxt[2:]
            cur = np.where(can_skip_bwd, _logaddexp_vec(cur, skip_vals), cur)
        beta[t] = cur + log_probs[t, states]

    # Deleted sequence LL for i = 0
    arr0 = np.empty(T, dtype=np.float64)
    arr0[0] = beta[0, 3]
    if T > 1:
        arr0[1:] = alpha[:-1, 0] + beta[1:, 3]
    ll0 = _logsumexp_1d(arr0)
    gop_af[0] = 0.0 if ll0 <= NEG_INF * 0.5 else (full_ll - ll0)

    # Deleted sequence LL for 1 <= i <= L - 2
    if T > 1:
        for i in range(1, L - 1):
            diff_neighbors = target_ids[i - 1] != target_ids[i + 1]
            left = (
                _logaddexp_vec(alpha[:-1, 2 * i], alpha[:-1, 2 * i - 1])
                if diff_neighbors
                else alpha[:-1, 2 * i]
            )
            lli = _logsumexp_1d(left + beta[1:, 2 * i + 3])
            gop_af[i] = 0.0 if lli <= NEG_INF * 0.5 else (full_ll - lli)

    # Deleted sequence LL for i = L - 1
    ll_last = float(np.logaddexp(alpha[T - 1, 2 * L - 3], alpha[T - 1, 2 * L - 2]))
    gop_af[L - 1] = 0.0 if ll_last <= NEG_INF * 0.5 else (full_ll - ll_last)
    return gop_af


class OpenGopOnnxEngine(BasePhonemeEngine):
    """CPU ONNX Runtime engine for OpenGOP DistilHuBERT / HuBERT-Base Selective INT8 + Mini-GOPT."""

    def __init__(self, spec: ModelSpec, model_dir: Path, num_threads: int = 4) -> None:
        self.spec = spec
        self.model_key = spec.key
        self.model_name = spec.display_name
        self.model_dir = Path(model_dir)

        cfg = json.loads((self.model_dir / "model_config.json").read_text(encoding="utf-8"))
        self.frame_ms = float(cfg.get("frame_ms", 20.0))
        self.hidden_dim = int(cfg.get("hidden_dim", 768))

        enc_path = self.model_dir / cfg.get("encoder_onnx", "encoder_ctc_superb_int8.onnx")
        gopt_path = self.model_dir / cfg.get("mini_gopt_onnx", "mini_gopt_scorer.onnx")

        self.model_size_mb = (enc_path.stat().st_size + gopt_path.stat().st_size) / (1024 * 1024)
        self.enc_sess = _make_cpu_session(enc_path, num_threads=num_threads)
        self.gopt_sess = _make_cpu_session(gopt_path, num_threads=num_threads)

    def score_utterance(
        self,
        *,
        wav: np.ndarray,
        duration_sec: float,
        canonical_phones: Sequence[str],
        words: Sequence[str],
        word_phone_counts: Sequence[int],
    ) -> UtteranceScoreResult:
        t_start = time.perf_counter()

        rms_wav, z_wav = _rms_and_z_normalize(wav)

        t_enc0 = time.perf_counter()
        enc_outs = self.enc_sess.run(None, {"input_values": z_wav[None, :]})
        ctc_logits = enc_outs[0][0]     # [T, 42]
        superb_frames = enc_outs[1][0]  # [T, 768]
        encoder_ms = (time.perf_counter() - t_enc0) * 1000.0

        t_aln0 = time.perf_counter()
        T = int(ctc_logits.shape[0])
        D = int(superb_frames.shape[1])
        log_probs = log_softmax(ctc_logits, axis=-1).astype(np.float64)

        parsed = [_parse_phone_and_stress(p) for p in canonical_phones]
        target_ids = [t[2] for t in parsed]
        N = len(target_ids)

        if N == 0 or T == 0:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return UtteranceScoreResult(
                model_key=self.model_key,
                model_name=self.model_name,
                model_size_mb=round(self.model_size_mb, 2),
                audio_sec=duration_sec,
                encoder_ms=encoder_ms,
                align_score_ms=0.0,
                total_ms=total_ms,
                rtf=(total_ms / 1000.0) / max(duration_sec, 1e-6),
                sentence_score_100=0.0,
            )

        spans = ctc_viterbi_align(log_probs, target_ids, blank_id=BLANK_ID)
        gop_af = _compute_gop_af(log_probs, target_ids, blank_id=BLANK_ID)
        energy_db, f0_hz, voiced = _extract_energy_f0(rms_wav, T, sr=16000, frame_ms=self.frame_ms)

        # Build 52-dim phone_features + mean-pooled phone_embeddings + phone_ids
        phone_features = np.zeros((N, 52), dtype=np.float32)
        phone_embeddings = np.zeros((N, D), dtype=np.float32)
        phone_ids = np.array(target_ids, dtype=np.int64)

        probs = np.exp(log_probs)
        non_blank_w = np.clip(1.0 - probs[:, BLANK_ID] - probs[:, SIL_ID], 1e-4, 1.0)
        phone_probs_39 = probs[:, PHONE_OFFSET : PHONE_OFFSET + 39]

        # Word grouping metadata
        word_groups: List[List[int]] = []
        offset = 0
        for cnt in word_phone_counts:
            grp = list(range(offset, min(offset + cnt, N)))
            word_groups.append(grp)
            offset += cnt
        if offset < N:
            word_groups.append(list(range(offset, N)))

        meta_list: List[Dict[str, float | str | bool | int]] = [{} for _ in range(N)]

        for grp in word_groups:
            bt = len(grp)
            for pos_in_word, k in enumerate(grp):
                s, e = spans[k]
                qs = max(0, s - 1) if (e - s <= 1) else s
                qe = min(T, e + 1) if (e - s <= 1) else e
                tid = target_ids[k]
                p39_idx = max(0, min(38, tid - PHONE_OFFSET))

                # Mean-pooled SUPERB frame embedding
                es = max(0, min(T - 1, s))
                ee = max(es + 1, min(T, e))
                phone_embeddings[k] = np.mean(superb_frames[es:ee], axis=0)

                # Weighted average over 39 phones
                w_slice = non_blank_w[qs:qe]
                w_sum = max(float(np.sum(w_slice)), 1e-9)
                avg_p39 = np.sum(phone_probs_39[qs:qe] * w_slice[:, None], axis=0) / w_sum
                log_avg_p39 = np.log(np.clip(avg_p39, 1e-9, 1.0))
                phone_features[k, :39] = log_avg_p39.astype(np.float32)

                max_all = float(np.max(log_avg_p39))
                comp_vec = log_avg_p39.copy()
                comp_vec[p39_idx] = NEG_INF
                best_comp_idx = int(np.argmax(comp_vec))
                max_comp = float(comp_vec[best_comp_idx])

                lpr = float(log_avg_p39[p39_idx] - max_all)
                lpm = float(log_avg_p39[p39_idx] - max_comp)
                canon_prob = float(np.exp(np.max(log_probs[s:e, tid])))
                blank_ratio = float(np.mean(probs[s:e, BLANK_ID] > 0.7)) if e > s else 1.0
                g_af = float(gop_af[k])
                is_deleted = (g_af <= 0.15 and canon_prob < 0.25) or (g_af < -0.5 and canon_prob < 0.45)

                start_ms = round(s * self.frame_ms, 1)
                end_ms = round(e * self.frame_ms, 1)
                dur_ms = max(0.0, end_ms - start_ms)

                pos_code = 3 if bt == 1 else (0 if pos_in_word == 0 else (2 if pos_in_word == bt - 1 else 1))
                stress = parsed[k][1]
                stress_feat = 1.0 if stress == 1 else (0.5 if stress == 2 else 0.0)

                phone_features[k, 39] = float(np.clip(lpr, -15.0, 0.0))
                phone_features[k, 40] = float(np.clip(lpm, -15.0, 15.0))
                phone_features[k, 41] = float(np.clip(g_af, -15.0, 15.0))
                phone_features[k, 42] = canon_prob
                phone_features[k, 43] = blank_ratio
                phone_features[k, 44] = float(math.log1p(dur_ms / 100.0))
                phone_features[k, 45 + pos_code] = 1.0
                phone_features[k, 51] = stress_feat

                # Zero-shot fallback score used in deletion guard
                if is_deleted:
                    zs = max(0.0, min(0.45, 0.35 * math.exp(min(g_af, 0.0))))
                else:
                    zs = max(
                        0.0,
                        min(
                            2.0,
                            2.0
                            * (
                                0.4 * math.exp(0.45 * min(lpr, 0.0))
                                + 0.3 / (1.0 + math.exp(-0.9 * (lpm + 0.5)))
                                + 0.3 / (1.0 + math.exp(-0.65 * (g_af - 0.5)))
                            ),
                        ),
                    )

                meta_list[k] = {
                    "s": s,
                    "e": e,
                    "start_sec": start_ms / 1000.0,
                    "end_sec": end_ms / 1000.0,
                    "lpr": lpr,
                    "gop_af": g_af,
                    "is_deleted": is_deleted,
                    "competing": "<del>" if is_deleted else PHONES_39[best_comp_idx],
                    "zs": zs,
                }

        # Word-relative energy & F0 prosodic features (indices 49, 50)
        for grp in word_groups:
            if not grp:
                continue
            ws = max(0, min(T - 1, int(meta_list[grp[0]]["s"])))
            we = max(ws + 1, min(T, int(meta_list[grp[-1]]["e"])))
            w_energy = float(np.mean(energy_db[ws:we]))
            w_v = f0_hz[ws:we][voiced[ws:we] > 0.5]
            w_f0 = float(np.median(w_v)) if len(w_v) > 0 else 0.0

            for k in grp:
                ps = max(0, min(T - 1, int(meta_list[k]["s"])))
                pe = max(ps + 1, min(T, int(meta_list[k]["e"])))
                de = float(np.mean(energy_db[ps:pe])) - w_energy
                p_v = f0_hz[ps:pe][voiced[ps:pe] > 0.5]
                df0 = 0.0
                if len(p_v) > 0 and w_f0 > 1.0:
                    df0 = 12.0 * math.log2(max(float(np.median(p_v)), 1.0) / w_f0)
                phone_features[k, 49] = float(np.clip(de / 10.0, -3.0, 3.0))
                phone_features[k, 50] = float(np.clip(df0 / 6.0, -3.0, 3.0))

        # Run Mini-GOPT ONNX Scorer
        gopt_outs = self.gopt_sess.run(
            None,
            {
                "phone_features": phone_features[None, :, :],
                "phone_embeddings": phone_embeddings[None, :, :],
                "phone_ids": phone_ids[None, :],
            },
        )
        out_map = {o.name: val for o, val in zip(self.gopt_sess.get_outputs(), gopt_outs)}
        raw_phone_scores = out_map["phone_scores"].reshape(-1)
        utt_scores = out_map["utt_scores"].reshape(-1)

        phoneme_items: List[PhonemeScoreItem] = []
        for k in range(N):
            m = meta_list[k]
            # Use pure supervised Mini-GOPT output for calibrated phoneme score (0..2)
            # instead of harsh UI heuristic clamping (which degrades PCC by ~0.20).
            g = float(np.clip(raw_phone_scores[k], 0.0, 2.0))
            sc100 = round(g * 50.0, 2)
            base_ph = parsed[k][0]
            heard = str(m["competing"]) if (g < 1.35 or bool(m["is_deleted"])) else base_ph
            phoneme_items.append(
                PhonemeScoreItem(
                    index=k,
                    canonical_phone=canonical_phones[k],
                    ipa=arpabet_to_ipa(base_ph),
                    start_sec=round(float(m["start_sec"]), 3),
                    end_sec=round(float(m["end_sec"]), 3),
                    primary_score=round(g, 4),
                    score_0_100=sc100,
                    gop_raw=round(float(m["lpr"]), 4),
                    predicted_phone=heard,
                    is_mispronounced=(g < 1.35 or bool(m["is_deleted"])),
                )
            )

        # Word scores using OpenGOP's 0.75*mean + 0.25*min aggregation (on 0..100 scale)
        word_items: List[WordScoreItem] = []
        for w_text, grp in zip(words, word_groups):
            if not grp:
                continue
            vals = [phoneme_items[k].primary_score for k in grp]
            w_sc10 = float(np.clip((0.75 * float(np.mean(vals)) + 0.25 * float(np.min(vals))) * 5.0, 0.0, 10.0))
            word_items.append(
                WordScoreItem(
                    word=w_text,
                    phones=[phoneme_items[k].canonical_phone for k in grp],
                    score_100=round(w_sc10 * 10.0, 2),
                )
            )

        utt_acc = float(np.clip(utt_scores[0], 0.0, 10.0)) if len(utt_scores) > 0 else 0.0
        utt_flu = float(np.clip(utt_scores[1], 0.0, 10.0)) if len(utt_scores) > 1 else 0.0
        utt_pro = float(np.clip(utt_scores[2], 0.0, 10.0)) if len(utt_scores) > 2 else 0.0
        utt_tot = float(np.clip(utt_scores[3], 0.0, 10.0)) if len(utt_scores) > 3 else utt_acc

        align_score_ms = (time.perf_counter() - t_aln0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0
        rtf = (total_ms / 1000.0) / max(duration_sec, 1e-6)

        return UtteranceScoreResult(
            model_key=self.model_key,
            model_name=self.model_name,
            model_size_mb=round(self.model_size_mb, 2),
            audio_sec=duration_sec,
            encoder_ms=encoder_ms,
            align_score_ms=align_score_ms,
            total_ms=total_ms,
            rtf=rtf,
            sentence_score_100=round(utt_acc * 10.0, 2),
            phoneme_results=phoneme_items,
            word_results=word_items,
            extra_utterance_scores={
                "accuracy_10": round(utt_acc, 3),
                "fluency_10": round(utt_flu, 3),
                "prosody_10": round(utt_pro, 3),
                "total_10": round(utt_tot, 3),
            },
        )
