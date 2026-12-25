"""Pure-NumPy CTC Viterbi Forced Alignment and GOP (Goodness of Pronunciation) scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class AlignedPhoneme:
    """Result of aligning and scoring a single canonical phoneme."""

    index: int
    canonical_phone: str
    ipa: str
    token_id: int
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    gop_peak: float          # Peak-frame GOP (best for spiky CTC models)
    gop_mean: float          # Mean GOP over aligned non-blank frames
    gop_margin: float        # Margin: log P(canonical) - max_{q != canonical, blank} log P(q)
    score_0_2: float         # Calibrated score on Speechocean762 0..2 scale
    score_0_100: float       # User-facing 0..100 score
    predicted_phone: str     # Top non-blank phone emitted in this span (for MDD diagnosis)
    is_mispronounced: bool


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax in float32."""
    x = logits.astype(np.float32, copy=False)
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True) + 1e-12)
    return shifted - lse


def ctc_viterbi_align(
    log_probs: np.ndarray,
    target_ids: Sequence[int],
    blank_id: int = 0,
) -> List[Tuple[int, int]]:
    """Perform exact Viterbi forced alignment over CTC frame log-probabilities.

    Args:
        log_probs: [T, V] frame-level log-probabilities.
        target_ids: sequence of L target phoneme token IDs (must not contain blank_id).
        blank_id: index of CTC blank token.

    Returns:
        List of L (start_frame, end_frame_exclusive) spans, one per target token.
    """
    T, _ = log_probs.shape
    L = len(target_ids)
    if L == 0 or T == 0:
        return []

    # If audio has fewer frames than target tokens, proportionally distribute spans
    if T <= L:
        spans = []
        for i in range(L):
            s = min(int(i * T / L), T - 1)
            e = min(max(s + 1, int((i + 1) * T / L)), T)
            spans.append((s, e))
        return spans

    # Expanded CTC state sequence: [blank, p0, blank, p1, blank, ..., p_{L-1}, blank]
    S = 2 * L + 1
    states = np.full(S, blank_id, dtype=np.int32)
    for i, tid in enumerate(target_ids):
        states[2 * i + 1] = tid

    neg_inf = -1e30
    dp = np.full((T, S), neg_inf, dtype=np.float64)
    bp = np.zeros((T, S), dtype=np.int32)

    dp[0, 0] = log_probs[0, blank_id]
    dp[0, 1] = log_probs[0, states[1]]

    # Precompute whether skipping intermediate blank (s-2 -> s) is allowed
    can_skip = np.zeros(S, dtype=bool)
    for s in range(3, S, 2):
        if states[s] != states[s - 2]:
            can_skip[s] = True

    state_indices = np.arange(S)
    for t in range(1, T):
        prev = dp[t - 1]
        emit = log_probs[t, states]

        # Candidate 1: stay in same state s
        best_val = prev.copy()
        best_src = state_indices.copy()

        # Candidate 2: move from s-1 -> s
        from_prev = np.full(S, neg_inf, dtype=np.float64)
        from_prev[1:] = prev[:-1]
        better1 = from_prev > best_val
        best_val = np.where(better1, from_prev, best_val)
        best_src = np.where(better1, state_indices - 1, best_src)

        # Candidate 3: skip blank s-2 -> s (only for non-blank with different token)
        from_skip = np.full(S, neg_inf, dtype=np.float64)
        from_skip[2:] = prev[:-2]
        better2 = can_skip & (from_skip > best_val)
        best_val = np.where(better2, from_skip, best_val)
        best_src = np.where(better2, state_indices - 2, best_src)

        dp[t] = best_val + emit
        bp[t] = best_src

    # Backtrack from best final state (last token or trailing blank)
    cur = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    path = np.empty(T, dtype=np.int32)
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = bp[t, cur]

    # Extract per-phoneme frame spans (state index 2*i + 1)
    spans: List[Tuple[int, int]] = []
    for i in range(L):
        st = 2 * i + 1
        frames = np.nonzero(path == st)[0]
        if len(frames) > 0:
            spans.append((int(frames[0]), int(frames[-1]) + 1))
        else:
            # Fallback if Viterbi could not visit state (very rare)
            prev_end = spans[-1][1] if spans else 0
            s = min(prev_end, T - 1)
            spans.append((s, min(s + 1, T)))
    return spans


def score_aligned_phonemes_ctc_gop(
    log_probs: np.ndarray,
    canonical_phones: Sequence[str],
    target_ids: Sequence[int],
    id_to_token: Dict[int, str],
    ipa_lookup,
    blank_id: int = 0,
    ignore_ids: Optional[Sequence[int]] = None,
    frame_shift_sec: float = 0.02,
    gop_floor: float = -8.0,
) -> List[AlignedPhoneme]:
    """Align target phones with CTC Viterbi and compute multi-variant GOP scores.

    Because CTC models emit spiky posteriors (1-3 sharp frames per phoneme surrounded by
    blanks), we expand each phoneme's local evaluation window slightly into neighboring
    blank frames (up to midpoint to adjacent phoneme) to capture peak non-blank evidence
    and compute both peak-frame GOP and mean-frame GOP.
    """
    T, V = log_probs.shape
    spans = ctc_viterbi_align(log_probs, target_ids, blank_id=blank_id)
    if not spans:
        return []

    # Build mask of valid competing phoneme IDs (exclude blank and special pad/unk/word-delim tokens)
    valid_mask = np.ones(V, dtype=bool)
    if 0 <= blank_id < V:
        valid_mask[blank_id] = False
    for iid in (ignore_ids or ()):
        if 0 <= iid < V:
            valid_mask[iid] = False

    valid_ids = np.nonzero(valid_mask)[0]
    if len(valid_ids) == 0:
        valid_ids = np.arange(V)

    probs = np.exp(log_probs)
    non_blank_prob = np.clip(1.0 - probs[:, blank_id], 1e-4, 1.0) if 0 <= blank_id < V else np.ones(T, dtype=np.float32)

    results: List[AlignedPhoneme] = []
    L = len(spans)
    for i, (s, e) in enumerate(spans):
        tid = target_ids[i]
        # Expand 1-frame spans by ±1 without overlapping neighboring spans
        left_bound = spans[i - 1][1] if i > 0 else 0
        right_bound = spans[i + 1][0] if i + 1 < L else T
        ws = max(left_bound, s - 1) if (e - s <= 1) else s
        we = min(right_bound, e + 1) if (e - s <= 1) else e
        if we <= ws:
            ws, we = s, max(s + 1, e)

        seg_lp = log_probs[s:e]  # Strict aligned frames
        w_slice = non_blank_prob[ws:we]
        w_sum = max(float(np.sum(w_slice)), 1e-9)

        # Non-blank-weighted average posterior over valid phonemes in the window
        avg_probs = np.sum(probs[ws:we][:, valid_ids] * w_slice[:, None], axis=0) / w_sum
        log_avg_probs = np.log(np.clip(avg_probs, 1e-9, 1.0))

        # Locate canonical phone inside valid_ids
        pos_arr = np.nonzero(valid_ids == tid)[0]
        if len(pos_arr) > 0:
            c_idx = int(pos_arr[0])
            canon_log_avg = float(log_avg_probs[c_idx])
            max_all = float(np.max(log_avg_probs))
            gop_lpr = canon_log_avg - max_all

            comp_lp = np.delete(log_avg_probs, c_idx)
            gop_margin = float(canon_log_avg - np.max(comp_lp)) if len(comp_lp) > 0 else 0.0
        else:
            gop_lpr = float(np.mean(seg_lp[:, tid] - np.max(seg_lp[:, valid_ids], axis=1)))
            gop_margin = gop_lpr

        # Mean frame-level GOP on strict aligned span + peak canonical probability (catches deletions)
        seg_nonblank_max = np.max(seg_lp[:, valid_ids], axis=1)
        gop_mean = float(np.mean(seg_lp[:, tid] - seg_nonblank_max))
        canon_peak_logp = float(np.max(log_probs[ws:we, tid]))

        # Actual heard phoneme (argmax over non-blank weighted posteriors)
        best_heard_id = int(valid_ids[int(np.argmax(log_avg_probs))])
        predicted_phone = id_to_token.get(best_heard_id, "?")

        # Blended continuous GOP combining LPR (substitution) + peak log-posterior (deletion)
        gop_peak = gop_lpr
        blended_gop = 0.65 * gop_lpr + 0.35 * canon_peak_logp
        norm = float(np.clip((blended_gop - gop_floor) / (0.0 - gop_floor), 0.0, 1.0))
        score_0_2 = round(2.0 * norm, 4)
        score_0_100 = round(100.0 * norm, 2)

        results.append(
            AlignedPhoneme(
                index=i,
                canonical_phone=canonical_phones[i],
                ipa=ipa_lookup(canonical_phones[i]),
                token_id=tid,
                start_frame=s,
                end_frame=e,
                start_sec=round(s * frame_shift_sec, 3),
                end_sec=round(e * frame_shift_sec, 3),
                gop_peak=round(gop_peak, 4),
                gop_mean=round(gop_mean, 4),
                gop_margin=round(gop_margin, 4),
                score_0_2=score_0_2,
                score_0_100=score_0_100,
                predicted_phone=predicted_phone,
                is_mispronounced=(gop_margin < -1.0 or canon_peak_logp < -3.0),
            )
        )
    return results
