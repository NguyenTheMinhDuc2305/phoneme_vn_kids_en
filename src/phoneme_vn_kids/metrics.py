"""Evaluation metrics for phoneme/word/sentence pronunciation assessment and CPU profiling."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr


def safe_pearson(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    val, _ = pearsonr(a, b)
    return float(val) if np.isfinite(val) else 0.0


def safe_spearman(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    val, _ = spearmanr(a, b)
    return float(val) if np.isfinite(val) else 0.0


def roc_auc_binary(y_true_error: Sequence[int], error_scores: Sequence[float]) -> float:
    """Pure-NumPy ROC-AUC via Mann-Whitney U statistic (1 = mispronounced, 0 = accurate)."""
    y = np.asarray(y_true_error, dtype=np.int32)
    s = np.asarray(error_scores, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average ranks
    sorted_s = s[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[pos]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def best_f1_binary(y_true_error: Sequence[int], error_scores: Sequence[float]) -> Tuple[float, float]:
    """Compute best F1 score and threshold for mispronunciation detection over 100 quantiles."""
    y = np.asarray(y_true_error, dtype=np.int32)
    s = np.asarray(error_scores, dtype=np.float64)
    if np.sum(y == 1) == 0 or np.sum(y == 0) == 0:
        return 0.0, 0.0
    thresholds = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97)))
    best_f1 = 0.0
    best_thr = 0.0
    for thr in thresholds:
        pred = s >= thr
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum((~pred) & (y == 1)))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return float(best_f1), best_thr


def compute_pronunciation_metrics(
    human_phone_scores: Sequence[float],
    pred_phone_scores: Sequence[float],
    is_child_phone_flags: Sequence[bool],
    human_word_scores: Sequence[float],
    pred_word_scores: Sequence[float],
    human_sent_scores: Sequence[float],
    pred_sent_scores: Sequence[float],
) -> Dict[str, float]:
    """Compute full multi-granularity correlation & mispronunciation detection metrics."""
    hp = np.asarray(human_phone_scores, dtype=np.float64)
    pp = np.asarray(pred_phone_scores, dtype=np.float64)
    child_mask = np.asarray(is_child_phone_flags, dtype=bool)

    # Mispronunciation binary target: human score <= 1.0 (on Speechocean762 0..2 scale)
    y_err = (hp <= 1.0).astype(np.int32)
    err_signal = -pp  # Lower predicted pronunciation score -> higher error likelihood

    auc = roc_auc_binary(y_err, err_signal)
    f1, _ = best_f1_binary(y_err, err_signal)

    # Linear-calibrated MSE on 0..2 scale (fair comparison across GOP log-scale & GOPT 0..2 scale)
    if len(hp) > 3 and np.std(pp) > 1e-12:
        slope, intercept = np.polyfit(pp, hp, 1)
        pp_cal = np.clip(slope * pp + intercept, 0.0, 2.0)
        mse_cal = float(np.mean((hp - pp_cal) ** 2))
    else:
        mse_cal = float(np.mean((hp - pp) ** 2)) if len(hp) else 0.0

    child_pcc = safe_pearson(hp[child_mask], pp[child_mask]) if np.any(child_mask) else 0.0
    adult_pcc = safe_pearson(hp[~child_mask], pp[~child_mask]) if np.any(~child_mask) else 0.0

    return {
        "phone_pcc": round(safe_pearson(hp, pp), 4),
        "phone_spearman": round(safe_spearman(hp, pp), 4),
        "phone_pcc_children": round(child_pcc, 4),
        "phone_pcc_adults": round(adult_pcc, 4),
        "phone_mse_cal": round(mse_cal, 4),
        "mispron_auc": round(auc, 4),
        "mispron_f1": round(f1, 4),
        "word_pcc": round(safe_pearson(human_word_scores, pred_word_scores), 4),
        "sentence_pcc": round(safe_pearson(human_sent_scores, pred_sent_scores), 4),
        "num_phones": int(len(hp)),
        "num_words": int(len(human_word_scores)),
        "num_sentences": int(len(human_sent_scores)),
    }
