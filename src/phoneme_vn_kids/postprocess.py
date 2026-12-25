"""Monotonic kid-friendly post-processing & 41-US-IPA JSON formatter for `phoneme_vn_kids`.

Preserves exact Spearman/AUC ranking from `OpenGopOnnxEngine` while calibrating raw model
phoneme/word/utterance scores onto an intuitive, child-friendly 0-100 scale with:
  - Strict 41-symbol International US-IPA (`ʃ, ŋ, oʊ, ɛ, ʌ/ə, ɜːr/ər`)
  - 3-tier visual feedback status (`green`, `yellow`, `red`)
  - Consistent word & sentence score aggregation + `star` (1..5)
  - Full retention of `score_origin` alongside calibrated `score` for analytics
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from phoneme_vn_kids.engines import UtteranceScoreResult
from phoneme_vn_kids.ipa_standard import arpabet_to_standard_ipa


@dataclass(frozen=True)
class CalibrationProfile:
    """Piecewise-linear strictly monotonic calibration curve on the 0..100 scale."""

    name: str
    # Sorted (raw_score_0_100, calibrated_score_0_100) control points
    phone_anchors: Tuple[Tuple[float, float], ...]
    word_mean_weight: float = 0.80
    word_min_weight: float = 0.20
    utt_model_weight: float = 0.70
    utt_word_weight: float = 0.30
    green_threshold: float = 75.0
    yellow_threshold: float = 55.0

    def calibrate_phone(self, raw_score_100: float) -> float:
        x = float(np.clip(raw_score_100, 0.0, 100.0))
        xs = [p[0] for p in self.phone_anchors]
        ys = [p[1] for p in self.phone_anchors]
        return round(float(np.interp(x, xs, ys)), 2)


# Empirically tuned for Ver 2 (`vn_kids_hubert_gopt_v2`) whose raw output already spans [0..100]
# (GOOD median=94.8, WEAK median=67.4, Utt PCC=0.8327) -> preserve exact raw score with clean 3-tier thresholds.
V2_VN_KIDS_CALIBRATION = CalibrationProfile(
    name="v2_vn_kids_direct",
    phone_anchors=((0.0, 0.0), (100.0, 100.0)),
    word_mean_weight=0.80,
    word_min_weight=0.20,
    utt_model_weight=1.0,
    utt_word_weight=0.0,
    green_threshold=80.0,
    yellow_threshold=65.0,
)

# Empirically fitted to Ver 1 (`vn_kids_hubert_gopt_v1`) on 60 Educa VN-Kids utterances
# where GOOD words spanned p50=55.1..p90=67.2 and WEAK words had p50=3.2.
VER1_VN_KIDS_CALIBRATION = CalibrationProfile(
    name="ver1_vn_kids_piecewise",
    phone_anchors=(
        (0.0, 15.0),
        (10.0, 40.0),
        (35.0, 68.0),
        (65.0, 95.0),
        (100.0, 100.0),
    ),
)

# Gentle kid-friendly curve for Stage-2 v2 models trained with `good_phone_floor`
GENTLE_KIDS_CALIBRATION = CalibrationProfile(
    name="gentle_kids_v2",
    phone_anchors=(
        (0.0, 15.0),
        (30.0, 48.0),
        (65.0, 80.0),
        (88.0, 96.0),
        (100.0, 100.0),
    ),
)

IDENTITY_CALIBRATION = CalibrationProfile(
    name="identity_raw",
    phone_anchors=((0.0, 0.0), (100.0, 100.0)),
    utt_model_weight=1.0,
    utt_word_weight=0.0,
)

CALIBRATION_PROFILES: Dict[str, CalibrationProfile] = {
    "v2": V2_VN_KIDS_CALIBRATION,
    "ver1": VER1_VN_KIDS_CALIBRATION,
    "gentle": GENTLE_KIDS_CALIBRATION,
    "raw": IDENTITY_CALIBRATION,
}


def score_to_level(score_100: float, profile: CalibrationProfile) -> str:
    if score_100 >= profile.green_threshold:
        return "green"
    if score_100 >= profile.yellow_threshold:
        return "yellow"
    return "red"


def score_to_stars(score_100: float) -> int:
    if score_100 >= 90.0:
        return 5
    if score_100 >= 75.0:
        return 4
    if score_100 >= 60.0:
        return 3
    if score_100 >= 40.0:
        return 2
    return 1


def postprocess_utterance_result(
    result: UtteranceScoreResult,
    *,
    profile: CalibrationProfile = VER1_VN_KIDS_CALIBRATION,
) -> Dict[str, Any]:
    """Apply monotonic calibration and return a 3-level (sentence -> word -> phoneme) JSON payload."""
    cal_phones: List[Dict[str, Any]] = []
    for p in result.phoneme_results:
        raw_100 = float(np.clip(p.score_0_100, 0.0, 100.0))
        cal_100 = profile.calibrate_phone(raw_100)
        level = score_to_level(cal_100, profile)
        ipa41 = arpabet_to_standard_ipa(p.canonical_phone)
        heard_ipa = (
            "<del>"
            if p.predicted_phone == "<del>"
            else (ipa41 if level == "green" else arpabet_to_standard_ipa(p.predicted_phone))
        )
        cal_phones.append(
            {
                "index": p.index,
                "arpabet": p.canonical_phone,
                "ipa": ipa41,
                "start_sec": p.start_sec,
                "end_sec": p.end_sec,
                "score_origin": round(raw_100 / 100.0, 4),
                "score_origin_100": round(raw_100, 2),
                "score": round(cal_100 / 100.0, 4),
                "score_100": cal_100,
                "level": level,
                "is_mispronounced": (level == "red"),
                "heard_ipa": heard_ipa,
            }
        )

    # Group calibrated phones into words using result.word_results lengths
    words_out: List[Dict[str, Any]] = []
    offset = 0
    for w in result.word_results:
        cnt = len(w.phones)
        grp = cal_phones[offset : offset + cnt]
        offset += cnt
        if not grp:
            continue
        vals = [ph["score_100"] for ph in grp]
        w_cal = round(
            float(
                np.clip(
                    profile.word_mean_weight * float(np.mean(vals))
                    + profile.word_min_weight * float(np.min(vals)),
                    0.0,
                    100.0,
                )
            ),
            2,
        )
        words_out.append(
            {
                "word": w.word,
                "ipa": "".join(ph["ipa"] for ph in grp),
                "score_origin": round(float(w.score_100) / 100.0, 4),
                "score_origin_100": round(float(w.score_100), 2),
                "score": round(w_cal / 100.0, 4),
                "score_100": w_cal,
                "level": score_to_level(w_cal, profile),
                "phonemes": grp,
            }
        )

    raw_utt_100 = float(np.clip(result.sentence_score_100, 0.0, 100.0))
    mean_word_cal = float(np.mean([w["score_100"] for w in words_out])) if words_out else raw_utt_100
    display_utt_100 = round(
        float(
            np.clip(
                profile.utt_model_weight * raw_utt_100 + profile.utt_word_weight * mean_word_cal,
                0.0,
                100.0,
            )
        ),
        2,
    )

    return {
        "model_key": result.model_key,
        "calibration_profile": profile.name,
        "ipa_standard": "US-IPA-41",
        "latency_ms": round(result.total_ms, 2),
        "rtf": round(result.rtf, 4),
        "score_origin": round(raw_utt_100 / 100.0, 4),
        "score_origin_100": round(raw_utt_100, 2),
        "total_score": round(display_utt_100 / 100.0, 4),
        "total_score_100": display_utt_100,
        "star": score_to_stars(display_utt_100),
        "level": score_to_level(display_utt_100, profile),
        "extra_utterance_scores": result.extra_utterance_scores,
        "words": words_out,
    }
