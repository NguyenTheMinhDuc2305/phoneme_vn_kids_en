"""Unit tests for monotonic calibration post-processing and 41-US-IPA JSON output."""

from __future__ import annotations

from phoneme_vn_kids.engines import PhonemeScoreItem, UtteranceScoreResult, WordScoreItem
from phoneme_vn_kids.postprocess import (
    GENTLE_KIDS_CALIBRATION,
    VER1_VN_KIDS_CALIBRATION,
    postprocess_utterance_result,
    score_to_stars,
)


def test_calibration_strictly_monotonic():
    xs = [0, 5, 10, 20, 35, 50, 65, 80, 100]
    ys_v1 = [VER1_VN_KIDS_CALIBRATION.calibrate_phone(x) for x in xs]
    ys_g = [GENTLE_KIDS_CALIBRATION.calibrate_phone(x) for x in xs]
    assert all(ys_v1[i] < ys_v1[i + 1] for i in range(len(ys_v1) - 1))
    assert all(ys_g[i] < ys_g[i + 1] for i in range(len(ys_g) - 1))
    # Good phone (~55 raw on Ver1) becomes green (>=75), weak phone (~3 raw) stays red (<55)
    assert VER1_VN_KIDS_CALIBRATION.calibrate_phone(55.0) >= 80.0
    assert VER1_VN_KIDS_CALIBRATION.calibrate_phone(3.0) < 40.0


def test_postprocess_utterance_3level_ipa41_and_stars():
    res = UtteranceScoreResult(
        model_key="vn_kids_hubert_gopt_v1",
        model_name="VN-Kids v1",
        model_size_mb=118.2,
        audio_sec=2.0,
        encoder_ms=150.0,
        align_score_ms=20.0,
        total_ms=170.0,
        rtf=0.085,
        sentence_score_100=72.0,
        phoneme_results=[
            PhonemeScoreItem(0, "DH", "ð", 0.1, 0.2, 0.04, 2.0, -3.0, "D", True),
            PhonemeScoreItem(1, "EH1", "ɛ", 0.2, 0.4, 1.10, 55.0, -0.5, "EH", False),
            PhonemeScoreItem(2, "ER0", "ər", 0.4, 0.6, 1.25, 62.5, -0.3, "ER", False),
        ],
        word_results=[
            WordScoreItem("there", ["DH", "EH1", "ER0"], 35.0),
        ],
    )
    out = postprocess_utterance_result(res, profile=VER1_VN_KIDS_CALIBRATION)
    assert out["ipa_standard"] == "US-IPA-41"
    assert len(out["words"]) == 1
    w = out["words"][0]
    assert w["ipa"] == "ðɛər"
    ph = w["phonemes"]
    assert ph[0]["level"] == "red" and ph[0]["heard_ipa"] == "d"
    assert ph[1]["level"] == "green"
    assert ph[2]["level"] == "green" and ph[2]["ipa"] == "ər"
    assert out["score_origin_100"] == 72.0
    assert out["star"] == score_to_stars(out["total_score_100"])
