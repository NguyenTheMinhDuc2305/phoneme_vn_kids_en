"""Unit tests for G2P, CTC Viterbi forced alignment, GOP scoring, and metrics."""

import numpy as np

from phoneme_vn_kids.alignment import ctc_viterbi_align, log_softmax, score_aligned_phonemes_ctc_gop
from phoneme_vn_kids.g2p import arpabet_to_ipa, map_arpabet_to_vocab_id, text_to_word_phones
from phoneme_vn_kids.metrics import compute_pronunciation_metrics


def test_g2p_known_and_oov() -> None:
    pairs = text_to_word_phones("I visit a forest", strip_stress_digits=True)
    words = [w for w, _ in pairs]
    assert words == ["I", "visit", "a", "forest"]
    assert pairs[1][1] == ["V", "IH", "Z", "IH", "T"]
    assert pairs[3][1][-2:] == ["S", "T"]


def test_vocab_mapping_arpabet_and_ipa() -> None:
    arpa_vocab = {"<pad>": 0, "TH": 1, "IH": 2, "NG": 3, "K": 4}
    assert map_arpabet_to_vocab_id("TH", arpa_vocab) == 1
    assert map_arpabet_to_vocab_id("IH1", arpa_vocab) == 2

    ipa_vocab = {"<pad>": 0, "θ": 1, "ɪ": 2, "ŋ": 3, "k": 4}
    assert map_arpabet_to_vocab_id("TH", ipa_vocab) == 1
    assert map_arpabet_to_vocab_id("NG", ipa_vocab) == 3


def test_ctc_align_and_gop_distinguishes_good_vs_bad() -> None:
    # Vocab: 0=blank, 1=TH, 2=T, 3=IH, 4=N
    T, V = 16, 5
    logits = np.full((T, V), -4.0, dtype=np.float32)
    logits[:, 0] = 3.0  # mostly blank
    # Phone 0 (TH=1) mispronounced as T=2 at frames 2..4
    logits[2:5, 0] = -2.0
    logits[2:5, 2] = 5.0
    logits[2:5, 1] = -3.0
    # Phone 1 (IH=3) pronounced well at frames 7..9
    logits[7:10, 0] = -2.0
    logits[7:10, 3] = 5.0
    # Phone 2 (N=4) pronounced well at frames 12..14
    logits[12:15, 0] = -2.0
    logits[12:15, 4] = 5.0

    lp = log_softmax(logits)
    spans = ctc_viterbi_align(lp, [1, 3, 4], blank_id=0)
    assert len(spans) == 3
    assert spans[0][0] < spans[1][0] < spans[2][0]

    id_to_tok = {0: "<pad>", 1: "TH", 2: "T", 3: "IH", 4: "N"}
    scored = score_aligned_phonemes_ctc_gop(
        lp,
        canonical_phones=["TH", "IH", "N"],
        target_ids=[1, 3, 4],
        id_to_token=id_to_tok,
        ipa_lookup=arpabet_to_ipa,
        blank_id=0,
    )
    assert scored[0].is_mispronounced is True
    assert scored[0].predicted_phone == "T"
    assert scored[1].score_0_100 > scored[0].score_0_100 + 40.0
    assert scored[2].score_0_100 > scored[0].score_0_100 + 40.0


def test_metrics_perfect_correlation() -> None:
    m = compute_pronunciation_metrics(
        human_phone_scores=[0.0, 1.0, 2.0, 2.0, 0.5, 2.0],
        pred_phone_scores=[0.1, 0.9, 1.9, 2.0, 0.4, 1.8],
        is_child_phone_flags=[True, True, True, False, False, False],
        human_word_scores=[5.0, 8.0, 10.0],
        pred_word_scores=[50.0, 80.0, 100.0],
        human_sent_scores=[5.0, 8.0, 10.0],
        pred_sent_scores=[50.0, 80.0, 100.0],
    )
    assert m["phone_pcc"] > 0.98
    assert m["mispron_auc"] == 1.0
    assert m["word_pcc"] > 0.99


def test_opengop_alignment_free_gop_and_prosody() -> None:
    from phoneme_vn_kids.opengop_engine import (
        BLANK_ID,
        PHONE_TO_ID,
        VOCAB_SIZE,
        _compute_gop_af,
        _extract_energy_f0,
    )

    T = 20
    logits = np.full((T, VOCAB_SIZE), -4.0, dtype=np.float32)
    logits[:, BLANK_ID] = 3.0
    p_th = PHONE_TO_ID["TH"]
    p_ih = PHONE_TO_ID["IH"]
    p_n = PHONE_TO_ID["N"]
    # Emit IH and N cleanly, omit TH
    logits[8:11, BLANK_ID] = -2.0
    logits[8:11, p_ih] = 5.0
    logits[14:17, BLANK_ID] = -2.0
    logits[14:17, p_n] = 5.0

    lp = log_softmax(logits).astype(np.float64)
    gop_af = _compute_gop_af(lp, [p_th, p_ih, p_n], blank_id=BLANK_ID)
    assert gop_af[0] < 0.0
    assert gop_af[1] > gop_af[0] + 5.0
    assert gop_af[2] > gop_af[0] + 5.0

    # Synthetic 220 Hz voiced sine wave -> F0 detector should recover ~220 Hz
    t = np.linspace(0.0, 0.5, 8000, endpoint=False, dtype=np.float32)
    wav = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
    energy_db, f0_hz, voiced = _extract_energy_f0(wav, num_frames=25)
    assert np.any(voiced > 0.5)
    med_f0 = float(np.median(f0_hz[voiced > 0.5]))
    assert 200.0 <= med_f0 <= 240.0
