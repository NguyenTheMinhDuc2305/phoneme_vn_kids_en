"""Unit tests for standard 41-symbol US-IPA, Educa feedback miner, 4-layer deduplication,
SQLite incremental shard registry, 5-layer cleaner, and paired-shard packager."""

from __future__ import annotations

import gzip
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from phoneme_vn_kids.audio import TARGET_SR
from phoneme_vn_kids.data_pipeline.cleaner import (
    CleaningThresholds,
    clean_and_validate_clip,
    compute_audio_sha256,
)
from phoneme_vn_kids.data_pipeline.feedback_miner import mine_educa_feedback
from phoneme_vn_kids.data_pipeline.hf_packager import (
    package_unpacked_to_incremental_shards,
    resolve_hf_token,
)
from phoneme_vn_kids.data_pipeline.mongo_builder import generate_pilot_diagnostics
from phoneme_vn_kids.data_pipeline.registry import (
    CleaningRegistry,
    deterministic_split,
    hash_speaker,
    hash_url,
)
from phoneme_vn_kids.g2p import text_to_word_phones
from phoneme_vn_kids.ipa_standard import (
    STANDARD_US_IPA_41,
    arpabet_to_standard_ipa,
    phones_to_ipa_string,
)
from phoneme_vn_kids.vad import SileroVadOnnx


def test_standard_us_ipa_41_inventory():
    assert len(STANDARD_US_IPA_41) == 41
    assert "ʃ" in STANDARD_US_IPA_41
    assert "ŋ" in STANDARD_US_IPA_41
    assert "oʊ" in STANDARD_US_IPA_41
    assert "ɛ" in STANDARD_US_IPA_41
    assert "∫" not in STANDARD_US_IPA_41
    assert "η" not in STANDARD_US_IPA_41
    assert arpabet_to_standard_ipa("AH1") == "ʌ"
    assert arpabet_to_standard_ipa("AH0") == "ə"
    assert arpabet_to_standard_ipa("ER1") == "ɜːr"
    assert arpabet_to_standard_ipa("ER0") == "ər"
    assert phones_to_ipa_string(["SH", "OW1", "NG"]) == "ʃoʊŋ"


def test_feedback_miner_real_educa_examples():
    wp = text_to_word_phones("I have a stomach ache", strip_stress_digits=False)
    words = [w for w, _ in wp]
    counts = [len(p) for _, p in wp]
    phones = [ph for _, p in wp for ph in p]

    fb1 = "Con cần chú ý đọc đủ âm cuối /k/ ở từ stomach và ache, dù vậy con thể hiện hai từ I have rất rõ ràng."
    h1 = mine_educa_feedback(fb1, words, counts, phones)
    assert set(h1.weak_words) == {"stomach", "ache"}
    assert "have" in h1.good_words
    assert "k" in h1.flagged_ipa_tokens
    assert len(h1.weak_phone_indices) == 2
    for idx in h1.weak_phone_indices:
        assert arpabet_to_standard_ipa(phones[idx]) == "k"

    wp2 = text_to_word_phones("That's a mango", strip_stress_digits=False)
    h2 = mine_educa_feedback(
        "Con phát âm từ mango rất rõ ràng, lần sau con nhớ đọc chính xác từ That's thay vì đọc thành âm d.",
        [w for w, _ in wp2],
        [len(p) for _, p in wp2],
        [ph for _, p in wp2 for ph in p],
    )
    assert "mango" in h2.good_words
    assert "that's" in h2.weak_words

    # Regression cases discovered during 160-clip real Educa pilot audit:
    wp3 = text_to_word_phones("I like going for a walk", strip_stress_digits=False)
    h3 = mine_educa_feedback(
        "Con đọc từ like rất rõ ràng, tuy nhiên con lưu ý không thêm âm s vào sau từ walk để câu nói chính xác và tự nhiên hơn nhé.",
        [w for w, _ in wp3],
        [len(p) for _, p in wp3],
        [ph for _, p in wp3 for ph in p],
    )
    assert h3.weak_words == ["walk"]
    assert h3.good_words == ["like"]

    wp4 = text_to_word_phones("I can see the sand", strip_stress_digits=False)
    h4 = mine_educa_feedback(
        "Con nói từ Can rất rõ và hay, nếu con không đọc nhầm sand thành second thì câu nói sẽ chính xác hoàn toàn.",
        [w for w, _ in wp4],
        [len(p) for _, p in wp4],
        [ph for _, p in wp4 for ph in p],
    )
    assert h4.weak_words == ["sand"]
    assert h4.good_words == ["can"]

    wp5 = text_to_word_phones("What are you wearing", strip_stress_digits=False)
    h5 = mine_educa_feedback(
        "Con cần chú ý phát âm rõ chữ wearing thay vì nói nhầm thành weary, bù lại con thể hiện câu What are you rất trôi chảy với ngữ điệu tự nhiên.",
        [w for w, _ in wp5],
        [len(p) for _, p in wp5],
        [ph for _, p in wp5 for ph in p],
    )
    assert h5.weak_words == ["wearing"]
    assert set(h5.good_words) == {"what", "are", "you"}

    wp6 = text_to_word_phones("I decorate my house", strip_stress_digits=False)
    h6 = mine_educa_feedback(
        "Con nói với tốc độ rất vừa phải, chỉ cần tránh đọc từ decorate nghe hơi giống describe là cách diễn đạt của con sẽ rất tốt.",
        [w for w, _ in wp6],
        [len(p) for _, p in wp6],
        [ph for _, p in wp6 for ph in p],
    )
    assert h6.weak_words == ["decorate"]
    assert h6.good_words == []


def test_registry_4layer_dedup_and_incremental_shards(tmp_path: Path):
    s1 = hash_speaker("profile_12345")
    assert len(s1) == 16
    assert s1 == hash_speaker("profile_12345")
    assert hash_url("https://static.edupia.vn/a.m4a?sig=1") == hash_url("https://static.edupia.vn/a.m4a?sig=2")

    wav = np.linspace(-0.2, 0.2, TARGET_SR, dtype=np.float32)
    a_sha = compute_audio_sha256(wav)
    assert a_sha == compute_audio_sha256(wav.copy())

    splits = [deterministic_split(f"spk_{i}") for i in range(1000)]
    assert deterministic_split("spk_42") == deterministic_split("spk_42")
    assert 20 <= splits.count("test") <= 80
    assert 20 <= splits.count("valid") <= 80
    assert 840 <= splits.count("train") <= 960

    (tmp_path / "audio" / "train").mkdir(parents=True)
    sf.write(str(tmp_path / "audio" / "train" / "doc_1.flac"), wav, TARGET_SR, format="FLAC", subtype="PCM_16")
    sf.write(str(tmp_path / "audio" / "train" / "doc_3.flac"), wav * 0.5, TARGET_SR, format="FLAC", subtype="PCM_16")

    reg = CleaningRegistry(tmp_path / "registry.sqlite")
    reg.upsert_document(
        {
            "doc_id": "doc_1",
            "collection": "ft_ispeak_audio",
            "speaker_hash": s1,
            "split": "train",
            "question_id": "q1",
            "correct_text": "Hello world",
            "educa_score": 82.0,
            "source_status": "SUCCESS",
            "url_hash": hash_url("https://static.edupia.vn/1.m4a"),
            "audio_sha256": a_sha,
            "status": "clean_kept",
            "reject_reason": "",
            "orig_sec": 3.0,
            "trimmed_sec": 2.4,
            "audio_relpath": "audio/train/doc_1.flac",
            "meta_json": json.dumps({"words": ["hello", "world"], "weak_words": []}),
            "batch_id": "b1",
        }
    )
    reg.upsert_document(
        {
            "doc_id": "doc_2",
            "collection": "ft_ispeak_audio",
            "speaker_hash": s1,
            "split": "train",
            "question_id": "q1",
            "correct_text": "Hello world",
            "educa_score": 20.0,
            "source_status": "SUCCESS",
            "url_hash": hash_url("https://static.edupia.vn/2.m4a"),
            "status": "rejected_vad",
            "reject_reason": "too_long_multi_turn",
            "orig_sec": 12.0,
            "trimmed_sec": 12.0,
            "batch_id": "b1",
        }
    )
    assert reg.seen_doc_ids() == {"doc_1", "doc_2"}
    assert len(reg.seen_url_hashes()) == 2
    assert reg.seen_audio_hashes() == {a_sha}

    # Wave 1 packs shard 000000
    stage1 = tmp_path / "stage1"
    s1_res = package_unpacked_to_incremental_shards(
        reg, batch_id="b1", dataset_dir=tmp_path, shard_out_dir=stage1, shard_size=10
    )
    assert s1_res["train"]["shard_start_idx"] == 0
    assert s1_res["train"]["shard_end_idx"] == 0
    assert (stage1 / "train" / "audio.000000.tar").exists()
    assert (stage1 / "train" / "meta.000000.jsonl.gz").exists()
    with tarfile.open(stage1 / "train" / "audio.000000.tar", "r") as tf:
        assert tf.getnames() == ["doc_1.flac"]
    with gzip.open(stage1 / "train" / "meta.000000.jsonl.gz", "rt", encoding="utf-8") as mf:
        lines = [json.loads(x) for x in mf]
        assert len(lines) == 1 and lines[0]["utt_id"] == "doc_1" and lines[0]["shard_idx"] == 0

    # Calling pack again with no new clips packs NOTHING (no duplicates!)
    assert package_unpacked_to_incremental_shards(
        reg, batch_id="b1", dataset_dir=tmp_path, shard_out_dir=tmp_path / "stage_empty", shard_size=10
    ) == {}

    # Wave 2 adds doc_3 -> packs shard 000001 (monotonic, never overwrites 000000!)
    reg.upsert_document(
        {
            "doc_id": "doc_3",
            "collection": "ft_ispeak_audio",
            "speaker_hash": hash_speaker("profile_999"),
            "split": "train",
            "question_id": "q2",
            "correct_text": "Good morning",
            "educa_score": 55.0,
            "source_status": "SUCCESS",
            "url_hash": hash_url("https://static.edupia.vn/3.m4a"),
            "audio_sha256": compute_audio_sha256(wav * 0.5),
            "status": "clean_kept",
            "reject_reason": "",
            "orig_sec": 2.5,
            "trimmed_sec": 1.8,
            "audio_relpath": "audio/train/doc_3.flac",
            "meta_json": json.dumps({"words": ["good", "morning"]}),
            "batch_id": "b1",
        }
    )
    stage2 = tmp_path / "stage2"
    s2_res = package_unpacked_to_incremental_shards(
        reg, batch_id="b1", dataset_dir=tmp_path, shard_out_dir=stage2, shard_size=10
    )
    assert s2_res["train"]["shard_start_idx"] == 1
    assert s2_res["train"]["shard_end_idx"] == 1
    assert (stage2 / "train" / "audio.000001.tar").exists()

    # Diagnostics & safe snapshot backup
    diag = generate_pilot_diagnostics(reg, batch_id="b1")
    assert diag["summary"]["kept_clips"] == 2
    assert "low_1_39" in diag["by_score_bucket_breakdown"]
    snap = reg.snapshot_copy(tmp_path / "backup.sqlite")
    assert snap.exists() and snap.stat().st_size > 0
    reg.close()


def test_cleaner_audio_and_vad_gates():
    vad_path = Path(__file__).resolve().parents[1] / "models" / "vad" / "silero_vad.onnx"
    if not vad_path.exists():
        pytest.skip("silero_vad.onnx not present locally")
    vad = SileroVadOnnx(vad_path, num_threads=1)

    quiet = np.random.default_rng(0).normal(0, 1e-4, size=TARGET_SR * 2).astype(np.float32)
    r_quiet = clean_and_validate_clip(
        quiet,
        canonical_phones=["HH", "EH1", "L", "OW1", "W", "ER1", "L", "D"],
        words=["hello", "world"],
        word_phone_counts=[4, 4],
        vad=vad,
        ctc_gate_engine=None,
    )
    assert not r_quiet.kept
    assert r_quiet.status == "rejected_audio"
    assert r_quiet.reject_reason == "too_quiet"

    rng = np.random.default_rng(7)
    t_burst = np.arange(TARGET_SR * 11, dtype=np.float32) / TARGET_SR
    long_tone = (
        0.15 * np.sin(2 * np.pi * 240 * t_burst)
        + 0.05 * np.sin(2 * np.pi * 520 * t_burst)
    ).astype(np.float32)
    quiet_edge = rng.normal(0.0, 0.001, size=int(1.5 * TARGET_SR)).astype(np.float32)
    long_sig = np.concatenate([quiet_edge, long_tone, quiet_edge])
    r_long = clean_and_validate_clip(
        long_sig,
        canonical_phones=["HH", "EH1", "L", "OW1", "W", "ER1", "L", "D"],
        words=["hello", "world"],
        word_phone_counts=[4, 4],
        vad=vad,
        ctc_gate_engine=None,
        thresholds=CleaningThresholds(),
    )
    assert not r_long.kept
    assert r_long.status == "rejected_vad"


def test_hf_token2_resolves():
    tok = resolve_hf_token("HF_TOKEN2")
    assert isinstance(tok, str) and len(tok) > 10
