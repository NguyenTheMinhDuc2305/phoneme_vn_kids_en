"""Stratified MongoDB (`ft_ispeak_audio`) wave builder, 4-layer deduplicator, and pilot auditor.

Design highlights:
  - Lazy MongoDB cursor (no small static `.limit()` trap) so Wave 2, 3, ... seamlessly walk
    past `seen_doc_ids` and `seen_url_hashes`.
  - 4-layer deduplication:
      1) `doc_id` PRIMARY KEY in `registry.sqlite` (includes failed/rejected docs)
      2) `url_hash` (normalized CDN URL)
      3) `audio_sha256` (decoded 16kHz PCM audio bytes)
      4) `deterministic_split(profile_id)` (zero train/valid/test speaker leakage)
  - Supports BOTH:
      * Local Pilot Audit (`--skip-hf-upload`): inspects kept vs rejected distributions across
        score buckets, audio/VAD/CTC percentiles, and borderline sample records.
      * Production Crash-Safe Wave Mode: cleans wave -> packs incremental paired shards ->
        uploads ONLY new shards to PRIVATE HF -> deletes uploaded local FLACs & staging dir.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import soundfile as sf
from bson import ObjectId
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from phoneme_vn_kids.audio import TARGET_SR
from phoneme_vn_kids.data_pipeline.cleaner import (
    CleaningThresholds,
    clean_and_validate_clip,
    compute_audio_sha256,
    download_and_decode_16k,
)
from phoneme_vn_kids.data_pipeline.feedback_miner import mine_educa_feedback
from phoneme_vn_kids.data_pipeline.hf_packager import (
    package_unpacked_to_incremental_shards,
    upload_wave_shards_to_private_hf,
)
from phoneme_vn_kids.data_pipeline.registry import (
    CleaningRegistry,
    deterministic_split,
    hash_speaker,
    hash_url,
    score_bucket_label,
)
from phoneme_vn_kids.educa_data import resolve_mongo_uri
from phoneme_vn_kids.engines import BasePhonemeEngine
from phoneme_vn_kids.g2p import text_to_word_phones
from phoneme_vn_kids.ipa_standard import arpabet_to_standard_ipa
from phoneme_vn_kids.vad import SileroVadOnnx

logger = logging.getLogger(__name__)


def sample_mongo_candidates(
    mongo_uri: str,
    *,
    seen_doc_ids: Set[str],
    seen_url_hashes: Set[str],
    prompt_counts: Dict[str, int],
    speaker_counts: Dict[str, int],
    target_candidates: int = 250,
    max_per_prompt: int = 250,
    max_per_speaker: int = 4,
    include_pending: bool = True,
    max_scan_docs: int = 60000,
) -> List[Dict[str, Any]]:
    """Chunked `_id`-indexed stratified sampler across 4 score buckets, skipping seen doc_ids & URLs.

    Because `ft_ispeak_audio` is indexed only on `_id`, scanning the full collection in one
    unbounded query can exceed server/socket timeouts on deeper waves. Walking backwards in
    14-day `ObjectId` windows keeps every query fast (< 3s) and crash-resilient.
    """
    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=15000, socketTimeoutMS=180000)
    col = client["educa_freetrial_v2"]["ft_ispeak_audio"]

    buckets_success: Dict[str, List[Dict[str, Any]]] = {
        "low_1_39": [],
        "mid_40_64": [],
        "good_65_84": [],
        "high_85_100": [],
    }
    buckets_pending: Dict[str, List[Dict[str, Any]]] = {
        "low_1_39": [],
        "mid_40_64": [],
        "good_65_84": [],
        "high_85_100": [],
    }
    per_bucket_cap = max(target_candidates // 4 + 15, 40)

    local_seen_ids = set(seen_doc_ids)
    local_seen_urls = set(seen_url_hashes)
    local_prompt = dict(prompt_counts)
    local_spk = dict(speaker_counts)

    projection = {
        "_id": 1,
        "profile_id": 1,
        "question_id": 1,
        "url": 1,
        "correct_text": 1,
        "score": 1,
        "status": 1,
        "is_final": 1,
        "ai_result_data": 1,
    }

    base_query: Dict[str, Any] = {"score": {"$gt": 0}}
    if include_pending:
        base_query["status"] = {"$in": ["SUCCESS", "PENDING"]}
    else:
        base_query["status"] = "SUCCESS"

    scanned = 0
    dup_urls_skipped = 0

    try:
        newest_doc = col.find_one(sort=[("_id", -1)], projection={"_id": 1})
        oldest_doc = col.find_one(sort=[("_id", 1)], projection={"_id": 1})
        if not newest_doc or not oldest_doc:
            return []

        hi_dt = newest_doc["_id"].generation_time + timedelta(seconds=60)
        min_dt = oldest_doc["_id"].generation_time - timedelta(seconds=60)
        window_days = 14

        while hi_dt > min_dt and scanned < max_scan_docs:
            if all(len(v) >= per_bucket_cap for v in buckets_success.values()):
                break
            lo_dt = max(min_dt, hi_dt - timedelta(days=window_days))
            win_query = dict(base_query)
            win_query["_id"] = {
                "$gte": ObjectId.from_datetime(lo_dt),
                "$lt": ObjectId.from_datetime(hi_dt),
            }
            hi_dt = lo_dt

            cursor = col.find(win_query, projection).sort("_id", -1).batch_size(300)
            try:
                for doc in cursor:
                    scanned += 1
                    if scanned > max_scan_docs:
                        break

                    st = doc.get("status")
                    if st != "SUCCESS" and not (include_pending and st == "PENDING"):
                        continue

                    doc_id = str(doc["_id"])
                    if doc_id in local_seen_ids:
                        continue

                    if st == "SUCCESS":
                        ai = doc.get("ai_result_data") or {}
                        guard = ai.get("guardrail") or {}
                        if guard and not guard.get("valid", True):
                            continue

                    url = str(doc.get("url") or "").strip()
                    text = str(doc.get("correct_text") or "").strip()
                    if not url.startswith("https://") or len(text.split()) < 2:
                        continue

                    uhash = hash_url(url)
                    if uhash in local_seen_urls:
                        dup_urls_skipped += 1
                        continue

                    sc = doc.get("score")
                    if sc is None or float(sc) <= 0.0:
                        continue
                    bkey = score_bucket_label(float(sc))
                    if bkey not in buckets_success:
                        continue

                    target_map = buckets_success if st == "SUCCESS" else buckets_pending
                    if len(target_map[bkey]) >= per_bucket_cap:
                        continue

                    spk_hash = hash_speaker(str(doc.get("profile_id") or doc_id))
                    if max_per_speaker > 0 and local_spk.get(spk_hash, 0) >= max_per_speaker:
                        continue
                    if max_per_prompt > 0 and local_prompt.get(text, 0) >= max_per_prompt:
                        continue

                    target_map[bkey].append(doc)
                    local_seen_ids.add(doc_id)
                    local_seen_urls.add(uhash)
                    local_spk[spk_hash] = local_spk.get(spk_hash, 0) + 1
                    local_prompt[text] = local_prompt.get(text, 0) + 1

                    if all(len(v) >= per_bucket_cap for v in buckets_success.values()):
                        break
            except PyMongoError as exc:
                logger.warning("MongoDB window scan warning (%s); continuing with collected candidates.", exc)
            finally:
                cursor.close()
    finally:
        client.close()

    # Merge each bucket preferring SUCCESS first, backfilling from PENDING up to per_bucket_cap
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for bkey in ("low_1_39", "mid_40_64", "good_65_84", "high_85_100"):
        merged = list(buckets_success[bkey])
        if include_pending and len(merged) < per_bucket_cap:
            merged.extend(buckets_pending[bkey][: per_bucket_cap - len(merged)])
        buckets[bkey] = merged

    # Interleave buckets for balanced score representation
    ordered: List[Dict[str, Any]] = []
    max_len = max((len(v) for v in buckets.values()), default=0)
    for i in range(max_len):
        for bkey in ("low_1_39", "mid_40_64", "good_65_84", "high_85_100"):
            if i < len(buckets[bkey]):
                ordered.append(buckets[bkey][i])
            if len(ordered) >= target_candidates:
                break
        if len(ordered) >= target_candidates:
            break

    logger.info(
        "Sampled %d candidates (scanned=%d, dup_urls_skipped=%d | low=%d, mid=%d, good=%d, high=%d | SUCCESS=%d, PENDING=%d)",
        len(ordered),
        scanned,
        dup_urls_skipped,
        len(buckets["low_1_39"]),
        len(buckets["mid_40_64"]),
        len(buckets["good_65_84"]),
        len(buckets["high_85_100"]),
        sum(1 for d in ordered if d.get("status") == "SUCCESS"),
        sum(1 for d in ordered if d.get("status") == "PENDING"),
    )
    return ordered


def _percentiles(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "min": round(float(np.min(arr)), 3),
        "p10": round(float(np.percentile(arr, 10)), 3),
        "p25": round(float(np.percentile(arr, 25)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p75": round(float(np.percentile(arr, 75)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def generate_pilot_diagnostics(registry: CleaningRegistry, batch_id: str) -> Dict[str, Any]:
    """Generate deep preprocessing diagnostics for Pilot review before bulk processing."""
    docs = registry.get_all_documents(batch_id=batch_id)
    kept = [d for d in docs if d["status"] == "clean_kept"]
    rej = [d for d in docs if d["status"] != "clean_kept"]

    # Cross-tabulate status/reject_reason by score_bucket (critical to check low-score bias!)
    by_bucket_breakdown: Dict[str, Dict[str, int]] = {}
    for d in docs:
        bk = str(d.get("score_bucket") or "unknown")
        key = "clean_kept" if d["status"] == "clean_kept" else f"{d['status']}:{d.get('reject_reason') or ''}"
        by_bucket_breakdown.setdefault(bk, {})
        by_bucket_breakdown[bk][key] = by_bucket_breakdown[bk].get(key, 0) + 1

    # Metric distributions for kept vs rejected (excluding download failures)
    metric_keys = [
        "orig_sec",
        "trimmed_sec",
        "phones_per_sec",
        "speech_ratio",
        "n_vad_segs",
        "mean_db",
        "snr_db",
        "clip_ratio",
        "ctc_match_ratio",
        "ctc_mean_gop",
    ]
    kept_dist = {
        k: _percentiles([float(d[k]) for d in kept if d.get(k) is not None])
        for k in metric_keys
    }
    rej_audio_vad_ctc = [
        d for d in rej if d["status"] in ("rejected_audio", "rejected_vad", "rejected_content")
    ]
    rej_dist = {
        k: _percentiles([float(d[k]) for d in rej_audio_vad_ctc if d.get(k) is not None])
        for k in metric_keys
    }

    # Feedback mining coverage on kept clips
    fb_total = 0
    fb_with_weak = 0
    fb_with_good = 0
    fb_with_ipa = 0
    for d in kept:
        extra = json.loads(d["meta_json"]) if d.get("meta_json") else {}
        if extra.get("educa_feedback"):
            fb_total += 1
            if extra.get("weak_words"):
                fb_with_weak += 1
            if extra.get("good_words"):
                fb_with_good += 1
            if extra.get("flagged_ipa_tokens"):
                fb_with_ipa += 1

    # Sample up to 3 rejected examples per reject_reason for manual sanity inspection
    samples_by_reason: Dict[str, List[Dict[str, Any]]] = {}
    for d in rej:
        rsn = f"{d['status']}:{d.get('reject_reason') or ''}"
        lst = samples_by_reason.setdefault(rsn, [])
        if len(lst) < 3:
            lst.append(
                {
                    "doc_id": d["doc_id"],
                    "text": d["correct_text"],
                    "educa_score": d["educa_score"],
                    "source_status": d["source_status"],
                    "orig_sec": d["orig_sec"],
                    "trimmed_sec": d["trimmed_sec"],
                    "phones_per_sec": d["phones_per_sec"],
                    "speech_ratio": d["speech_ratio"],
                    "snr_db": d["snr_db"],
                    "mean_db": d["mean_db"],
                    "ctc_match_ratio": d["ctc_match_ratio"],
                    "ctc_mean_gop": d["ctc_mean_gop"],
                }
            )

    # Sample borderline kept clips (lowest ctc_match_ratio, lowest snr_db, lowest educa_score)
    kept_sorted_low_score = sorted(kept, key=lambda x: float(x.get("educa_score") or 999))[:5]
    kept_sorted_low_ctc = sorted(kept, key=lambda x: float(x.get("ctc_match_ratio") or 999))[:5]

    def _compact_kept(d: Dict[str, Any]) -> Dict[str, Any]:
        extra = json.loads(d["meta_json"]) if d.get("meta_json") else {}
        return {
            "doc_id": d["doc_id"],
            "split": d["split"],
            "text": d["correct_text"],
            "educa_score": d["educa_score"],
            "orig_sec": d["orig_sec"],
            "trimmed_sec": d["trimmed_sec"],
            "phones_per_sec": d["phones_per_sec"],
            "snr_db": d["snr_db"],
            "ctc_match_ratio": d["ctc_match_ratio"],
            "ctc_mean_gop": d["ctc_mean_gop"],
            "weak_words": extra.get("weak_words", []),
            "good_words": extra.get("good_words", []),
            "flagged_ipa": extra.get("flagged_ipa_tokens", []),
            "feedback_preview": (extra.get("educa_feedback") or "")[:140],
        }

    return {
        "batch_id": batch_id,
        "summary": registry.summary_stats(batch_id=batch_id),
        "by_score_bucket_breakdown": by_bucket_breakdown,
        "kept_metric_percentiles": kept_dist,
        "rejected_metric_percentiles": rej_dist,
        "feedback_mining_stats": {
            "kept_with_feedback_text": fb_total,
            "with_weak_words": fb_with_weak,
            "with_good_words": fb_with_good,
            "with_explicit_ipa_hint": fb_with_ipa,
        },
        "rejected_samples_by_reason": samples_by_reason,
        "borderline_kept_lowest_educa_score": [_compact_kept(d) for d in kept_sorted_low_score],
        "borderline_kept_lowest_ctc_match": [_compact_kept(d) for d in kept_sorted_low_ctc],
    }


def _export_gold_csv(kept_rows: List[Dict[str, Any]], gold_csv_path: Path) -> Path:
    gold_csv_path.parent.mkdir(parents=True, exist_ok=True)
    test_rows = [r for r in kept_rows if r["split"] == "test"]
    valid_rows = [r for r in kept_rows if r["split"] == "valid"]
    gold_candidates = test_rows if len(test_rows) >= 10 else (test_rows + valid_rows)

    with open(gold_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "utt_id",
            "split",
            "audio_relpath",
            "text",
            "educa_score",
            "educa_feedback",
            "phone_index",
            "word",
            "arpabet",
            "ipa_standard_41",
            "human_phone_score_0_1_2",
            "error_type_ok_sub_del_ins",
            "heard_ipa_if_error",
        ])
        for r in gold_candidates[:300]:
            extra = json.loads(r["meta_json"]) if r.get("meta_json") else {}
            w_list = extra.get("words", [])
            w_cnts = extra.get("word_phone_counts", [])
            arpas = extra.get("canonical_arpabet", [])
            ipas = extra.get("canonical_ipa_41", [])
            word_per_phone = [w for w, c in zip(w_list, w_cnts) for _ in range(c)]
            for idx_p, (ar, ip) in enumerate(zip(arpas, ipas)):
                w_txt = word_per_phone[idx_p] if idx_p < len(word_per_phone) else ""
                writer.writerow([
                    r["doc_id"],
                    r["split"],
                    r["audio_relpath"],
                    r["correct_text"],
                    r["educa_score"],
                    extra.get("educa_feedback", ""),
                    idx_p,
                    w_txt,
                    ar,
                    ip,
                    "",
                    "",
                    "",
                ])
    return gold_csv_path


def _cleanup_packaged_flacs(dataset_dir: Path, registry: CleaningRegistry, batch_id: str) -> int:
    removed = 0
    for rel in registry.fetch_packaged_audio_relpaths(batch_id):
        p = dataset_dir / rel
        if p.exists():
            p.unlink(missing_ok=True)
            removed += 1
    return removed


def run_cleaning_pipeline(
    output_dir: Path,
    *,
    batch_id: str = "pilot_v1",
    target_clean_clips: int = 100,
    wave_docs: int = 150,
    max_waves: int = 20,
    max_per_prompt: int = 250,
    max_per_speaker: int = 4,
    include_pending: bool = True,
    max_scan_docs: int = 60000,
    download_workers: int = 6,
    vad: SileroVadOnnx,
    ctc_gate_engine: Optional[BasePhonemeEngine] = None,
    thresholds: CleaningThresholds = CleaningThresholds(),
    mongo_uri: Optional[str] = None,
    push_to_hf: bool = False,
    hf_repo: str = "phoneme-vn-kids-en-clean",
    hf_token_env: str = "HF_TOKEN2",
    hf_tag: Optional[str] = None,
    shard_size: int = 1000,
    keep_local_flacs: bool = False,
) -> Dict[str, Any]:
    """Run crash-safe wave-based cleaning + optional incremental private HF sharding."""
    output_dir = Path(output_dir)
    audio_root = output_dir / "audio"
    gold_root = output_dir / "gold_annotation"
    for d in (audio_root / "train", audio_root / "valid", audio_root / "test", gold_root):
        d.mkdir(parents=True, exist_ok=True)

    reg = CleaningRegistry(output_dir / "registry.sqlite")
    uri = resolve_mongo_uri(mongo_uri)

    kept_in_batch = reg.kept_count(batch_id=batch_id)
    seen_audio = reg.seen_audio_hashes()
    logger.info(
        "Starting batch '%s' | kept_in_batch=%d / target=%d | wave_docs=%d | push_to_hf=%s",
        batch_id,
        kept_in_batch,
        target_clean_clips,
        wave_docs,
        push_to_hf,
    )

    last_hf_result: Optional[Dict[str, str]] = None
    wave = 0

    try:
        while kept_in_batch < target_clean_clips and wave < max_waves:
            wave += 1
            candidates = sample_mongo_candidates(
                uri,
                seen_doc_ids=reg.seen_doc_ids(),
                seen_url_hashes=reg.seen_url_hashes(),
                prompt_counts=reg.kept_counts_by_prompt(),
                speaker_counts=reg.kept_counts_by_speaker(batch_id=batch_id),
                target_candidates=wave_docs,
                max_per_prompt=max_per_prompt,
                max_per_speaker=max_per_speaker,
                include_pending=include_pending,
                max_scan_docs=max_scan_docs,
            )
            if not candidates:
                logger.warning("No more unseen MongoDB candidates matching filters (wave=%d).", wave)
                break

            # Parallel download + ffmpeg decode; stream immediately into dedup + VAD + ONNX CTC
            # so RAM stays flat and progress is visible every 25 clips.
            wave_done = 0
            with ThreadPoolExecutor(max_workers=download_workers) as pool:
                futs = {
                    pool.submit(download_and_decode_16k, str(doc["url"]).strip()): doc
                    for doc in candidates
                }
                for fut in as_completed(futs):
                    doc = futs[fut]
                    try:
                        wav, d_status = fut.result()
                    except Exception as e:
                        wav, d_status = None, f"exc:{type(e).__name__}"

                    if kept_in_batch >= target_clean_clips:
                        continue

                    wave_done += 1
                    doc_id = str(doc["_id"])
                    raw_spk = str(doc.get("profile_id") or doc_id)
                    spk_hash = hash_speaker(raw_spk)
                    split = deterministic_split(raw_spk)
                    text = str(doc.get("correct_text") or "").strip()
                    score = float(doc.get("score") or 0.0)
                    src_status = str(doc.get("status") or "")
                    q_id = str(doc.get("question_id") or "")
                    uhash = hash_url(str(doc.get("url") or ""))

                    if wav is None:
                        reg.upsert_document(
                            {
                                "doc_id": doc_id,
                                "collection": "ft_ispeak_audio",
                                "speaker_hash": spk_hash,
                                "split": split,
                                "question_id": q_id,
                                "correct_text": text,
                                "educa_score": score,
                                "source_status": src_status,
                                "url_hash": uhash,
                                "status": "failed_download",
                                "reject_reason": d_status,
                                "batch_id": batch_id,
                            }
                        )
                        continue

                    # Layer 3 Deduplication: exact 16kHz PCM audio content SHA-256
                    a_sha = compute_audio_sha256(wav)
                    if a_sha in seen_audio:
                        reg.upsert_document(
                            {
                                "doc_id": doc_id,
                                "collection": "ft_ispeak_audio",
                                "speaker_hash": spk_hash,
                                "split": split,
                                "question_id": q_id,
                                "correct_text": text,
                                "educa_score": score,
                                "source_status": src_status,
                                "url_hash": uhash,
                                "audio_sha256": a_sha,
                                "orig_sec": round(len(wav) / TARGET_SR, 3),
                                "status": "rejected_duplicate",
                                "reject_reason": "duplicate_audio_sha256",
                                "batch_id": batch_id,
                            }
                        )
                        continue
                    seen_audio.add(a_sha)

                    word_phones = text_to_word_phones(text, strip_stress_digits=False)
                    words = [w for w, _ in word_phones]
                    word_phone_counts = [len(phs) for _, phs in word_phones]
                    canonical_arpabet = [ph for _, phs in word_phones for ph in phs]
                    canonical_ipa_41 = [arpabet_to_standard_ipa(ph) for ph in canonical_arpabet]

                    if not canonical_arpabet:
                        reg.upsert_document(
                            {
                                "doc_id": doc_id,
                                "collection": "ft_ispeak_audio",
                                "speaker_hash": spk_hash,
                                "split": split,
                                "question_id": q_id,
                                "correct_text": text,
                                "educa_score": score,
                                "source_status": src_status,
                                "url_hash": uhash,
                                "audio_sha256": a_sha,
                                "status": "rejected_text",
                                "reject_reason": "empty_g2p",
                                "batch_id": batch_id,
                            }
                        )
                        continue

                    res = clean_and_validate_clip(
                        wav,
                        canonical_phones=canonical_arpabet,
                        words=words,
                        word_phone_counts=word_phone_counts,
                        vad=vad,
                        ctc_gate_engine=ctc_gate_engine,
                        thresholds=thresholds,
                    )

                    audio_relpath = ""
                    meta_json = ""
                    if res.kept and res.clean_wav is not None:
                        audio_relpath = f"audio/{split}/{doc_id}.flac"
                        flac_path = output_dir / audio_relpath
                        sf.write(str(flac_path), res.clean_wav, TARGET_SR, format="FLAC", subtype="PCM_16")

                        ai = doc.get("ai_result_data") or {}
                        fb = str(ai.get("feedback") or "").strip()
                        hints = mine_educa_feedback(fb, words, word_phone_counts, canonical_arpabet)
                        meta_payload = {
                            "words": words,
                            "word_phone_counts": word_phone_counts,
                            "canonical_arpabet": canonical_arpabet,
                            "canonical_ipa_41": canonical_ipa_41,
                            "educa_feedback": fb,
                            "weak_words": hints.weak_words,
                            "good_words": hints.good_words,
                            "flagged_ipa_tokens": hints.flagged_ipa_tokens,
                            "weak_phone_indices": hints.weak_phone_indices,
                            "good_phone_indices": hints.good_phone_indices,
                        }
                        meta_json = json.dumps(meta_payload, ensure_ascii=False)
                        kept_in_batch += 1

                    reg.upsert_document(
                        {
                            "doc_id": doc_id,
                            "collection": "ft_ispeak_audio",
                            "speaker_hash": spk_hash,
                            "split": split,
                            "question_id": q_id,
                            "correct_text": text,
                            "educa_score": score,
                            "source_status": src_status,
                            "url_hash": uhash,
                            "audio_sha256": a_sha,
                            "status": res.status,
                            "reject_reason": res.reject_reason,
                            "orig_sec": res.orig_sec,
                            "trimmed_sec": res.trimmed_sec,
                            "speech_ratio": res.speech_ratio,
                            "n_vad_segs": res.n_vad_segs,
                            "phones_per_sec": res.phones_per_sec,
                            "mean_db": res.mean_db,
                            "peak_db": res.peak_db,
                            "snr_db": res.snr_db,
                            "clip_ratio": res.clip_ratio,
                            "ctc_match_ratio": res.ctc_match_ratio,
                            "ctc_mean_gop": res.ctc_mean_gop,
                            "audio_relpath": audio_relpath,
                            "meta_json": meta_json,
                            "batch_id": batch_id,
                        }
                    )
                    if wave_done % 25 == 0 or wave_done == len(candidates):
                        logger.info(
                            "Wave %d [%d/%d] | batch kept=%d / %d",
                            wave,
                            wave_done,
                            len(candidates),
                            kept_in_batch,
                            target_clean_clips,
                        )

            logger.info("Wave %d complete | batch kept=%d / %d", wave, kept_in_batch, target_clean_clips)

            # In push mode: pack ONLY this wave's newly kept clips into incremental shards & upload
            if push_to_hf:
                wave_stage = output_dir / "shard_staging" / f"{batch_id}_wave_{wave:04d}"
                shard_summary = package_unpacked_to_incremental_shards(
                    reg,
                    batch_id=batch_id,
                    dataset_dir=output_dir,
                    shard_out_dir=wave_stage,
                    shard_size=shard_size,
                    hf_repo=hf_repo,
                )
                if shard_summary:
                    gold_csv = _export_gold_csv(
                        reg.get_kept_records(),
                        gold_root / f"vn_kids_gold_template_{batch_id}.csv",
                    )
                    wave_report = {
                        "wave": wave,
                        "batch_id": batch_id,
                        "ipa_standard": "41-symbol International US-IPA (ʃ, ŋ, oʊ, ɛ, ʌ/ə, ɜːr/ər)",
                        "batch_summary": reg.summary_stats(batch_id=batch_id),
                        "cumulative_summary": reg.summary_stats(batch_id=None),
                        "last_wave_shards": shard_summary,
                    }
                    reached = kept_in_batch >= target_clean_clips
                    last_hf_result = upload_wave_shards_to_private_hf(
                        wave_stage,
                        repo_name_or_id=hf_repo,
                        token_env_var=hf_token_env,
                        batch_id=batch_id,
                        audit_report=wave_report,
                        gold_csv_path=gold_csv,
                        create_tag=hf_tag if reached else None,
                    )
                    shutil.rmtree(wave_stage, ignore_errors=True)
                    if not keep_local_flacs:
                        removed = _cleanup_packaged_flacs(output_dir, reg, batch_id)
                        logger.info("Cleaned up %d uploaded local FLACs to save disk space.", removed)

        # Always export gold template + deep pilot/batch diagnostics locally
        gold_csv = _export_gold_csv(
            reg.get_kept_records(batch_id=batch_id),
            gold_root / f"vn_kids_gold_template_{batch_id}.csv",
        )
        diag = generate_pilot_diagnostics(reg, batch_id=batch_id)
        diag["gold_csv_path"] = str(gold_csv)
        diag["cumulative_summary"] = reg.summary_stats(batch_id=None)
        if last_hf_result:
            diag["hf_upload"] = last_hf_result

        diag_path = output_dir / f"audit_report_{batch_id}.json"
        diag_path.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Saved detailed audit report -> %s", diag_path)
        return diag
    finally:
        reg.close()
