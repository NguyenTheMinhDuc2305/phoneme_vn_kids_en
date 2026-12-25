"""Standalone Educa Vietnamese-kids benchmark dataset loader from MongoDB (`ft_ispeak_audio`).

Fetches real Vietnamese students' English read-aloud clips (`correct_text` + `.m4a` audio +
Educa `score` + `ai_result_data.feedback`) strictly read-only, decodes to 16kHz mono WAV via
ffmpeg, and caches locally under `phoneme_vn_kids/data/educa_vn_kids/`.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import soundfile as sf
from pymongo import MongoClient

from phoneme_vn_kids.audio import TARGET_SR
from phoneme_vn_kids.g2p import text_to_word_phones

logger = logging.getLogger(__name__)


@dataclass
class EducaUtterance:
    utt_id: str
    profile_id: str
    question_id: str
    text: str
    audio_url: str
    audio_path: str
    duration_sec: float
    educa_score: float
    educa_feedback: str
    words: List[str] = field(default_factory=list)
    word_phone_counts: List[int] = field(default_factory=list)
    canonical_phones: List[str] = field(default_factory=list)


def resolve_mongo_uri(explicit_uri: Optional[str] = None) -> str:
    """Resolve read-only MongoDB URI from CLI flag, env var, or workspace MCP config."""
    if explicit_uri:
        return explicit_uri
    if os.getenv("MONGODB_URI"):
        return os.environ["MONGODB_URI"]

    cur = Path(__file__).resolve()
    for parent in [Path.cwd(), *cur.parents]:
        cfg_path = parent / ".agents" / "plugins" / "mongodb" / "mcp_config.json"
        if cfg_path.exists():
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            servers = data.get("mcpServers", {})
            # Prefer mongoDb which has read access to educa_freetrial_v2
            for name in ("mongoDb", "Mongo-AI"):
                uri = servers.get(name, {}).get("env", {}).get("MDB_MCP_CONNECTION_STRING")
                if uri:
                    return uri
    raise RuntimeError("MongoDB URI not found. Pass --mongo-uri or set MONGODB_URI.")


def _download_m4a_to_wav(doc: Dict[str, Any], wav_dir: Path) -> Optional[EducaUtterance]:
    utt_id = str(doc["_id"])
    url = str(doc.get("url") or "").strip()
    text = str(doc.get("correct_text") or "").strip()
    if not url or not text:
        return None

    word_phones = text_to_word_phones(text, strip_stress_digits=False)
    if not word_phones:
        return None
    words = [w for w, _ in word_phones]
    word_phone_counts = [len(phs) for _, phs in word_phones]
    canonical_phones = [ph for _, phs in word_phones for ph in phs]

    wav_path = wav_dir / f"educa_{utt_id}.wav"
    if not wav_path.exists():
        resp = requests.get(url, timeout=25)
        if resp.status_code != 200 or len(resp.content) < 1000:
            return None
        with tempfile.NamedTemporaryFile(suffix=".m4a", delete=False) as tmp:
            tmp.write(resp.content)
            tmp_path = Path(tmp.name)
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(tmp_path),
                    "-ac",
                    "1",
                    "-ar",
                    str(TARGET_SR),
                    "-acodec",
                    "pcm_s16le",
                    str(wav_path),
                ],
                capture_output=True,
                timeout=20,
            )
            if proc.returncode != 0 or not wav_path.exists():
                return None
        finally:
            tmp_path.unlink(missing_ok=True)

    wav, sr = sf.read(str(wav_path), dtype="float32")
    dur = round(float(len(wav) / max(sr, 1)), 3)
    if dur < 0.8 or dur > 20.0:
        wav_path.unlink(missing_ok=True)
        return None

    ai_data = doc.get("ai_result_data") or {}
    feedback = str(ai_data.get("feedback") or "").strip()

    return EducaUtterance(
        utt_id=utt_id,
        profile_id=str(doc.get("profile_id") or ""),
        question_id=str(doc.get("question_id") or ""),
        text=text,
        audio_url=url,
        audio_path=str(wav_path),
        duration_sec=dur,
        educa_score=float(doc.get("score") or 0.0),
        educa_feedback=feedback,
        words=words,
        word_phone_counts=word_phone_counts,
        canonical_phones=canonical_phones,
    )


def prepare_educa_vn_kids_subset(
    cache_dir: Path,
    *,
    num_samples: int = 60,
    mongo_uri: Optional[str] = None,
    max_per_speaker: int = 2,
    max_workers: int = 6,
) -> List[EducaUtterance]:
    """Sample stratified real Educa VN kids clips (`ft_ispeak_audio`) across score ranges."""
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / f"manifest_educa_{num_samples}.json"
    wav_dir = cache_dir / "wavs"

    if manifest_path.exists():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        return [EducaUtterance(**item) for item in raw]

    uri = resolve_mongo_uri(mongo_uri)
    client = MongoClient(uri, serverSelectionTimeoutMS=10000, socketTimeoutMS=25000)
    col = client["educa_freetrial_v2"]["ft_ispeak_audio"]

    # Collect diverse recent SUCCESS + guardrail-valid records (and score-stratified records)
    # Scan recent docs using indexed `_id` descending (fast, zero full-collection scan)
    buckets: Dict[str, List[Dict[str, Any]]] = {"low": [], "mid": [], "high": []}
    seen_spk: Dict[str, int] = {}
    per_bucket_target = max(num_samples // 3 + 8, 25)

    projection = {
        "_id": 1,
        "profile_id": 1,
        "question_id": 1,
        "url": 1,
        "correct_text": 1,
        "score": 1,
        "status": 1,
        "ai_result_data": 1,
    }
    cursor = col.find({}, projection).sort("_id", -1).limit(5000).batch_size(200)
    for doc in cursor:
        if doc.get("status") != "SUCCESS":
            continue
        ai_data = doc.get("ai_result_data") or {}
        guard = ai_data.get("guardrail") or {}
        if guard and not guard.get("valid", True):
            continue
        url = str(doc.get("url") or "")
        text = str(doc.get("correct_text") or "").strip()
        if not url.startswith("https://") or len(text.split()) < 3:
            continue
        spk = str(doc.get("profile_id") or doc["_id"])
        if seen_spk.get(spk, 0) >= max_per_speaker:
            continue
        sc = float(doc.get("score") or 0.0)
        if sc <= 0:
            continue
        bkey = "low" if sc < 55 else ("mid" if sc < 80 else "high")
        if len(buckets[bkey]) >= per_bucket_target:
            continue
        buckets[bkey].append(doc)
        seen_spk[spk] = seen_spk.get(spk, 0) + 1
        if all(len(v) >= per_bucket_target for v in buckets.values()):
            break
    client.close()

    candidates: List[Dict[str, Any]] = []
    # Interleave buckets so we get balanced low/mid/high scores
    max_len = max((len(v) for v in buckets.values()), default=0)
    for i in range(max_len):
        for bk in ("low", "mid", "high"):
            if i < len(buckets[bk]):
                candidates.append(buckets[bk][i])

    logger.info(
        "Sampled %d Educa candidate docs (low=%d, mid=%d, high=%d); downloading & decoding WAVs...",
        len(candidates),
        len(buckets["low"]),
        len(buckets["mid"]),
        len(buckets["high"]),
    )

    wav_dir.mkdir(parents=True, exist_ok=True)
    utterances: List[EducaUtterance] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_download_m4a_to_wav, d, wav_dir) for d in candidates]
        for f in as_completed(futs):
            try:
                u = f.result()
                if u is not None:
                    utterances.append(u)
                    if len(utterances) >= num_samples:
                        break
            except Exception as e:
                logger.warning("Skipping Educa clip: %s", e)

    utterances = utterances[:num_samples]
    utterances.sort(key=lambda u: u.utt_id)
    manifest_path.write_text(
        json.dumps([u.__dict__ for u in utterances], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Cached %d Educa VN-kids utterances (avg_score=%.1f, avg_dur=%.2fs) -> %s",
        len(utterances),
        sum(u.educa_score for u in utterances) / max(len(utterances), 1),
        sum(u.duration_sec for u in utterances) / max(len(utterances), 1),
        manifest_path,
    )
    return utterances
