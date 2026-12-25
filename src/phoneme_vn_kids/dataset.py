"""Benchmark dataset loader for Speechocean762 (CC BY 4.0) with children/adult stratification.

Uses the lightweight Hugging Face Datasets Server JSON API (`mispeech/speechocean762`) so we
can fetch a stratified subset (50% children / 50% adults) with zero heavy `pyarrow`/`datasets`
dependency and minimal bandwidth.
"""

from __future__ import annotations

import io
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import requests
import soundfile as sf

from phoneme_vn_kids.audio import TARGET_SR, resample_to_16k

logger = logging.getLogger(__name__)

HF_ROWS_API = "https://datasets-server.huggingface.co/rows"


@dataclass
class BenchmarkUtterance:
    utt_id: str
    speaker: str
    age: int
    gender: str
    is_child: bool
    text: str
    audio_path: str
    duration_sec: float
    sentence_accuracy: float
    sentence_total: float
    words: List[str] = field(default_factory=list)
    word_scores: List[float] = field(default_factory=list)
    word_phone_counts: List[int] = field(default_factory=list)
    canonical_phones: List[str] = field(default_factory=list)
    human_phone_scores: List[float] = field(default_factory=list)


def _fetch_hf_rows_page(split: str, offset: int, length: int = 100) -> List[Dict[str, Any]]:
    resp = requests.get(
        HF_ROWS_API,
        params={
            "dataset": "mispeech/speechocean762",
            "config": "default",
            "split": split,
            "offset": offset,
            "length": length,
        },
        timeout=30,
    )
    resp.raise_for_status()
    payload = resp.json()
    out: List[Dict[str, Any]] = []
    for item in payload.get("rows", []):
        row = dict(item["row"])
        row["_row_idx"] = item["row_idx"]
        out.append(row)
    return out


def _download_and_save_wav(row: Dict[str, Any], wav_dir: Path) -> Optional[BenchmarkUtterance]:
    spk = str(row.get("speaker") or "spk")
    ridx = int(row.get("_row_idx", 0))
    utt_id = str(row.get("id") or f"so762_{spk}_{ridx:05d}")
    audio_entries = row.get("audio") or []
    if isinstance(audio_entries, dict):
        audio_url = audio_entries.get("src")
    elif isinstance(audio_entries, list) and audio_entries:
        audio_url = audio_entries[0].get("src")
    else:
        return None
    if not audio_url:
        return None

    wav_path = wav_dir / f"{utt_id}.wav"
    if wav_path.exists():
        wav, sr = sf.read(str(wav_path), dtype="float32")
    else:
        r = requests.get(audio_url, timeout=30)
        r.raise_for_status()
        wav, sr = sf.read(io.BytesIO(r.content), dtype="float32")
        wav = resample_to_16k(wav, sr)
        sf.write(str(wav_path), wav, TARGET_SR, subtype="PCM_16")
    dur = round(float(len(wav) / TARGET_SR), 3)

    words_meta = row.get("words") or []
    words: List[str] = []
    word_scores: List[float] = []
    word_phone_counts: List[int] = []
    canonical_phones: List[str] = []
    human_phone_scores: List[float] = []

    for w in words_meta:
        w_text = str(w.get("text") or "").strip()
        w_acc = float(w.get("accuracy", 0.0))
        phs = w.get("phones") or []
        p_acc = w.get("phones-accuracy") or []
        if len(phs) != len(p_acc) or not phs:
            continue
        words.append(w_text)
        word_scores.append(w_acc)
        word_phone_counts.append(len(phs))
        for ph, sc in zip(phs, p_acc):
            canonical_phones.append(str(ph).strip())
            human_phone_scores.append(float(sc))

    if not canonical_phones:
        return None

    age = int(row.get("age", 20) or 20)
    return BenchmarkUtterance(
        utt_id=utt_id,
        speaker=str(row.get("speaker") or ""),
        age=age,
        gender=str(row.get("gender") or ""),
        is_child=(age <= 15),
        text=str(row.get("text") or "").strip(),
        audio_path=str(wav_path),
        duration_sec=dur,
        sentence_accuracy=float(row.get("accuracy", 0.0)),
        sentence_total=float(row.get("total", row.get("accuracy", 0.0))),
        words=words,
        word_scores=word_scores,
        word_phone_counts=word_phone_counts,
        canonical_phones=canonical_phones,
        human_phone_scores=human_phone_scores,
    )


def prepare_speechocean762_subset(
    cache_dir: Path,
    *,
    num_samples: int = 120,
    seed: int = 42,
    split: str = "test",
    max_workers: int = 6,
) -> List[BenchmarkUtterance]:
    """Download & cache a stratified subset (50% children / 50% adults) of Speechocean762 test split."""
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / f"manifest_{split}_{num_samples}_s{seed}.json"
    wav_dir = cache_dir / "wavs"

    if manifest_path.exists():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        return [BenchmarkUtterance(**item) for item in raw]

    logger.info("Fetching Speechocean762 %s metadata pages via HF Datasets Server...", split)
    # Speechocean762 test split has 2,500 rows; sample pages across the split for diverse speakers
    # (speakers are grouped in contiguous blocks of 20 utterances in OpenSLR order)
    offsets = list(range(0, 2500, 200))
    all_rows: List[Dict[str, Any]] = []
    for off in offsets:
        try:
            page = _fetch_hf_rows_page(split=split, offset=off, length=100)
            all_rows.extend(page)
        except Exception as e:
            logger.warning("Failed fetching offset %d: %s", off, e)
        if len(all_rows) >= max(num_samples * 4, 600):
            break

    child_rows = [r for r in all_rows if int(r.get("age", 20) or 20) <= 15]
    adult_rows = [r for r in all_rows if int(r.get("age", 20) or 20) > 15]

    rng = np.random.default_rng(seed)
    rng.shuffle(child_rows)
    rng.shuffle(adult_rows)

    n_child = min(len(child_rows), num_samples // 2)
    n_adult = min(len(adult_rows), num_samples - n_child)
    # Top up if one bucket had fewer rows
    selected = child_rows[:n_child] + adult_rows[:n_adult]
    if len(selected) < num_samples:
        rem = child_rows[n_child:] + adult_rows[n_adult:]
        selected.extend(rem[: num_samples - len(selected)])

    wav_dir.mkdir(parents=True, exist_ok=True)
    utterances: List[BenchmarkUtterance] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_download_and_save_wav, r, wav_dir) for r in selected]
        for f in as_completed(futs):
            try:
                u = f.result()
                if u is not None:
                    utterances.append(u)
            except Exception as e:
                logger.warning("Skipping utterance due to download error: %s", e)

    utterances.sort(key=lambda u: u.utt_id)
    manifest_path.write_text(
        json.dumps([u.__dict__ for u in utterances], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Cached %d Speechocean762 %s utterances (children=%d, adults=%d) -> %s",
        len(utterances),
        split,
        sum(1 for u in utterances if u.is_child),
        sum(1 for u in utterances if not u.is_child),
        manifest_path,
    )
    return utterances
