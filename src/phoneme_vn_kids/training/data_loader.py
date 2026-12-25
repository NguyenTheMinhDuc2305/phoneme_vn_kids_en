"""Unified data loader for Private HF Educa VN-Kids shards + Public Speechocean762.

Guarantees ZERO train-serve skew by reusing the exact `_rms_and_z_normalize`,
`ctc_viterbi_align`, `_compute_gop_af`, and `_extract_energy_f0` feature pipeline from
`phoneme_vn_kids.opengop_engine`.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import os
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

from phoneme_vn_kids.alignment import ctc_viterbi_align, log_softmax
from phoneme_vn_kids.audio import TARGET_SR, resample_to_16k
from phoneme_vn_kids.opengop_engine import (
    BLANK_ID,
    NEG_INF,
    PHONE_OFFSET,
    PHONES_39,
    SIL_ID,
    _compute_gop_af,
    _extract_energy_f0,
    _parse_phone_and_stress,
    _rms_and_z_normalize,
)

logger = logging.getLogger(__name__)


@dataclass
class TrainingSample:
    utt_id: str
    source: str                                  # "educa" | "speechocean762"
    split: str                                   # "train" | "valid" | "test"
    audio_path: str                              # Local path to 16kHz FLAC/WAV
    text: str
    duration_sec: float
    words: List[str]
    word_phone_counts: List[int]
    canonical_phones: List[str]                  # ARPAbet with optional stress
    phone_ids: List[int]                         # Mapped to 0..41 OpenGOP vocab
    # Supervised targets (optional depending on source)
    phone_scores_0_2: Optional[List[float]] = None      # Speechocean762 gold [0..2]
    utt_scores_0_10: Optional[List[float]] = None       # [acc, flu, pro, tot] in [0..10]
    educa_score_100: Optional[float] = None             # Educa 0..100
    weak_phone_indices: List[int] = field(default_factory=list)
    good_phone_indices: List[int] = field(default_factory=list)
    is_child: bool = True


def unpack_educa_hf_shards(
    repo_id: str,
    local_dir: Path,
    *,
    revision: str = "main",
    hf_token: Optional[str] = None,
    splits: Sequence[str] = ("train", "valid", "test"),
) -> Dict[str, List[TrainingSample]]:
    """Download & unpack incremental paired shards (`meta.*.jsonl.gz` + `audio.*.tar`) from Private HF."""
    from huggingface_hub import snapshot_download

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    token = hf_token or os.getenv("HF_TOKEN") or os.getenv("HF_TOKEN2")
    if not token or token.startswith("YOUR_"):
        raise RuntimeError(
            "Valid HF_TOKEN (or HF_TOKEN2) is required to download private dataset "
            f"'{repo_id}'."
        )

    local_dir = Path(local_dir)
    raw_dir = local_dir / "hf_snapshot"
    audio_out = local_dir / "unpacked_audio"
    audio_out.mkdir(parents=True, exist_ok=True)

    allow_patterns = [f"{sp}/*" for sp in splits] + ["audit_report_*.json"]
    logger.info("Downloading private Educa dataset %s (rev=%s) -> %s", repo_id, revision, raw_dir)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=str(raw_dir),
        token=token,
        allow_patterns=allow_patterns,
    )

    return load_unpacked_educa_dir(raw_dir, audio_out, splits=splits)


def load_unpacked_educa_dir(
    shard_root: Path,
    audio_extract_root: Path,
    *,
    splits: Sequence[str] = ("train", "valid", "test"),
) -> Dict[str, List[TrainingSample]]:
    """Unpack local paired shards (`{split}/meta.*.jsonl.gz` + `audio.*.tar`) into TrainingSamples."""
    shard_root = Path(shard_root)
    audio_extract_root = Path(audio_extract_root)
    result: Dict[str, List[TrainingSample]] = {sp: [] for sp in splits}

    for sp in splits:
        sp_dir = shard_root / sp
        if not sp_dir.exists():
            continue
        out_sp_audio = audio_extract_root / sp
        out_sp_audio.mkdir(parents=True, exist_ok=True)

        # Extract tar shards only if not already unpacked
        for tar_path in sorted(sp_dir.glob("audio.*.tar")):
            marker = out_sp_audio / f".{tar_path.stem}.done"
            if not marker.exists():
                with tarfile.open(tar_path, "r") as tf:
                    tf.extractall(path=str(out_sp_audio), filter="data")
                marker.write_text("ok", encoding="utf-8")

        seen_ids: set[str] = set()
        for meta_gz in sorted(sp_dir.glob("meta.*.jsonl.gz")):
            with gzip.open(meta_gz, "rt", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    uid = str(rec["utt_id"])
                    if uid in seen_ids:
                        continue
                    seen_ids.add(uid)

                    member = str(rec.get("shard_member") or f"{uid}.flac")
                    audio_path = out_sp_audio / member
                    if not audio_path.exists():
                        continue

                    phones = list(rec.get("canonical_arpabet") or [])
                    if not phones:
                        continue
                    phone_ids = [_parse_phone_and_stress(p)[2] for p in phones]
                    sc100 = float(rec.get("educa_score") or 0.0)
                    result[sp].append(
                        TrainingSample(
                            utt_id=f"educa_{uid}",
                            source="educa",
                            split=sp,
                            audio_path=str(audio_path),
                            text=str(rec.get("text") or ""),
                            duration_sec=float(rec.get("duration_sec") or 0.0),
                            words=list(rec.get("words") or []),
                            word_phone_counts=list(rec.get("word_phone_counts") or []),
                            canonical_phones=phones,
                            phone_ids=phone_ids,
                            educa_score_100=sc100,
                            weak_phone_indices=[int(i) for i in rec.get("weak_phone_indices") or []],
                            good_phone_indices=[int(i) for i in rec.get("good_phone_indices") or []],
                            is_child=True,
                        )
                    )
        logger.info("Loaded Educa split '%s': %d utterances", sp, len(result[sp]))
    return result


def load_speechocean762_samples(
    cache_dir: Path,
    *,
    repo_id: str = "mispeech/speechocean762",
    splits: Sequence[str] = ("train", "test"),
) -> Dict[str, List[TrainingSample]]:
    """Load public CC-BY-4.0 `mispeech/speechocean762` via Hugging Face `datasets` and cache FLACs."""
    from datasets import load_dataset

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    result: Dict[str, List[TrainingSample]] = {}

    for sp in splits:
        manifest_path = cache_dir / f"so762_{sp}_manifest.json"
        if manifest_path.exists():
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            result[sp] = [TrainingSample(**item) for item in raw]
            logger.info("Loaded cached Speechocean762 '%s': %d utterances", sp, len(result[sp]))
            continue

        logger.info("Downloading Speechocean762 split '%s' from %s...", sp, repo_id)
        ds = load_dataset(repo_id, split=sp)
        wav_dir = cache_dir / "flac" / sp
        wav_dir.mkdir(parents=True, exist_ok=True)

        samples: List[TrainingSample] = []
        for idx, row in enumerate(ds):
            words_info = row.get("words") or []
            words: List[str] = []
            w_counts: List[int] = []
            phones: List[str] = []
            phone_scores: List[float] = []

            for w in words_info:
                w_phs = list(w.get("phones") or [])
                w_scs = list(w.get("phones-accuracy") or [])
                if not w_phs or len(w_phs) != len(w_scs):
                    continue
                words.append(str(w.get("text") or ""))
                w_counts.append(len(w_phs))
                phones.extend([str(p) for p in w_phs])
                phone_scores.extend([float(s) for s in w_scs])

            if not phones:
                continue

            audio_obj = row["audio"]
            arr = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj["sampling_rate"])
            if arr.ndim > 1:
                arr = np.mean(arr, axis=1, dtype=np.float32)
            if sr != TARGET_SR:
                arr = resample_to_16k(arr, sr)

            uid = f"so762_{sp}_{idx:05d}"
            flac_path = wav_dir / f"{uid}.flac"
            if not flac_path.exists():
                sf.write(str(flac_path), arr, TARGET_SR, format="FLAC", subtype="PCM_16")

            dur = round(len(arr) / TARGET_SR, 3)
            age = int(row.get("age") or 20)
            utt_scores = [
                float(row.get("accuracy") or 0.0),
                float(row.get("fluency") or 0.0),
                float(row.get("prosodic") or 0.0),
                float(row.get("total") or 0.0),
            ]
            samples.append(
                TrainingSample(
                    utt_id=uid,
                    source="speechocean762",
                    split=sp,
                    audio_path=str(flac_path),
                    text=str(row.get("text") or ""),
                    duration_sec=dur,
                    words=words,
                    word_phone_counts=w_counts,
                    canonical_phones=phones,
                    phone_ids=[_parse_phone_and_stress(p)[2] for p in phones],
                    phone_scores_0_2=phone_scores,
                    utt_scores_0_10=utt_scores,
                    is_child=(age <= 15),
                )
            )

        manifest_path.write_text(
            json.dumps([s.__dict__ for s in samples], ensure_ascii=False),
            encoding="utf-8",
        )
        result[sp] = samples
        logger.info("Prepared Speechocean762 '%s': %d utterances", sp, len(samples))

    return result


def build_gopt_features_single(
    *,
    rms_wav: np.ndarray,
    ctc_logits: np.ndarray,
    superb_frames: np.ndarray,
    canonical_phones: Sequence[str],
    word_phone_counts: Sequence[int],
    frame_ms: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 52-dim phone_features + 768-dim phone_embeddings + phone_ids matching OpenGopOnnxEngine."""
    T = int(ctc_logits.shape[0])
    D = int(superb_frames.shape[1])
    parsed = [_parse_phone_and_stress(p) for p in canonical_phones]
    target_ids = [t[2] for t in parsed]
    N = len(target_ids)

    phone_features = np.zeros((N, 52), dtype=np.float32)
    phone_embeddings = np.zeros((N, D), dtype=np.float32)
    phone_ids = np.array(target_ids, dtype=np.int64)
    if N == 0 or T == 0:
        return phone_features, phone_embeddings, phone_ids

    log_probs = log_softmax(ctc_logits, axis=-1).astype(np.float64)
    spans = ctc_viterbi_align(log_probs, target_ids, blank_id=BLANK_ID)
    gop_af = _compute_gop_af(log_probs, target_ids, blank_id=BLANK_ID)
    energy_db, f0_hz, voiced = _extract_energy_f0(rms_wav, T, sr=TARGET_SR, frame_ms=frame_ms)

    probs = np.exp(log_probs)
    non_blank_w = np.clip(1.0 - probs[:, BLANK_ID] - probs[:, SIL_ID], 1e-4, 1.0)
    phone_probs_39 = probs[:, PHONE_OFFSET : PHONE_OFFSET + 39]

    word_groups: List[List[int]] = []
    offset = 0
    for cnt in word_phone_counts:
        word_groups.append(list(range(offset, min(offset + cnt, N))))
        offset += cnt
    if offset < N:
        word_groups.append(list(range(offset, N)))

    for grp in word_groups:
        bt = len(grp)
        for pos_in_word, k in enumerate(grp):
            s, e = spans[k]
            qs = max(0, s - 1) if (e - s <= 1) else s
            qe = min(T, e + 1) if (e - s <= 1) else e
            tid = target_ids[k]
            p39_idx = max(0, min(38, tid - PHONE_OFFSET))

            es = max(0, min(T - 1, s))
            ee = max(es + 1, min(T, e))
            phone_embeddings[k] = np.mean(superb_frames[es:ee], axis=0)

            w_slice = non_blank_w[qs:qe]
            w_sum = max(float(np.sum(w_slice)), 1e-9)
            avg_p39 = np.sum(phone_probs_39[qs:qe] * w_slice[:, None], axis=0) / w_sum
            log_avg_p39 = np.log(np.clip(avg_p39, 1e-9, 1.0))
            phone_features[k, :39] = log_avg_p39.astype(np.float32)

            max_all = float(np.max(log_avg_p39))
            comp_vec = log_avg_p39.copy()
            comp_vec[p39_idx] = NEG_INF
            max_comp = float(np.max(comp_vec))

            lpr = float(log_avg_p39[p39_idx] - max_all)
            lpm = float(log_avg_p39[p39_idx] - max_comp)
            canon_prob = float(np.exp(np.max(log_probs[s:e, tid])))
            blank_ratio = float(np.mean(probs[s:e, BLANK_ID] > 0.7)) if e > s else 1.0
            g_af = float(gop_af[k])
            dur_ms = max(0.0, (e - s) * frame_ms)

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

    # Word-relative prosodic energy & F0 (indices 49, 50)
    for grp in word_groups:
        if not grp:
            continue
        ws = max(0, min(T - 1, spans[grp[0]][0]))
        we = max(ws + 1, min(T, spans[grp[-1]][1]))
        w_energy = float(np.mean(energy_db[ws:we]))
        w_v = f0_hz[ws:we][voiced[ws:we] > 0.5]
        w_f0 = float(np.median(w_v)) if len(w_v) > 0 else 0.0

        for k in grp:
            ps = max(0, min(T - 1, spans[k][0]))
            pe = max(ps + 1, min(T, spans[k][1]))
            de = float(np.mean(energy_db[ps:pe])) - w_energy
            p_v = f0_hz[ps:pe][voiced[ps:pe] > 0.5]
            df0 = 0.0
            if len(p_v) > 0 and w_f0 > 1.0:
                df0 = 12.0 * math.log2(max(float(np.median(p_v)), 1.0) / w_f0)
            phone_features[k, 49] = float(np.clip(de / 10.0, -3.0, 3.0))
            phone_features[k, 50] = float(np.clip(df0 / 6.0, -3.0, 3.0))

    return phone_features, phone_embeddings, phone_ids


def load_normalized_wav(audio_path: str, max_sec: float = 10.5) -> Tuple[np.ndarray, np.ndarray]:
    """Read audio -> 16kHz mono -> (rms_wav, z_wav) matching OpenGOP preprocessing."""
    wav, sr = sf.read(audio_path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1, dtype=np.float32)
    if sr != TARGET_SR:
        wav = resample_to_16k(wav, sr)
    max_samples = int(max_sec * TARGET_SR)
    if len(wav) > max_samples:
        wav = wav[:max_samples]
    return _rms_and_z_normalize(wav)
