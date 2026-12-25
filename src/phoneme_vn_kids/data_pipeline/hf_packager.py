"""Incremental paired-shard packager & STRICTLY PRIVATE Hugging Face Dataset uploader.

Follows the battle-tested incremental sharding architecture:
  - Packs ONLY `pack_status == 'unpacked'` clean clips per wave/batch starting at
    `registry.next_shard_index(split)` (`000000`, `000001`, ...), so earlier waves/batches
    are NEVER re-packed or overwritten on Hugging Face.
  - Per split (`train/`, `valid/`, `test/`), writes paired files:
      * `{split}/meta.{idx:06d}.jsonl.gz`  (gzip JSONL metadata + IPA-41 phones + feedback hints)
      * `{split}/audio.{idx:06d}.tar`      (16kHz mono 16-bit FLAC audio clips)
  - Strictly enforces `private=True` on the Hugging Face Dataset repository and aborts
    immediately if `info.private` is not True.
  - Authenticates using `HF_TOKEN2` (from env or workspace `.env`) without ever logging tokens.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from huggingface_hub import HfApi

from phoneme_vn_kids.data_pipeline.registry import CleaningRegistry

logger = logging.getLogger(__name__)


def resolve_hf_token(env_var: str = "HF_TOKEN2", explicit_token: Optional[str] = None) -> str:
    """Resolve HF token from CLI arg, environment variable, or workspace `.env` (never logged)."""
    if explicit_token:
        return explicit_token.strip()
    if os.getenv(env_var):
        return os.environ[env_var].strip()

    cur = Path(__file__).resolve()
    for parent in [Path.cwd(), *cur.parents]:
        env_file = parent / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == env_var:
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
    raise RuntimeError(f"Hugging Face token '{env_var}' not found in environment or .env.")


def resolve_hf_repo_id(
    repo_name_or_id: str = "phoneme-vn-kids-en-clean",
    *,
    token_env_var: str = "HF_TOKEN2",
    explicit_token: Optional[str] = None,
) -> str:
    if "/" in repo_name_or_id:
        return repo_name_or_id
    token = resolve_hf_token(env_var=token_env_var, explicit_token=explicit_token)
    who = HfApi(token=token).whoami()
    username = who.get("name")
    if not username:
        raise RuntimeError(f"Could not determine Hugging Face username from {token_env_var}.")
    return f"{username}/{repo_name_or_id}"


def package_unpacked_to_incremental_shards(
    registry: CleaningRegistry,
    *,
    batch_id: str,
    dataset_dir: Path,
    shard_out_dir: Path,
    shard_size: int = 1000,
    hf_repo: Optional[str] = None,
    hf_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Pack ONLY `unpacked` clean clips of `batch_id` into monotonic paired shards per split."""
    dataset_dir = Path(dataset_dir)
    shard_out_dir = Path(shard_out_dir)
    shard_out_dir.mkdir(parents=True, exist_ok=True)
    export_summary: Dict[str, Any] = {}

    for split in ("train", "valid", "test"):
        rows = registry.fetch_unpacked_kept(batch_id=batch_id, split=split)
        if not rows:
            continue

        split_dir = shard_out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        start_idx = registry.next_shard_index(split)
        cur_idx = start_idx
        total_sec_split = 0.0
        total_items_split = 0

        for offset in range(0, len(rows), shard_size):
            chunk = rows[offset : offset + shard_size]
            meta_gz_path = split_dir / f"meta.{cur_idx:06d}.jsonl.gz"
            audio_tar_path = split_dir / f"audio.{cur_idx:06d}.tar"

            packaged_ids: List[str] = []
            with gzip.open(meta_gz_path, "wt", encoding="utf-8") as mf, tarfile.open(
                audio_tar_path, "w"
            ) as tf:
                for r in chunk:
                    audio_path = dataset_dir / r["audio_relpath"]
                    if not audio_path.exists():
                        logger.warning("Missing FLAC for doc_id=%s: %s", r["doc_id"], audio_path)
                        continue

                    arcname = f"{r['doc_id']}.flac"
                    tf.add(str(audio_path), arcname=arcname)

                    extra = json.loads(r["meta_json"]) if r.get("meta_json") else {}
                    item = {
                        "utt_id": r["doc_id"],
                        "collection": r["collection"],
                        "speaker_hash": r["speaker_hash"],
                        "split": r["split"],
                        "batch_id": r["batch_id"],
                        "shard_idx": cur_idx,
                        "shard_member": arcname,
                        "question_id": r["question_id"],
                        "text": r["correct_text"],
                        "educa_score": r["educa_score"],
                        "score_bucket": r["score_bucket"],
                        "source_status": r["source_status"],
                        "audio_sha256": r["audio_sha256"],
                        "orig_sec": r["orig_sec"],
                        "duration_sec": r["trimmed_sec"],
                        "speech_ratio": r["speech_ratio"],
                        "n_vad_segs": r["n_vad_segs"],
                        "phones_per_sec": r["phones_per_sec"],
                        "mean_db": r["mean_db"],
                        "peak_db": r["peak_db"],
                        "snr_db": r["snr_db"],
                        "clip_ratio": r["clip_ratio"],
                        "ctc_match_ratio": r["ctc_match_ratio"],
                        "ctc_mean_gop": r["ctc_mean_gop"],
                        **extra,
                    }
                    mf.write(json.dumps(item, ensure_ascii=False) + "\n")
                    packaged_ids.append(r["doc_id"])
                    total_sec_split += float(r["trimmed_sec"] or 0.0)
                    total_items_split += 1

            if packaged_ids:
                registry.mark_packaged(packaged_ids, shard_idx=cur_idx)
                logger.info(
                    "Packed %s shard %06d: %d clips (%.2f MB tar)",
                    split,
                    cur_idx,
                    len(packaged_ids),
                    audio_tar_path.stat().st_size / (1024 * 1024),
                )
                cur_idx += 1
            else:
                meta_gz_path.unlink(missing_ok=True)
                audio_tar_path.unlink(missing_ok=True)

        if total_items_split > 0:
            end_idx = cur_idx - 1
            hours_split = round(total_sec_split / 3600.0, 4)
            registry.record_batch_export(
                batch_id=batch_id,
                split=split,
                shard_start_idx=start_idx,
                shard_end_idx=end_idx,
                num_items=total_items_split,
                total_hours=hours_split,
                hf_repo=hf_repo,
                hf_tag=hf_tag,
            )
            export_summary[split] = {
                "shard_start_idx": start_idx,
                "shard_end_idx": end_idx,
                "num_items": total_items_split,
                "hours": hours_split,
            }

    return export_summary


def _write_dataset_card(stage_dir: Path, cumulative_stats: Dict[str, Any], repo_id: str) -> None:
    by_sp = cumulative_stats.get("kept_by_split", {})
    tr_n = by_sp.get("train", {}).get("clips", 0)
    va_n = by_sp.get("valid", {}).get("clips", 0)
    te_n = by_sp.get("test", {}).get("clips", 0)
    card = f"""---
language:
- en
- vi
task_categories:
- automatic-speech-recognition
- audio-classification
tags:
- pronunciation-assessment
- phoneme-scoring
- vietnamese-learners
- children-speech
- ipa
pretty_name: Educa VN-Kids English Phoneme Pronunciation Dataset (Private)
---

# {repo_id} (PRIVATE)

Cleaned Vietnamese children's English read-aloud dataset prepared from `educa_freetrial_v2.ft_ispeak_audio`
for training CPU-only ONNX phoneme pronunciation assessment models (`phoneme_vn_kids`).

## Cumulative Dataset Summary
- **Phonetic Alphabet:** `41-symbol International US-IPA (ʃ, ŋ, oʊ, ɛ, ʌ/ə, ɜːr/ər)`
- **Speaker-Disjoint Split (`SHA-256(profile_id)`):**
  - `train`: **{tr_n}** utterances
  - `valid`: **{va_n}** utterances
  - `test`: **{te_n}** utterances
- **Total Clean Duration:** **{cumulative_stats.get('kept_total_hours', 0.0):.3f} hours** ({cumulative_stats.get('kept_total_sec', 0.0):.1f} s)
- **Unique Anonymized Speakers:** `{cumulative_stats.get('kept_unique_speakers', 0)}`
- **Unique Prompts (`correct_text`):** `{cumulative_stats.get('kept_unique_prompts', 0)}`

## Anti-Duplication & Incremental Storage
1. **4-Layer Deduplication:** `doc_id` (PK in `registry.sqlite`, including rejected/failed docs), normalized `url_hash`, decoded 16kHz PCM `audio_sha256`, and invariant speaker-disjoint split (`SHA-256(profile_id)`).
2. **Incremental Paired Shards:** Each wave/batch appends new shards (`000000`, `000001`, ...) per split without re-packing or overwriting older shards.

## Repository Layout
- `train/meta.<XXXXXX>.jsonl.gz` + `train/audio.<XXXXXX>.tar`
- `valid/meta.<XXXXXX>.jsonl.gz` + `valid/audio.<XXXXXX>.tar`
- `test/meta.<XXXXXX>.jsonl.gz` + `test/audio.<XXXXXX>.tar`
- `gold_annotation/vn_kids_gold_template_<batch_id>.csv`: Ready-to-annotate CSV for teachers to label `test` split phonemes (0/1/2)
- `audit_report_<batch_id>.json`: Complete cleaning & rejection audit statistics per batch
"""
    (stage_dir / "README.md").write_text(card, encoding="utf-8")


def upload_wave_shards_to_private_hf(
    shard_stage_dir: Path,
    *,
    repo_name_or_id: str = "phoneme-vn-kids-en-clean",
    token_env_var: str = "HF_TOKEN2",
    explicit_token: Optional[str] = None,
    batch_id: str = "v1_clean",
    audit_report: Dict[str, Any],
    gold_csv_path: Optional[Path] = None,
    create_tag: Optional[str] = None,
) -> Dict[str, str]:
    """Upload ONLY the staged incremental shards to a STRICTLY PRIVATE HF Dataset repo."""
    shard_stage_dir = Path(shard_stage_dir)
    token = resolve_hf_token(env_var=token_env_var, explicit_token=explicit_token)
    api = HfApi(token=token)

    repo_id = resolve_hf_repo_id(
        repo_name_or_id, token_env_var=token_env_var, explicit_token=token
    )

    # Strictly enforce private=True!
    logger.info("Ensuring PRIVATE Hugging Face Dataset repo exists: %s", repo_id)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    if not getattr(info, "private", False):
        raise RuntimeError(
            f"SAFETY ABORT: Repo '{repo_id}' is NOT private! Refusing to upload student audio."
        )

    # Write batch audit report, dataset card, and optional gold template into staging folder
    (shard_stage_dir / f"audit_report_{batch_id}.json").write_text(
        json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cum = audit_report.get("cumulative_summary") or audit_report
    _write_dataset_card(shard_stage_dir, cum, repo_id)

    if gold_csv_path is not None and gold_csv_path.exists():
        dst = shard_stage_dir / "gold_annotation" / gold_csv_path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(gold_csv_path.read_bytes())

    commit_info = api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(shard_stage_dir),
        commit_message=f"Add cleaned Educa VN-Kids incremental shards ({batch_id}, private)",
    )
    commit_sha = getattr(commit_info, "oid", "") or ""

    if create_tag:
        api.create_tag(
            repo_id=repo_id,
            repo_type="dataset",
            tag=create_tag,
            exist_ok=True,
        )
        logger.info("Tagged PRIVATE HF dataset %s with %s", repo_id, create_tag)

    return {
        "repo_id": repo_id,
        "private": "true",
        "url": f"https://huggingface.co/datasets/{repo_id}",
        "commit_sha": commit_sha,
        "tag": create_tag or "",
    }
