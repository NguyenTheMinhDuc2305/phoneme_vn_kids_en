"""Thread-safe SQLite registry for incremental sharding, resume, and 4-layer deduplication.

Design patterns (standalone inside `phoneme_vn_kids`):
  1. `documents` table tracks EVERY scanned MongoDB `_id` (kept, rejected, or failed) so
     future waves/batches never re-download or re-process seen records.
  2. Multi-key deduplication:
       - `doc_id` PRIMARY KEY
       - `url_hash` (SHA-256 of normalized audio URL)
       - `audio_sha256` (SHA-256 of decoded 16kHz PCM audio bytes)
       - `deterministic_split(speaker_id)` (invariant speaker-disjoint 90/5/5 split)
  3. `batches` table tracks monotonic per-split shard indices (`shard_start_idx..shard_end_idx`)
     so incremental waves/batches append `000001`, `000002`, ... without overwriting or
     re-uploading previous shards.
"""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

SPLIT_SALT = "phoneme_vn_kids_v1"


def hash_speaker(raw_speaker_id: str, salt: str = SPLIT_SALT) -> str:
    """Anonymize student profile_id into a stable 16-hex SHA-256 speaker hash."""
    return hashlib.sha256(f"{salt}:spk:{raw_speaker_id.strip()}".encode("utf-8")).hexdigest()[:16]


def hash_url(url: str) -> str:
    """Normalize and hash media URL (ignoring query signatures if any) for URL dedup."""
    base = url.strip().split("?", 1)[0].lower()
    return hashlib.sha256(base.encode("utf-8")).hexdigest()[:24]


def deterministic_split(raw_speaker_id: str, salt: str = SPLIT_SALT) -> str:
    """Speaker-disjoint deterministic split: 5% test, 5% valid, 90% train."""
    digest = hashlib.sha256(f"{salt}:split:{raw_speaker_id.strip()}".encode("utf-8")).hexdigest()
    bucket = int(digest, 16) % 100
    if bucket < 5:
        return "test"
    if bucket < 10:
        return "valid"
    return "train"


def score_bucket_label(score: Optional[float]) -> str:
    if score is None or score <= 0:
        return "zero_or_none"
    if score < 40.0:
        return "low_1_39"
    if score < 65.0:
        return "mid_40_64"
    if score < 85.0:
        return "good_65_84"
    return "high_85_100"


class CleaningRegistry:
    """Thread-safe local SQLite state tracker for crash-safe waves & incremental HF sharding."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA busy_timeout=30000;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    collection TEXT NOT NULL,
                    speaker_hash TEXT NOT NULL,
                    split TEXT NOT NULL,
                    question_id TEXT,
                    correct_text TEXT,
                    educa_score REAL,
                    score_bucket TEXT,
                    source_status TEXT,
                    url_hash TEXT,
                    audio_sha256 TEXT,
                    status TEXT NOT NULL,
                    reject_reason TEXT,
                    orig_sec REAL,
                    trimmed_sec REAL,
                    speech_ratio REAL,
                    n_vad_segs INTEGER,
                    phones_per_sec REAL,
                    mean_db REAL,
                    peak_db REAL,
                    snr_db REAL,
                    clip_ratio REAL,
                    ctc_match_ratio REAL,
                    ctc_mean_gop REAL,
                    audio_relpath TEXT,
                    meta_json TEXT,
                    pack_status TEXT NOT NULL DEFAULT 'unpacked',
                    shard_idx INTEGER,
                    batch_id TEXT,
                    updated_at REAL
                );

                CREATE TABLE IF NOT EXISTS batches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    split TEXT NOT NULL,
                    shard_start_idx INTEGER NOT NULL,
                    shard_end_idx INTEGER NOT NULL,
                    num_items INTEGER NOT NULL,
                    total_hours REAL NOT NULL,
                    hf_repo TEXT,
                    hf_tag TEXT,
                    commit_sha TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_docs_status ON documents(status);
                CREATE INDEX IF NOT EXISTS idx_docs_split ON documents(split);
                CREATE INDEX IF NOT EXISTS idx_docs_pack ON documents(batch_id, split, status, pack_status);
                CREATE INDEX IF NOT EXISTS idx_docs_url_hash ON documents(url_hash);
                CREATE INDEX IF NOT EXISTS idx_docs_audio_sha ON documents(audio_sha256);
                """
            )

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def seen_doc_ids(self) -> Set[str]:
        with self._lock:
            rows = self.conn.execute("SELECT doc_id FROM documents").fetchall()
            return {r["doc_id"] for r in rows}

    def seen_url_hashes(self) -> Set[str]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT url_hash FROM documents WHERE url_hash IS NOT NULL AND url_hash != ''"
            ).fetchall()
            return {r["url_hash"] for r in rows}

    def seen_audio_hashes(self) -> Set[str]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT audio_sha256 FROM documents WHERE audio_sha256 IS NOT NULL AND audio_sha256 != ''"
            ).fetchall()
            return {r["audio_sha256"] for r in rows}

    def kept_counts_by_prompt(self, batch_id: Optional[str] = None) -> Dict[str, int]:
        with self._lock:
            if batch_id:
                rows = self.conn.execute(
                    "SELECT correct_text, COUNT(*) AS cnt FROM documents WHERE status = 'clean_kept' AND batch_id = ? GROUP BY correct_text",
                    (batch_id,),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT correct_text, COUNT(*) AS cnt FROM documents WHERE status = 'clean_kept' GROUP BY correct_text"
                ).fetchall()
            return {str(r["correct_text"]): int(r["cnt"]) for r in rows}

    def kept_counts_by_speaker(self, batch_id: Optional[str] = None) -> Dict[str, int]:
        with self._lock:
            if batch_id:
                rows = self.conn.execute(
                    "SELECT speaker_hash, COUNT(*) AS cnt FROM documents WHERE status = 'clean_kept' AND batch_id = ? GROUP BY speaker_hash",
                    (batch_id,),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT speaker_hash, COUNT(*) AS cnt FROM documents WHERE status = 'clean_kept' GROUP BY speaker_hash"
                ).fetchall()
            return {str(r["speaker_hash"]): int(r["cnt"]) for r in rows}

    def kept_count(self, batch_id: Optional[str] = None) -> int:
        with self._lock:
            if batch_id:
                row = self.conn.execute(
                    "SELECT COUNT(*) AS cnt FROM documents WHERE status = 'clean_kept' AND batch_id = ?",
                    (batch_id,),
                ).fetchone()
            else:
                row = self.conn.execute(
                    "SELECT COUNT(*) AS cnt FROM documents WHERE status = 'clean_kept'"
                ).fetchone()
            return int(row["cnt"]) if row else 0

    def upsert_document(self, record: Dict[str, Any]) -> None:
        rec = dict(record)
        rec.setdefault("score_bucket", score_bucket_label(rec.get("educa_score")))
        rec.setdefault("pack_status", "unpacked")
        rec["updated_at"] = time.time()
        cols = list(rec.keys())
        placeholders = ", ".join("?" for _ in cols)
        updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "doc_id")
        sql = (
            f"INSERT INTO documents ({', '.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT(doc_id) DO UPDATE SET {updates}"
        )
        with self._lock, self.conn:
            self.conn.execute(sql, [rec[c] for c in cols])

    def next_shard_index(self, split: str) -> int:
        """Monotonic next shard index for incremental packaging (never overwrites prior shards)."""
        with self._lock:
            row = self.conn.execute(
                "SELECT MAX(shard_end_idx) AS max_idx FROM batches WHERE split = ?",
                (split,),
            ).fetchone()
            if row is None or row["max_idx"] is None:
                return 0
            return int(row["max_idx"]) + 1

    def fetch_unpacked_kept(self, batch_id: str, split: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT * FROM documents
                WHERE batch_id = ? AND split = ? AND status = 'clean_kept' AND pack_status = 'unpacked'
                ORDER BY doc_id ASC
                """,
                (batch_id, split),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_packaged(self, doc_ids: List[str], shard_idx: int) -> None:
        if not doc_ids:
            return
        now = time.time()
        with self._lock, self.conn:
            self.conn.executemany(
                "UPDATE documents SET pack_status = 'packaged', shard_idx = ?, updated_at = ? WHERE doc_id = ?",
                [(shard_idx, now, did) for did in doc_ids],
            )

    def fetch_packaged_audio_relpaths(self, batch_id: str) -> List[str]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT audio_relpath FROM documents WHERE batch_id = ? AND pack_status = 'packaged' AND audio_relpath != ''",
                (batch_id,),
            ).fetchall()
            return [str(r["audio_relpath"]) for r in rows]

    def record_batch_export(
        self,
        *,
        batch_id: str,
        split: str,
        shard_start_idx: int,
        shard_end_idx: int,
        num_items: int,
        total_hours: float,
        hf_repo: Optional[str] = None,
        hf_tag: Optional[str] = None,
        commit_sha: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self.conn:
            self.conn.execute(
                """
                INSERT INTO batches (
                    batch_id, split, shard_start_idx, shard_end_idx,
                    num_items, total_hours, hf_repo, hf_tag, commit_sha, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_id,
                    split,
                    shard_start_idx,
                    shard_end_idx,
                    num_items,
                    total_hours,
                    hf_repo,
                    hf_tag,
                    commit_sha or "",
                    now,
                ),
            )

    def get_all_documents(self, batch_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if batch_id:
                rows = self.conn.execute(
                    "SELECT * FROM documents WHERE batch_id = ? ORDER BY doc_id ASC",
                    (batch_id,),
                ).fetchall()
            else:
                rows = self.conn.execute("SELECT * FROM documents ORDER BY doc_id ASC").fetchall()
            return [dict(r) for r in rows]

    def get_kept_records(self, batch_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if batch_id:
                rows = self.conn.execute(
                    "SELECT * FROM documents WHERE status = 'clean_kept' AND batch_id = ? ORDER BY split, doc_id",
                    (batch_id,),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT * FROM documents WHERE status = 'clean_kept' ORDER BY split, doc_id"
                ).fetchall()
            return [dict(r) for r in rows]

    def summary_stats(self, batch_id: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            where = "WHERE batch_id = ?" if batch_id else ""
            and_batch = "AND batch_id = ?" if batch_id else ""
            params = (batch_id,) if batch_id else ()

            by_status = {
                str(r["status"]): int(r["cnt"])
                for r in self.conn.execute(
                    f"SELECT status, COUNT(*) AS cnt FROM documents {where} GROUP BY status",
                    params,
                ).fetchall()
            }
            by_reason = {
                str(r["reason"]): int(r["cnt"])
                for r in self.conn.execute(
                    f"SELECT COALESCE(reject_reason, 'none') AS reason, COUNT(*) AS cnt FROM documents WHERE status != 'clean_kept' {and_batch} GROUP BY reject_reason",
                    params,
                ).fetchall()
            }
            by_split = {
                str(r["split"]): {
                    "clips": int(r["cnt"]),
                    "hours": round(float(r["sec"]) / 3600.0, 4),
                    "speakers": int(r["spks"]),
                }
                for r in self.conn.execute(
                    f"""
                    SELECT split, COUNT(*) AS cnt, COALESCE(SUM(trimmed_sec), 0.0) AS sec,
                           COUNT(DISTINCT speaker_hash) AS spks
                    FROM documents
                    WHERE status = 'clean_kept' {and_batch}
                    GROUP BY split
                    """,
                    params,
                ).fetchall()
            }
            by_score_bucket_kept = {
                str(r["score_bucket"]): int(r["cnt"])
                for r in self.conn.execute(
                    f"SELECT COALESCE(score_bucket, 'unknown') AS score_bucket, COUNT(*) AS cnt FROM documents WHERE status = 'clean_kept' {and_batch} GROUP BY score_bucket",
                    params,
                ).fetchall()
            }
            by_score_bucket_total = {
                str(r["score_bucket"]): int(r["cnt"])
                for r in self.conn.execute(
                    f"SELECT COALESCE(score_bucket, 'unknown') AS score_bucket, COUNT(*) AS cnt FROM documents {where} GROUP BY score_bucket",
                    params,
                ).fetchall()
            }
            tot = self.conn.execute(
                f"""
                SELECT COUNT(*) AS n_kept,
                       COALESCE(SUM(trimmed_sec), 0.0) AS tot_sec,
                       COALESCE(SUM(orig_sec), 0.0) AS tot_orig_sec,
                       COUNT(DISTINCT speaker_hash) AS n_spk,
                       COUNT(DISTINCT correct_text) AS n_prompt
                FROM documents
                WHERE status = 'clean_kept' {and_batch}
                """,
                params,
            ).fetchone()

            total_scanned = sum(by_status.values())
            n_kept = int(tot["n_kept"])
            return {
                "batch_id": batch_id or "ALL",
                "total_scanned": total_scanned,
                "kept_clips": n_kept,
                "keep_rate": round(n_kept / max(total_scanned, 1), 4),
                "by_status": by_status,
                "by_reject_reason": by_reason,
                "kept_by_split": by_split,
                "kept_by_score_bucket": by_score_bucket_kept,
                "scanned_by_score_bucket": by_score_bucket_total,
                "kept_total_orig_sec": round(float(tot["tot_orig_sec"]), 2),
                "kept_total_sec": round(float(tot["tot_sec"]), 2),
                "kept_total_hours": round(float(tot["tot_sec"]) / 3600.0, 4),
                "kept_unique_speakers": int(tot["n_spk"]),
                "kept_unique_prompts": int(tot["n_prompt"]),
            }

    def snapshot_copy(self, dest_path: Path) -> Path:
        """Create a consistent SQLite backup copy safe for archiving/uploading."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(".sqlite.tmp")
        with self._lock:
            dst_conn = sqlite3.connect(str(tmp_path))
            try:
                self.conn.backup(dst_conn)
            finally:
                dst_conn.close()
        shutil.move(str(tmp_path), str(dest_path))
        return dest_path
