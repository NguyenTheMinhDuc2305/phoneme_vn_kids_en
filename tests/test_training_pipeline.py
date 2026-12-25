"""Unit tests for the Colab T4 training pipeline, periodic MinIO/local checkpointing,
paired tar-shard loader, W&B placeholder handling, and notebook validation."""

from __future__ import annotations

import gzip
import io
import json
import py_compile
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import soundfile as sf

from phoneme_vn_kids.audio import TARGET_SR
from phoneme_vn_kids.training.checkpoint_store import CheckpointManager
from phoneme_vn_kids.training.config import (
    CheckpointConfig,
    MinioStorageConfig,
    load_training_config,
)
from phoneme_vn_kids.training.data_loader import load_unpacked_educa_dir
from phoneme_vn_kids.training.wandb_tracker import WandbTracker


class _FakeS3Client:
    """In-memory mock S3/MinIO client for testing atomic checkpoint upload, resume, and pruning."""

    def __init__(self) -> None:
        self.buckets: set[str] = set()
        self.objects: Dict[tuple[str, str], tuple[bytes, datetime]] = {}

    def head_bucket(self, Bucket: str) -> None:
        if Bucket not in self.buckets:
            err = RuntimeError("NoSuchBucket")
            err.response = {"Error": {"Code": "404"}}  # type: ignore[attr-defined]
            raise err

    def create_bucket(self, Bucket: str) -> None:
        self.buckets.add(Bucket)

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str = "") -> None:
        self.buckets.add(Bucket)
        self.objects[(Bucket, Key)] = (bytes(Body), datetime.now(timezone.utc))

    def get_object(self, Bucket: str, Key: str) -> Dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            err = RuntimeError("NoSuchKey")
            err.response = {"Error": {"Code": "NoSuchKey"}}  # type: ignore[attr-defined]
            raise err
        data, _ = self.objects[(Bucket, Key)]
        return {"Body": io.BytesIO(data)}

    def upload_file(self, Filename: str, Bucket: str, Key: str) -> None:
        self.put_object(Bucket, Key, Path(Filename).read_bytes())

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:
        data, _ = self.objects[(Bucket, Key)]
        Path(Filename).write_bytes(data)

    def list_objects_v2(self, Bucket: str, Prefix: str) -> Dict[str, Any]:
        contents = [
            {"Key": k, "LastModified": ts}
            for (b, k), (_, ts) in self.objects.items()
            if b == Bucket and k.startswith(Prefix)
        ]
        return {"Contents": contents}

    def delete_object(self, Bucket: str, Key: str) -> None:
        self.objects.pop((Bucket, Key), None)


def test_training_config_env_expansion_and_secret_redaction(monkeypatch):
    monkeypatch.setenv("EXPERIMENT_NAME", "exp_test_t4")
    monkeypatch.setenv("MINIO_ENDPOINT", "https://s3.example.org")
    monkeypatch.setenv("MINIO_ACCESS_KEY", "my_ak")
    monkeypatch.setenv("MINIO_SECRET_KEY", "my_sk")
    monkeypatch.setenv("MINIO_BUCKET", "my_bucket")

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "train_hubert_gopt_t4.yaml"
    cfg = load_training_config(cfg_path)
    assert cfg.experiment_name == "exp_test_t4"
    assert cfg.minio.is_configured()
    assert cfg.huggingface.educa_dataset_repo == "NgTMDuc/phoneme-vn-kids-en-clean"
    assert cfg.huggingface.base_backbone_repo == "Peacockery/hubert-base-phoneme-en"
    assert cfg.stage1_encoder.batch_size == 8
    assert cfg.stage1_encoder.grad_accum_steps == 2
    assert cfg.stage1_encoder.use_fp16 is True

    safe = cfg.to_safe_dict()
    assert safe["minio"]["access_key"] == "***"
    assert safe["minio"]["secret_key"] == "***"


def test_minio_checkpoint_manager_atomic_resume_and_pruning(tmp_path: Path):
    fake_s3 = _FakeS3Client()
    m_cfg = MinioStorageConfig(
        enabled=True,
        endpoint="https://s3.example.org",
        access_key="ak",
        secret_key="sk",
        bucket="phoneme-bucket",
        prefix="exp1",
    )
    c_cfg = CheckpointConfig(
        auto_resume=True,
        fallback_local_dir=str(tmp_path / "fallback"),
        keep_last_k=2,
    )
    mgr = CheckpointManager(m_cfg, c_cfg, s3_client=fake_s3)
    assert mgr.use_minio
    assert mgr.get_latest_pointer("stage1_encoder") is None

    # Save 4 periodic checkpoints; step 200 is best
    for step, is_best in [(100, False), (200, True), (300, False), (400, False)]:
        p = tmp_path / f"ckpt_{step}.pt"
        p.write_bytes(f"weights_step_{step}".encode("utf-8"))
        time.sleep(0.01)
        mgr.save_and_sync(
            p,
            stage="stage1_encoder",
            epoch=step // 100,
            global_step=step,
            best_metric=1.0 / step,
            is_best=is_best,
            wandb_run_id="wb_run_abc",
        )

    ptr = mgr.get_latest_pointer("stage1_encoder")
    assert ptr is not None
    assert ptr.global_step == 400
    assert ptr.wandb_run_id == "wb_run_abc"
    assert ptr.best_checkpoint_key == "exp1/checkpoints/stage1_encoder/best.pt"

    # Resume download latest & best
    dl_latest = mgr.download_checkpoint(ptr.checkpoint_key, tmp_path / "dl" / "latest.pt")
    assert dl_latest.read_bytes() == b"weights_step_400"
    dl_best = mgr.download_checkpoint(ptr.best_checkpoint_key, tmp_path / "dl" / "best.pt")
    assert dl_best.read_bytes() == b"weights_step_200"

    # Verify old checkpoints were pruned (keep_last_k=2 + protected latest & best)
    remaining = [
        k for (_, k) in fake_s3.objects
        if k.startswith("exp1/checkpoints/stage1_encoder/") and k.endswith(".pt")
    ]
    assert "exp1/checkpoints/stage1_encoder/best.pt" in remaining
    assert "exp1/checkpoints/stage1_encoder/ckpt_400.pt" in remaining
    assert "exp1/checkpoints/stage1_encoder/ckpt_100.pt" not in remaining


def test_local_fallback_checkpoint_manager_and_wandb_placeholder(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "YOUR_WANDB_API_KEY")
    m_cfg = MinioStorageConfig(enabled=True, endpoint="https://minio.your-domain.com", access_key="YOUR_KEY", secret_key="YOUR_SECRET")
    assert not m_cfg.is_configured()

    c_cfg = CheckpointConfig(fallback_local_dir=str(tmp_path / "drive_ckpts"), keep_last_k=2)
    mgr = CheckpointManager(m_cfg, c_cfg)
    assert not mgr.use_minio

    p = tmp_path / "s2_ep01.pt"
    p.write_bytes(b"gopt_weights")
    ptr = mgr.save_and_sync(p, stage="stage2_gopt", epoch=1, global_step=50, best_metric=0.72, is_best=True)
    assert mgr.get_latest_pointer("stage2_gopt").global_step == 50
    assert (tmp_path / "drive_ckpts" / "stage2_gopt" / "best.pt").exists()

    # W&B skips gracefully on placeholder key
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "train_hubert_gopt_t4.yaml"
    tracker = WandbTracker(load_training_config(cfg_path))
    assert tracker.run is None
    tracker.log({"loss": 0.5}, step=1)
    tracker.finish()


def test_unpack_educa_paired_shards_into_training_samples(tmp_path: Path):
    shard_root = tmp_path / "shards"
    (shard_root / "train").mkdir(parents=True)
    wav = np.zeros(TARGET_SR, dtype=np.float32)
    flac_src = tmp_path / "doc1.flac"
    sf.write(str(flac_src), wav, TARGET_SR, format="FLAC", subtype="PCM_16")

    with tarfile.open(shard_root / "train" / "audio.000000.tar", "w") as tf:
        tf.add(str(flac_src), arcname="doc1.flac")
    with gzip.open(shard_root / "train" / "meta.000000.jsonl.gz", "wt", encoding="utf-8") as mf:
        mf.write(
            json.dumps(
                {
                    "utt_id": "doc1",
                    "shard_member": "doc1.flac",
                    "text": "No thanks",
                    "duration_sec": 1.0,
                    "educa_score": 65.0,
                    "words": ["no", "thanks"],
                    "word_phone_counts": [2, 5],
                    "canonical_arpabet": ["N", "OW1", "TH", "AE1", "NG", "K", "S"],
                    "weak_phone_indices": [6],
                    "good_phone_indices": [0, 1],
                }
            )
            + "\n"
        )

    splits = load_unpacked_educa_dir(shard_root, tmp_path / "unpacked", splits=("train",))
    assert len(splits["train"]) == 1
    sample = splits["train"][0]
    assert sample.source == "educa"
    assert sample.weak_phone_indices == [6]
    assert sample.good_phone_indices == [0, 1]
    assert len(sample.phone_ids) == 7
    assert Path(sample.audio_path).exists()


def test_colab_notebook_valid_placeholders_and_python_syntax():
    proj_root = Path(__file__).resolve().parents[1]
    nb_path = proj_root / "notebooks" / "colab_train_t4.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["metadata"]["colab"]["gpuType"] == "T4"
    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    # Verify all required placeholders exist and no real tokens leaked
    for expected in ("YOUR_HF_TOKEN2", "YOUR_MINIO_ACCESS_KEY", "YOUR_MINIO_SECRET_KEY", "YOUR_WANDB_API_KEY", "NgTMDuc/phoneme-vn-kids-en-clean"):
        assert expected in all_src
    assert "hf_" not in all_src  # No real HF token prefix

    # Syntax-check every training module + CLI script
    py_files = list((proj_root / "src" / "phoneme_vn_kids" / "training").glob("*.py")) + [
        proj_root / "scripts" / "train_colab.py"
    ]
    for f in py_files:
        py_compile.compile(str(f), doraise=True)
