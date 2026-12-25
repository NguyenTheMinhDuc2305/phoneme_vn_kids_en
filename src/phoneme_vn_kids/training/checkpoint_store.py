"""Atomic periodic checkpoint & artifact store (MinIO S3 primary + Local/Google Drive fallback).

Ensures Colab T4 disconnects never lose training progress:
  - Uploads checkpoint `.pt` FIRST, then atomically writes `latest_<stage>.json` pointer so
    interrupted uploads never corrupt resume state.
  - Persists `wandb_run_id` inside the pointer so W&B seamlessly continues the same run.
  - Prunes old checkpoints beyond `keep_last_k` while always protecting `latest` and `best.pt`.
  - If MinIO placeholders are not configured yet, transparently operates on `fallback_local_dir`
    (e.g., Google Drive `/content/drive/MyDrive/phoneme_vn_kids_ckpts` or `/content/work/checkpoints`)
    using the exact same atomic pointer protocol.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

from phoneme_vn_kids.training.config import CheckpointConfig, MinioStorageConfig

logger = logging.getLogger(__name__)


def _s3_error_code(exc: Exception) -> str:
    resp = getattr(exc, "response", None)
    if isinstance(resp, dict):
        return str(resp.get("Error", {}).get("Code", ""))
    return ""


@dataclass
class CheckpointPointer:
    stage: str                          # "stage1_encoder" | "stage2_gopt"
    checkpoint_key: str
    checkpoint_filename: str
    epoch: int
    global_step: int
    best_metric: Optional[float] = None
    best_checkpoint_key: Optional[str] = None
    wandb_run_id: Optional[str] = None
    updated_at: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "CheckpointPointer":
        data = json.loads(text)
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid})


class CheckpointManager:
    """Unified MinIO (S3) + Local/Drive checkpoint manager for periodic saving & auto-resume."""

    def __init__(
        self,
        minio_cfg: MinioStorageConfig,
        ckpt_cfg: CheckpointConfig,
        s3_client: Any = None,
    ) -> None:
        self.minio_cfg = minio_cfg
        self.ckpt_cfg = ckpt_cfg
        self.prefix = minio_cfg.prefix.strip("/")
        self.local_root = Path(ckpt_cfg.fallback_local_dir)
        self.local_root.mkdir(parents=True, exist_ok=True)

        self.use_minio = False
        self.client = None

        if s3_client is not None:
            self.client = s3_client
            self.use_minio = True
        elif minio_cfg.is_configured():
            import boto3
            from botocore.config import Config as BotoConfig

            self.client = boto3.client(
                "s3",
                endpoint_url=minio_cfg.endpoint,
                aws_access_key_id=minio_cfg.access_key,
                aws_secret_access_key=minio_cfg.secret_key,
                region_name=minio_cfg.region,
                verify=minio_cfg.verify_ssl,
                config=BotoConfig(
                    signature_version="s3v4",
                    s3={"addressing_style": "path"},
                    retries={"max_attempts": 5, "mode": "standard"},
                ),
            )
            self.use_minio = True
            self._ensure_bucket()
            logger.info(
                "CheckpointManager active: MinIO s3://%s/%s",
                minio_cfg.bucket,
                self.prefix,
            )
        else:
            logger.warning(
                "MinIO credentials are placeholders or disabled -> using local/Drive checkpoint store: %s",
                self.local_root,
            )

    def _s3_key(self, *parts: str) -> str:
        cleaned = [p.strip("/") for p in parts if p and p.strip("/")]
        return "/".join([self.prefix, *cleaned]) if self.prefix else "/".join(cleaned)

    def _ensure_bucket(self) -> None:
        if not self.use_minio or self.client is None:
            return
        try:
            self.client.head_bucket(Bucket=self.minio_cfg.bucket)
        except Exception as exc:
            if _s3_error_code(exc) in {"404", "NoSuchBucket"}:
                logger.info("Creating MinIO bucket: %s", self.minio_cfg.bucket)
                self.client.create_bucket(Bucket=self.minio_cfg.bucket)
            else:
                raise

    def pointer_key(self, stage: str) -> str:
        return self._s3_key(f"latest_{stage}.json")

    def get_latest_pointer(self, stage: str) -> Optional[CheckpointPointer]:
        """Fetch latest checkpoint pointer for `stage` from MinIO (or local/Drive fallback)."""
        if self.use_minio and self.client is not None:
            try:
                resp = self.client.get_object(
                    Bucket=self.minio_cfg.bucket,
                    Key=self.pointer_key(stage),
                )
                return CheckpointPointer.from_json(resp["Body"].read().decode("utf-8"))
            except Exception as exc:
                if _s3_error_code(exc) in {"NoSuchKey", "404", "NotFound"}:
                    return None
                raise

        local_ptr = self.local_root / f"latest_{stage}.json"
        if not local_ptr.exists():
            return None
        return CheckpointPointer.from_json(local_ptr.read_text(encoding="utf-8"))

    def download_checkpoint(self, remote_key: str, dest_path: Path) -> Path:
        """Atomically fetch checkpoint file to `dest_path`."""
        dest_path = Path(dest_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest_path.with_suffix(dest_path.suffix + ".part")

        if self.use_minio and self.client is not None:
            logger.info("Downloading s3://%s/%s -> %s", self.minio_cfg.bucket, remote_key, dest_path)
            self.client.download_file(self.minio_cfg.bucket, remote_key, str(tmp))
            tmp.replace(dest_path)
            return dest_path

        src = Path(remote_key)
        if not src.exists():
            raise FileNotFoundError(f"Local checkpoint not found: {src}")
        if src.resolve() != dest_path.resolve():
            shutil.copy2(src, tmp)
            tmp.replace(dest_path)
        return dest_path

    def save_and_sync(
        self,
        local_ckpt_path: Path,
        *,
        stage: str,
        epoch: int,
        global_step: int,
        best_metric: Optional[float] = None,
        is_best: bool = False,
        wandb_run_id: Optional[str] = None,
    ) -> CheckpointPointer:
        """Upload checkpoint first, then atomically update `latest_<stage>.json` + prune old files."""
        local_ckpt_path = Path(local_ckpt_path)
        filename = local_ckpt_path.name
        prev = self.get_latest_pointer(stage)
        best_key = prev.best_checkpoint_key if prev else None
        now_iso = datetime.now(timezone.utc).isoformat()

        if self.use_minio and self.client is not None:
            ckpt_key = self._s3_key("checkpoints", stage, filename)
            logger.info("Uploading checkpoint %s -> s3://%s/%s", local_ckpt_path.name, self.minio_cfg.bucket, ckpt_key)
            self.client.upload_file(str(local_ckpt_path), self.minio_cfg.bucket, ckpt_key)

            if is_best:
                best_key = self._s3_key("checkpoints", stage, "best.pt")
                self.client.upload_file(str(local_ckpt_path), self.minio_cfg.bucket, best_key)

            ptr = CheckpointPointer(
                stage=stage,
                checkpoint_key=ckpt_key,
                checkpoint_filename=filename,
                epoch=epoch,
                global_step=global_step,
                best_metric=best_metric,
                best_checkpoint_key=best_key,
                wandb_run_id=wandb_run_id,
                updated_at=now_iso,
            )
            self.client.put_object(
                Bucket=self.minio_cfg.bucket,
                Key=self.pointer_key(stage),
                Body=ptr.to_json().encode("utf-8"),
                ContentType="application/json",
            )
            self._prune_minio(stage, protected={k for k in (ckpt_key, best_key) if k})
            # Clean up local temp checkpoint after safe remote sync so Colab disk stays lean
            local_ckpt_path.unlink(missing_ok=True)
            return ptr

        # Local / Google Drive fallback with atomic write
        stage_dir = self.local_root / stage
        stage_dir.mkdir(parents=True, exist_ok=True)
        dst = stage_dir / filename
        if local_ckpt_path.resolve() != dst.resolve():
            tmp = dst.with_suffix(".pt.part")
            shutil.copy2(local_ckpt_path, tmp)
            tmp.replace(dst)

        if is_best:
            best_dst = stage_dir / "best.pt"
            tmp_best = best_dst.with_suffix(".pt.part")
            shutil.copy2(dst, tmp_best)
            tmp_best.replace(best_dst)
            best_key = str(best_dst)

        ptr = CheckpointPointer(
            stage=stage,
            checkpoint_key=str(dst),
            checkpoint_filename=filename,
            epoch=epoch,
            global_step=global_step,
            best_metric=best_metric,
            best_checkpoint_key=best_key,
            wandb_run_id=wandb_run_id,
            updated_at=now_iso,
        )
        ptr_path = self.local_root / f"latest_{stage}.json"
        tmp_ptr = ptr_path.with_suffix(".json.part")
        tmp_ptr.write_text(ptr.to_json(), encoding="utf-8")
        tmp_ptr.replace(ptr_path)

        self._prune_local(stage_dir, protected={dst.name, "best.pt"})
        return ptr

    def _prune_minio(self, stage: str, protected: set[str]) -> List[str]:
        keep = self.ckpt_cfg.keep_last_k
        if keep < 0 or not self.use_minio or self.client is None:
            return []
        prefix = self._s3_key("checkpoints", stage) + "/"
        resp = self.client.list_objects_v2(Bucket=self.minio_cfg.bucket, Prefix=prefix)
        objs = [
            o for o in resp.get("Contents", [])
            if o["Key"].endswith(".pt") and o["Key"] not in protected
        ]
        objs.sort(key=lambda o: o["LastModified"], reverse=True)
        deleted: List[str] = []
        for obj in objs[keep:]:
            self.client.delete_object(Bucket=self.minio_cfg.bucket, Key=obj["Key"])
            deleted.append(obj["Key"])
        return deleted

    def _prune_local(self, stage_dir: Path, protected: set[str]) -> List[str]:
        keep = self.ckpt_cfg.keep_last_k
        if keep < 0:
            return []
        files = [
            p for p in stage_dir.glob("*.pt")
            if p.name not in protected
        ]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        deleted: List[str] = []
        for p in files[keep:]:
            p.unlink(missing_ok=True)
            deleted.append(p.name)
        return deleted

    def upload_directory(self, local_dir: Path, remote_subdir: str) -> List[str]:
        """Upload exported ONNX bundle directory to MinIO (or copy to fallback_local_dir)."""
        local_dir = Path(local_dir)
        uploaded: List[str] = []
        if self.use_minio and self.client is not None:
            for p in sorted(local_dir.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(local_dir).as_posix()
                key = self._s3_key(remote_subdir, rel)
                logger.info("Uploading ONNX artifact %s -> s3://%s/%s", p.name, self.minio_cfg.bucket, key)
                self.client.upload_file(str(p), self.minio_cfg.bucket, key)
                uploaded.append(key)
            return uploaded

        dst_dir = self.local_root / remote_subdir
        dst_dir.mkdir(parents=True, exist_ok=True)
        for p in sorted(local_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(local_dir)
            out = dst_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            if p.resolve() != out.resolve():
                shutil.copy2(p, out)
            uploaded.append(str(out))
        return uploaded
