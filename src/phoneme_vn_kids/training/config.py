"""Configuration loader with `${ENV_VAR:-default}` expansion for Colab T4 training."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def _expand_env_value(val: Any) -> Any:
    if isinstance(val, str):
        def _repl(match: re.Match) -> str:
            var_name = match.group(1)
            default_val = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default_val)

        expanded = _ENV_PATTERN.sub(_repl, val)
        low = expanded.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return expanded
    if isinstance(val, dict):
        return {k: _expand_env_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_expand_env_value(v) for v in val]
    return val


@dataclass
class HuggingFaceConfig:
    educa_dataset_repo: str = "NgTMDuc/phoneme-vn-kids-en-clean"
    educa_dataset_revision: str = "v1-3000"
    speechocean_dataset_repo: str = "mispeech/speechocean762"
    base_backbone_repo: str = "Peacockery/hubert-base-phoneme-en"


@dataclass
class MinioStorageConfig:
    enabled: bool = True
    endpoint: str = "https://minio.your-domain.com"
    access_key: str = "YOUR_MINIO_ACCESS_KEY"
    secret_key: str = "YOUR_MINIO_SECRET_KEY"
    bucket: str = "phoneme"
    prefix: str = "phoneme-vn-kids-v1-warm"
    region: str = "us-east-1"
    verify_ssl: bool = True

    def is_configured(self) -> bool:
        if not self.enabled:
            return False
        bad = ("YOUR_", "your-domain.com", "")
        for val in (self.endpoint, self.access_key, self.secret_key, self.bucket):
            s = str(val or "").strip()
            if not s or any(tok in s for tok in ("YOUR_", "your-domain.com")):
                return False
        return True


@dataclass
class WandbConfig:
    enabled: bool = True
    project: str = "phoneme-vn-kids"
    entity: str = ""
    run_name: str = "hubert-base-minigopt-t4-v1"
    tags: List[str] = field(default_factory=lambda: ["hubert-base", "mini-gopt", "vn-kids"])


@dataclass
class CheckpointConfig:
    auto_resume: bool = True
    fallback_local_dir: str = "/content/work/checkpoints"
    save_every_n_steps: int = 100
    save_every_n_minutes: float = 15.0
    keep_last_k: int = 0


@dataclass
class DataConfig:
    sample_rate: int = 16000
    max_audio_sec: float = 10.5
    educa_min_score_for_ctc: float = 60.0
    speechocean_repeat_factor: int = 1
    num_workers: int = 2


@dataclass
class Stage1EncoderConfig:
    enabled: bool = True
    epochs: int = 6
    batch_size: int = 8
    grad_accum_steps: int = 2
    learning_rate: float = 3e-5
    head_learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    freeze_feature_extractor: bool = True
    freeze_transformer_layers: int = 2
    gradient_checkpointing: bool = True
    use_fp16: bool = True
    spec_augment: bool = True
    eval_every_n_epochs: int = 1


@dataclass
class Stage2GoptConfig:
    enabled: bool = True
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.15
    loss_w_so762_phone: float = 1.0
    loss_w_so762_utt: float = 0.35
    loss_w_educa_utt: float = 0.25
    loss_w_educa_weak_margin: float = 0.35
    loss_w_educa_good_floor: float = 0.45
    weak_margin_delta: float = 0.50
    weak_phone_ceiling: float = 1.25
    good_phone_floor: float = 1.75
    high_score_utt_threshold: float = 8.5
    high_score_phone_floor: float = 1.70


@dataclass
class ExportOnnxConfig:
    enabled: bool = True
    opset_version: int = 17
    quantize_selective_int8: bool = True
    upload_to_minio: bool = True
    cpu_eval_threads: int = 4


@dataclass
class TrainingPipelineConfig:
    experiment_name: str = "phoneme-vn-kids-hubert-gopt-v1"
    seed: int = 42
    work_dir: str = "/content/work"
    huggingface: HuggingFaceConfig = field(default_factory=HuggingFaceConfig)
    minio: MinioStorageConfig = field(default_factory=MinioStorageConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    data: DataConfig = field(default_factory=DataConfig)
    stage1_encoder: Stage1EncoderConfig = field(default_factory=Stage1EncoderConfig)
    stage2_gopt: Stage2GoptConfig = field(default_factory=Stage2GoptConfig)
    export_onnx: ExportOnnxConfig = field(default_factory=ExportOnnxConfig)

    def to_safe_dict(self) -> Dict[str, Any]:
        """Return config dict with secrets redacted (safe for W&B & JSON logs)."""
        d = asdict(self)
        if "minio" in d:
            d["minio"]["access_key"] = "***"
            d["minio"]["secret_key"] = "***"
        return d


def load_training_config(yaml_path: str | Path) -> TrainingPipelineConfig:
    raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
    expanded = _expand_env_value(raw)

    def _build(cls, section_name: str):
        sec = expanded.get(section_name) or {}
        valid_fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in sec.items() if k in valid_fields})

    return TrainingPipelineConfig(
        experiment_name=str(expanded.get("experiment_name", "phoneme-vn-kids-hubert-gopt-v1")),
        seed=int(expanded.get("seed", 42)),
        work_dir=str(expanded.get("work_dir", "/content/work")),
        huggingface=_build(HuggingFaceConfig, "huggingface"),
        minio=_build(MinioStorageConfig, "minio"),
        wandb=_build(WandbConfig, "wandb"),
        checkpoint=_build(CheckpointConfig, "checkpoint"),
        data=_build(DataConfig, "data"),
        stage1_encoder=_build(Stage1EncoderConfig, "stage1_encoder"),
        stage2_gopt=_build(Stage2GoptConfig, "stage2_gopt"),
        export_onnx=_build(ExportOnnxConfig, "export_onnx"),
    )
