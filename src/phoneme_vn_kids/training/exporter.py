"""Export trained HuBERT-Base + Mini-GOPT checkpoints to Selective INT8 ONNX for CPU inference.

Produces a drop-in bundle directly compatible with `phoneme_vn_kids.opengop_engine.OpenGopOnnxEngine`:
  - `encoder_ctc_superb_int8.onnx` (~116-125 MB, MatMul/Gemm QUInt8, Conv1d FP32)
  - `mini_gopt_scorer.onnx`        (~1.2 MB FP32)
  - `model_config.json`            (includes 41-symbol standard International US-IPA metadata)
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from phoneme_vn_kids.converter import quantize_onnx_selective_int8
from phoneme_vn_kids.ipa_standard import STANDARD_US_IPA_41
from phoneme_vn_kids.opengop_engine import OpenGopOnnxEngine, PHONES_39, VOCAB_SIZE
from phoneme_vn_kids.registry import ModelSpec
from phoneme_vn_kids.training.checkpoint_store import CheckpointManager
from phoneme_vn_kids.training.config import TrainingPipelineConfig
from phoneme_vn_kids.training.data_loader import TrainingSample, load_normalized_wav
from phoneme_vn_kids.training.model import (
    HubertCtcSuperbEncoder,
    HubertCtcSuperbOnnxWrapper,
    MiniGoptOnnxWrapper,
    MiniGoptScorer,
)

logger = logging.getLogger(__name__)


def export_trained_bundle_to_onnx(
    *,
    cfg: TrainingPipelineConfig,
    stage1_ckpt_path: Path,
    stage2_ckpt_path: Path,
    out_dir: Path,
    ckpt_mgr: Optional[CheckpointManager] = None,
    sample_for_cpu_check: Optional[TrainingSample] = None,
) -> Dict[str, Any]:
    """Export Stage-1 encoder (Selective INT8) + Stage-2 Mini-GOPT (FP32) and verify on CPU ORT."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opset = cfg.export_onnx.opset_version

    # 1. Load & export Stage-1 Encoder (FP32 -> Selective INT8)
    s1_state = torch.load(stage1_ckpt_path, map_location="cpu", weights_only=False)
    backbone_repo = s1_state.get("backbone_repo") or cfg.huggingface.base_backbone_repo
    encoder = HubertCtcSuperbEncoder(
        backbone_repo=backbone_repo,
        freeze_feature_extractor=True,
        freeze_transformer_layers=0,
        gradient_checkpointing=False,
        spec_augment=False,
    )
    encoder.load_state_dict(s1_state["model_state_dict"])
    encoder.eval()

    enc_wrapper = HubertCtcSuperbOnnxWrapper(encoder).eval()
    fp32_enc_path = out_dir / "encoder_ctc_superb_fp32.onnx"
    dummy_wav = torch.randn(1, 32000, dtype=torch.float32)

    logger.info("Exporting Stage-1 HuBERT-Base CTC+SUPERB encoder -> %s (opset=%d)", fp32_enc_path, opset)
    with torch.no_grad():
        torch.onnx.export(
            enc_wrapper,
            (dummy_wav,),
            str(fp32_enc_path),
            input_names=["input_values"],
            output_names=["ctc_logits", "superb_frames"],
            dynamic_axes={
                "input_values": {0: "batch", 1: "num_samples"},
                "ctc_logits": {0: "batch", 1: "num_frames"},
                "superb_frames": {0: "batch", 1: "num_frames"},
            },
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    final_enc_name = fp32_enc_path.name
    if cfg.export_onnx.quantize_selective_int8:
        int8_enc_path = out_dir / "encoder_ctc_superb_int8.onnx"
        logger.info("Applying Selective INT8 quantization (MatMul/Gemm QUInt8, Conv1d FP32)...")
        quantize_onnx_selective_int8(fp32_enc_path, int8_enc_path, verify_parity=True)
        final_enc_name = int8_enc_path.name

    # 2. Load & export Stage-2 Mini-GOPT Scorer (FP32, ~1.2 MB)
    s2_state = torch.load(stage2_ckpt_path, map_location="cpu", weights_only=False)
    hp = s2_state.get("scorer_hparams") or {}
    scorer = MiniGoptScorer(
        d_model=int(hp.get("d_model", cfg.stage2_gopt.d_model)),
        nhead=int(hp.get("nhead", cfg.stage2_gopt.nhead)),
        num_layers=int(hp.get("num_layers", cfg.stage2_gopt.num_layers)),
        dim_feedforward=int(hp.get("dim_feedforward", cfg.stage2_gopt.dim_feedforward)),
        dropout=0.0,
    )
    scorer.load_state_dict(s2_state["model_state_dict"])
    scorer.eval()

    gopt_wrapper = MiniGoptOnnxWrapper(scorer).eval()
    gopt_onnx_path = out_dir / "mini_gopt_scorer.onnx"
    dummy_pf = torch.randn(1, 16, 52, dtype=torch.float32)
    dummy_pe = torch.randn(1, 16, encoder.hidden_size, dtype=torch.float32)
    dummy_pids = torch.randint(3, VOCAB_SIZE, (1, 16), dtype=torch.int64)

    logger.info("Exporting Stage-2 Mini-GOPT scorer -> %s", gopt_onnx_path)
    with torch.no_grad():
        torch.onnx.export(
            gopt_wrapper,
            (dummy_pf, dummy_pe, dummy_pids),
            str(gopt_onnx_path),
            input_names=["phone_features", "phone_embeddings", "phone_ids"],
            output_names=["phone_scores", "utt_scores"],
            dynamic_axes={
                "phone_features": {0: "batch", 1: "num_phones"},
                "phone_embeddings": {0: "batch", 1: "num_phones"},
                "phone_ids": {0: "batch", 1: "num_phones"},
                "phone_scores": {0: "batch", 1: "num_phones"},
                "utt_scores": {0: "batch"},
            },
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    # 3. Write model_config.json matching OpenGopOnnxEngine + IPA-41 inventory
    model_cfg = {
        "contract": "opengop_v1",
        "experiment_name": cfg.experiment_name,
        "backbone_repo": backbone_repo,
        "encoder_onnx": final_enc_name,
        "mini_gopt_onnx": gopt_onnx_path.name,
        "frame_ms": 20.0,
        "hidden_dim": encoder.hidden_size,
        "vocab_size": VOCAB_SIZE,
        "phones_39": PHONES_39,
        "ipa_standard_41": STANDARD_US_IPA_41,
        "stage2_val_metrics": s2_state.get("metrics", {}),
    }
    (out_dir / "model_config.json").write_text(
        json.dumps(model_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Remove giant FP32 encoder before upload if INT8 succeeded to keep bundle lean (~126 MB)
    if cfg.export_onnx.quantize_selective_int8 and (out_dir / "encoder_ctc_superb_int8.onnx").exists():
        fp32_enc_path.unlink(missing_ok=True)

    # 4. CPU ONNX Runtime smoke check via OpenGopOnnxEngine
    cpu_check: Dict[str, Any] = {}
    spec = ModelSpec(
        key=cfg.experiment_name,
        display_name=cfg.experiment_name,
        engine_type="opengop",
        hf_repo="local",
        onnx_filename=final_enc_name,
        vocab_filename="model_config.json",
        phone_format="arpabet",
        quantization="selective_int8" if cfg.export_onnx.quantize_selective_int8 else "fp32",
        license="Apache-2.0",
    )
    engine = OpenGopOnnxEngine(spec, out_dir, num_threads=cfg.export_onnx.cpu_eval_threads)
    if sample_for_cpu_check is not None:
        rms_wav, _ = load_normalized_wav(sample_for_cpu_check.audio_path, max_sec=cfg.data.max_audio_sec)
        res = engine.score_utterance(
            wav=rms_wav,
            duration_sec=sample_for_cpu_check.duration_sec,
            canonical_phones=sample_for_cpu_check.canonical_phones,
            words=sample_for_cpu_check.words,
            word_phone_counts=sample_for_cpu_check.word_phone_counts,
        )
        cpu_check = {
            "sample_text": sample_for_cpu_check.text,
            "model_size_mb": res.model_size_mb,
            "encoder_ms": round(res.encoder_ms, 2),
            "total_ms": round(res.total_ms, 2),
            "rtf": round(res.rtf, 4),
            "sentence_score_100": res.sentence_score_100,
            "num_phones": len(res.phoneme_results),
        }
        logger.info("CPU ONNX Runtime verification PASSED: %s", cpu_check)

    # 5. Upload ONNX bundle to MinIO (if enabled) and/or Private HF Model repo (if configured)
    minio_keys: List[str] = []
    if ckpt_mgr is not None and cfg.export_onnx.upload_to_minio:
        minio_keys = ckpt_mgr.upload_directory(out_dir, remote_subdir=f"onnx_bundle/{cfg.experiment_name}")

    hf_model_url = ""
    if cfg.huggingface.push_onnx_to_hf and cfg.huggingface.output_model_repo:
        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN") or os.getenv("HF_TOKEN2")
        if token and not token.startswith("YOUR_"):
            api = HfApi(token=token)
            repo_id = cfg.huggingface.output_model_repo
            api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
            info = api.repo_info(repo_id=repo_id, repo_type="model")
            if not getattr(info, "private", False):
                raise RuntimeError(f"SAFETY ABORT: Output HF model repo '{repo_id}' is not private!")
            api.upload_folder(
                folder_path=str(out_dir),
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload Selective INT8 ONNX bundle ({cfg.experiment_name})",
            )
            hf_model_url = f"https://huggingface.co/{repo_id}"
            logger.info("Uploaded PRIVATE ONNX bundle -> %s", hf_model_url)

    summary = {
        "bundle_dir": str(out_dir),
        "encoder_onnx": final_enc_name,
        "mini_gopt_onnx": gopt_onnx_path.name,
        "cpu_check": cpu_check,
        "minio_uploaded_files": len(minio_keys),
        "hf_model_url": hf_model_url,
    }
    (out_dir / "export_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
