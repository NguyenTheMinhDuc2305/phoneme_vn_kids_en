#!/usr/bin/env python3
"""Colab T4 Training & Selective INT8 ONNX Export CLI for `phoneme_vn_kids`.

Usage on Google Colab T4:
    python scripts/train_colab.py --config configs/train_hubert_gopt_t4.yaml --stage all
    python scripts/train_colab.py --config configs/train_hubert_gopt_t4.yaml --stage stage1
    python scripts/train_colab.py --config configs/train_hubert_gopt_t4.yaml --stage stage2
    python scripts/train_colab.py --config configs/train_hubert_gopt_t4.yaml --stage export
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from phoneme_vn_kids.training.checkpoint_store import CheckpointManager
from phoneme_vn_kids.training.config import load_training_config
from phoneme_vn_kids.training.data_loader import (
    load_speechocean762_samples,
    unpack_educa_hf_shards,
)
from phoneme_vn_kids.training.exporter import export_trained_bundle_to_onnx
from phoneme_vn_kids.training.trainer import (
    seed_everything,
    train_stage1_encoder,
    train_stage2_gopt,
)
from phoneme_vn_kids.training.wandb_tracker import WandbTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("train_colab")


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab T4 Trainer for phoneme_vn_kids (HuBERT-Base + Mini-GOPT)")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "train_hubert_gopt_t4.yaml",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "stage1", "stage2", "export"],
        default="all",
        help="Which pipeline stage(s) to run",
    )
    parser.add_argument(
        "--reset-stage2",
        action="store_true",
        help="Start Stage 2 fresh from epoch 0 (reusing Stage 1 best checkpoint & feature cache)",
    )
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    seed_everything(cfg.seed)

    work_dir = Path(cfg.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    ckpt_mgr = CheckpointManager(cfg.minio, cfg.checkpoint)

    # Recover prior W&B run_id from latest checkpoint pointer if auto-resuming across Colab sessions
    resume_wandb_id = None
    if cfg.checkpoint.auto_resume:
        for st_name in ("stage2_gopt", "stage1_encoder"):
            ptr = ckpt_mgr.get_latest_pointer(st_name)
            if ptr and ptr.wandb_run_id:
                resume_wandb_id = ptr.wandb_run_id
                break

    tracker = WandbTracker(cfg, resume_run_id=resume_wandb_id)

    try:
        # 1. Prepare datasets (Private Educa VN-Kids + Public Speechocean762)
        educa_splits = unpack_educa_hf_shards(
            repo_id=cfg.huggingface.educa_dataset_repo,
            local_dir=work_dir / "data" / "educa_vn_kids",
            revision=cfg.huggingface.educa_dataset_revision,
        )
        so762_splits = load_speechocean762_samples(
            cache_dir=work_dir / "data" / "speechocean762",
            repo_id=cfg.huggingface.speechocean_dataset_repo,
        )

        educa_train = educa_splits.get("train", [])
        educa_valid = educa_splits.get("valid", [])
        educa_test = educa_splits.get("test", [])
        so_train = so762_splits.get("train", [])
        so_test = so762_splits.get("test", [])

        logger.info(
            "Datasets ready | Educa(train=%d, valid=%d, test=%d) | SO762(train=%d, test=%d)",
            len(educa_train),
            len(educa_valid),
            len(educa_test),
            len(so_train),
            len(so_test),
        )

        # 2. Stage 1: HuBERT-Base CTC + SUPERB Encoder adaptation
        stage1_best_ckpt = work_dir / "stage1_encoder" / "best_stage1.pt"
        if args.stage in ("all", "stage1") and cfg.stage1_encoder.enabled:
            # Use higher-scoring Educa clips + all Speechocean762 train for clean CTC alignment adaptation
            educa_ctc_train = [
                s for s in educa_train if (s.educa_score_100 or 0.0) >= cfg.data.educa_min_score_for_ctc
            ]
            s1_train = (so_train * max(1, cfg.data.speechocean_repeat_factor)) + educa_ctc_train
            s1_valid = educa_valid + so_test[:200]
            logger.info("Stage 1 CTC mix: %d train (%d SO762 + %d Educa>=%.0f), %d valid",
                        len(s1_train), len(so_train), len(educa_ctc_train), cfg.data.educa_min_score_for_ctc, len(s1_valid))
            stage1_best_ckpt = train_stage1_encoder(
                cfg=cfg,
                train_samples=s1_train,
                valid_samples=s1_valid,
                ckpt_mgr=ckpt_mgr,
                tracker=tracker,
                reset_stage2=args.reset_stage2,
            )
        elif not stage1_best_ckpt.exists():
            ptr1 = ckpt_mgr.get_latest_pointer("stage1_encoder")
            if ptr1 is None:
                raise RuntimeError("No Stage 1 checkpoint found. Run `--stage stage1` first.")
            ckpt_mgr.download_checkpoint(ptr1.best_checkpoint_key or ptr1.checkpoint_key, stage1_best_ckpt)

        # 3. Stage 2: Mini-GOPT Multi-Task Scorer (Speechocean762 gold + Educa utterance & feedback hints)
        stage2_best_ckpt = work_dir / "stage2_gopt" / "best_stage2.pt"
        if args.stage in ("all", "stage2") and cfg.stage2_gopt.enabled:
            stage2_best_ckpt, best_metrics = train_stage2_gopt(
                cfg=cfg,
                stage1_best_ckpt=stage1_best_ckpt,
                so762_train=so_train,
                so762_test=so_test,
                educa_train=educa_train,
                educa_valid=educa_valid,
                ckpt_mgr=ckpt_mgr,
                tracker=tracker,
                reset_stage2=args.reset_stage2,
            )
            tracker.log_summary(best_metrics)
            print("\n=== STAGE 2 BEST METRICS ===")
            print(json.dumps(best_metrics, indent=2, ensure_ascii=False))
        elif args.stage == "export" and not stage2_best_ckpt.exists():
            ptr2 = ckpt_mgr.get_latest_pointer("stage2_gopt")
            if ptr2 is None:
                raise RuntimeError("No Stage 2 checkpoint found. Run `--stage stage2` first.")
            ckpt_mgr.download_checkpoint(ptr2.best_checkpoint_key or ptr2.checkpoint_key, stage2_best_ckpt)

        # 4. Export Selective INT8 ONNX Bundle for CPU Runtime
        if args.stage in ("all", "export") and cfg.export_onnx.enabled:
            sample_check = educa_test[0] if educa_test else (so_test[0] if so_test else None)
            export_dir = work_dir / "onnx_export" / cfg.experiment_name
            summary = export_trained_bundle_to_onnx(
                cfg=cfg,
                stage1_ckpt_path=stage1_best_ckpt,
                stage2_ckpt_path=stage2_best_ckpt,
                out_dir=export_dir,
                ckpt_mgr=ckpt_mgr,
                sample_for_cpu_check=sample_check,
            )
            tracker.log_summary({f"onnx/{k}": v for k, v in summary.get("cpu_check", {}).items()})
            print("\n=== SELECTIVE INT8 ONNX EXPORT SUMMARY ===")
            print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
