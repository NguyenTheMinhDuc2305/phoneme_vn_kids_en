"""Weights & Biases tracker with automatic run_id resume across Colab T4 restarts."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

from phoneme_vn_kids.training.config import TrainingPipelineConfig

logger = logging.getLogger(__name__)


class WandbTracker:
    """Thin standalone W&B wrapper that skips gracefully when placeholders are not filled."""

    def __init__(self, cfg: TrainingPipelineConfig, resume_run_id: Optional[str] = None) -> None:
        self.cfg = cfg
        self.run = None
        self.run_id: Optional[str] = resume_run_id

        api_key = os.getenv("WANDB_API_KEY", "").strip()
        if not cfg.wandb.enabled:
            logger.info("W&B disabled in config.")
            return
        if not api_key or api_key.startswith("YOUR_"):
            logger.warning("WANDB_API_KEY not configured (placeholder/empty) -> skipping W&B logging.")
            return

        import wandb

        wandb.login(key=api_key, relogin=True)
        self.run = wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity or None,
            name=cfg.wandb.run_name,
            id=resume_run_id,
            resume="allow",
            tags=cfg.wandb.tags,
            config=cfg.to_safe_dict(),
        )
        self.run_id = self.run.id
        logger.info(
            "W&B tracking active: project=%s run_id=%s resumed=%s",
            cfg.wandb.project,
            self.run_id,
            bool(resume_run_id),
        )

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if self.run is not None:
            self.run.log(metrics, step=step)

    def log_summary(self, summary: Dict[str, Any]) -> None:
        if self.run is not None:
            for k, v in summary.items():
                self.run.summary[k] = v

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
            self.run = None
