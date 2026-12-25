"""Colab T4 GPU 2-Stage Trainer with Periodic Checkpointing & Seamless Auto-Resume.

Stage 1 (`stage1_encoder`):
  - Fine-tunes `HubertCtcSuperbEncoder` on mixed Speechocean762 + Educa VN-Kids audio with
    FP16 AMP, gradient checkpointing, gradient accumulation, and periodic checkpoint sync
    (by steps, by wall-clock minutes, and at every epoch end).
Stage 2 (`stage2_gopt`):
  - Extracts & caches exact 52-dim GOP/prosody features + 768-dim SUPERB embeddings using the
    best Stage-1 encoder, then trains `MiniGoptScorer` jointly on Speechocean762 gold labels
    + Educa utterance scores + feedback_miner weak-vs-good margin supervision.
  - Evaluates every epoch on Speechocean762 Test (Phone PCC, Kids Phone PCC, Err AUC) and
    Educa Valid (Utterance PCC, Spearman, Weak-vs-Good Phone Gap).
"""

from __future__ import annotations

import logging
import math
import random
import signal
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from phoneme_vn_kids.metrics import roc_auc_binary, safe_pearson, safe_spearman
from phoneme_vn_kids.opengop_engine import BLANK_ID
from phoneme_vn_kids.training.checkpoint_store import CheckpointManager
from phoneme_vn_kids.training.config import TrainingPipelineConfig
from phoneme_vn_kids.training.data_loader import (
    TrainingSample,
    build_gopt_features_single,
    load_normalized_wav,
)
from phoneme_vn_kids.training.model import (
    HubertCtcSuperbEncoder,
    MiniGoptScorer,
    compute_multitask_gopt_loss,
)
from phoneme_vn_kids.training.wandb_tracker import WandbTracker

logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# Stage 1: HuBERT-Base CTC + SUPERB Encoder Dataset & Trainer
# ==============================================================================

class AudioCtcDataset(Dataset):
    def __init__(self, samples: List[TrainingSample], max_audio_sec: float = 10.5) -> None:
        self.samples = samples
        self.max_audio_sec = max_audio_sec

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        _, z_wav = load_normalized_wav(s.audio_path, max_sec=self.max_audio_sec)
        return {
            "wav": torch.from_numpy(z_wav),
            "targets": torch.tensor(s.phone_ids, dtype=torch.long),
            "source": s.source,
        }


def _collate_ctc(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    wavs = [b["wav"] for b in batch]
    wav_lens = torch.tensor([len(w) for w in wavs], dtype=torch.long)
    max_len = int(wav_lens.max().item())
    padded_wav = torch.zeros((len(batch), max_len), dtype=torch.float32)
    attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, w in enumerate(wavs):
        padded_wav[i, : len(w)] = w
        attn_mask[i, : len(w)] = 1

    target_lens = torch.tensor([len(b["targets"]) for b in batch], dtype=torch.long)
    flat_targets = torch.cat([b["targets"] for b in batch], dim=0)
    return {
        "input_values": padded_wav,
        "attention_mask": attn_mask,
        "input_lengths": wav_lens,
        "targets": flat_targets,
        "target_lengths": target_lens,
    }


def _cosine_lr_lambda(current_step: int, warmup_steps: int, total_steps: int) -> float:
    if current_step < warmup_steps:
        return float(current_step + 1) / float(max(1, warmup_steps))
    progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))


def train_stage1_encoder(
    cfg: TrainingPipelineConfig,
    train_samples: List[TrainingSample],
    valid_samples: List[TrainingSample],
    ckpt_mgr: CheckpointManager,
    tracker: WandbTracker,
) -> Path:
    """Train or resume Stage 1 (`HubertCtcSuperbEncoder`) on Colab T4 with periodic checkpoints."""
    s1 = cfg.stage1_encoder
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_stage_dir = Path(cfg.work_dir) / "stage1_encoder"
    local_stage_dir.mkdir(parents=True, exist_ok=True)

    model = HubertCtcSuperbEncoder(
        backbone_repo=cfg.huggingface.base_backbone_repo,
        freeze_feature_extractor=s1.freeze_feature_extractor,
        freeze_transformer_layers=s1.freeze_transformer_layers,
        gradient_checkpointing=s1.gradient_checkpointing,
        spec_augment=s1.spec_augment,
    ).to(device)

    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and "ctc_head" not in n and "layer_weights" not in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and ("ctc_head" in n or "layer_weights" in n)]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": s1.learning_rate},
            {"params": head_params, "lr": s1.head_learning_rate},
        ],
        weight_decay=s1.weight_decay,
    )

    train_loader = DataLoader(
        AudioCtcDataset(train_samples, max_audio_sec=cfg.data.max_audio_sec),
        batch_size=s1.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        collate_fn=_collate_ctc,
        pin_memory=torch.cuda.is_available(),
    )
    valid_loader = DataLoader(
        AudioCtcDataset(valid_samples, max_audio_sec=cfg.data.max_audio_sec),
        batch_size=s1.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        collate_fn=_collate_ctc,
        pin_memory=torch.cuda.is_available(),
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / s1.grad_accum_steps))
    total_steps = steps_per_epoch * s1.epochs
    warmup_steps = int(total_steps * s1.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda st: _cosine_lr_lambda(st, warmup_steps, total_steps)
    )
    use_amp = s1.use_fp16 and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ctc_loss_fn = nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")

    # Auto-resume from MinIO or local/Drive pointer
    if cfg.checkpoint.auto_resume:
        ptr = ckpt_mgr.get_latest_pointer("stage1_encoder")
        if ptr is not None:
            resumed_file = ckpt_mgr.download_checkpoint(
                ptr.checkpoint_key, local_stage_dir / ptr.checkpoint_filename
            )
            state = torch.load(resumed_file, map_location=device, weights_only=False)
            ckpt_backbone = state.get("backbone_repo")
            if ckpt_backbone and ckpt_backbone != cfg.huggingface.base_backbone_repo:
                logger.warning(
                    "Checkpoint backbone '%s' differs from configured '%s' -> skipping incompatible resume and starting fresh!",
                    ckpt_backbone,
                    cfg.huggingface.base_backbone_repo,
                )
            else:
                model.load_state_dict(state["model_state_dict"])
                optimizer.load_state_dict(state["optimizer_state_dict"])
                scheduler.load_state_dict(state["scheduler_state_dict"])
                if "scaler_state_dict" in state and use_amp:
                    scaler.load_state_dict(state["scaler_state_dict"])
                start_epoch = int(state["epoch"])
                global_step = int(state["global_step"])
                best_val_loss = float(state.get("best_metric", float("inf")))
                logger.info(
                    "RESUMED Stage 1 from %s (epoch=%d, step=%d, best_val_ctc=%.4f)",
                    ptr.checkpoint_filename,
                    start_epoch,
                    global_step,
                    best_val_loss,
                )

    last_save_wall = time.monotonic()
    interrupted = {"flag": False}

    def _on_signal(signum, frame):
        logger.warning("Received signal %s — saving emergency Stage 1 checkpoint...", signum)
        interrupted["flag"] = True

    old_sigterm = signal.signal(signal.SIGTERM, _on_signal)

    def _save_ckpt(ep: int, step: int, tag: str, is_best: bool = False) -> None:
        nonlocal last_save_wall
        ckpt_path = local_stage_dir / f"stage1_ep{ep:02d}_step{step:06d}_{tag}.pt"
        torch.save(
            {
                "stage": "stage1_encoder",
                "epoch": ep,
                "global_step": step,
                "best_metric": best_val_loss,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "backbone_repo": cfg.huggingface.base_backbone_repo,
                "wandb_run_id": tracker.run_id,
            },
            ckpt_path,
        )
        ckpt_mgr.save_and_sync(
            ckpt_path,
            stage="stage1_encoder",
            epoch=ep,
            global_step=step,
            best_metric=best_val_loss,
            is_best=is_best,
            wandb_run_id=tracker.run_id,
        )
        last_save_wall = time.monotonic()

    try:
        for epoch in range(start_epoch, s1.epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            ema_loss: Optional[float] = None
            n_batches = 0

            pbar = tqdm(train_loader, desc=f"Stage1 Epoch {epoch + 1}/{s1.epochs}", leave=True)
            for b_idx, batch in enumerate(pbar):
                inp = batch["input_values"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                in_lens = batch["input_lengths"].to(device, non_blocking=True)
                targets = batch["targets"].to(device, non_blocking=True)
                tgt_lens = batch["target_lengths"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits, _ = model(inp, attention_mask=mask)
                    log_probs = torch.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # [T, B, V]
                    out_lens = model.get_output_lengths(in_lens)
                    loss = ctc_loss_fn(log_probs, targets, out_lens, tgt_lens)
                    loss_scaled = loss / s1.grad_accum_steps

                scaler.scale(loss_scaled).backward()
                cur_loss = float(loss.detach().item())
                running_loss += cur_loss
                ema_loss = cur_loss if ema_loss is None else (0.9 * ema_loss + 0.1 * cur_loss)
                n_batches += 1

                if (b_idx + 1) % s1.grad_accum_steps == 0 or (b_idx + 1) == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), s1.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1

                    avg_loss = running_loss / max(n_batches, 1)
                    pbar.set_postfix(
                        ema_ctc=f"{ema_loss:.4f}",
                        ep_ctc=f"{avg_loss:.4f}",
                        lr=f"{scheduler.get_last_lr()[0]:.2e}",
                    )
                    if global_step % 10 == 0:
                        tracker.log(
                            {
                                "stage1/train_ctc_ema": ema_loss,
                                "stage1/train_ctc_loss": avg_loss,
                                "stage1/lr": scheduler.get_last_lr()[0],
                                "stage1/epoch": epoch + (b_idx + 1) / len(train_loader),
                            },
                            step=global_step,
                        )

                    # Periodic checkpoint by step OR by elapsed wall-clock minutes
                    elapsed_min = (time.monotonic() - last_save_wall) / 60.0
                    hit_step = cfg.checkpoint.save_every_n_steps > 0 and (global_step % cfg.checkpoint.save_every_n_steps == 0)
                    hit_time = cfg.checkpoint.save_every_n_minutes > 0 and (elapsed_min >= cfg.checkpoint.save_every_n_minutes)
                    if hit_step or hit_time or interrupted["flag"]:
                        _save_ckpt(epoch, global_step, tag="periodic", is_best=False)
                        if interrupted["flag"]:
                            logger.warning("Stopped cleanly after emergency Stage 1 checkpoint.")
                            break

            if interrupted["flag"]:
                break

            # End-of-epoch validation
            model.eval()
            val_loss_sum = 0.0
            val_n = 0
            with torch.no_grad():
                for batch in valid_loader:
                    inp = batch["input_values"].to(device, non_blocking=True)
                    mask = batch["attention_mask"].to(device, non_blocking=True)
                    in_lens = batch["input_lengths"].to(device, non_blocking=True)
                    targets = batch["targets"].to(device, non_blocking=True)
                    tgt_lens = batch["target_lengths"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits, _ = model(inp, attention_mask=mask)
                        log_probs = torch.log_softmax(logits.float(), dim=-1).transpose(0, 1)
                        out_lens = model.get_output_lengths(in_lens)
                        vloss = ctc_loss_fn(log_probs, targets, out_lens, tgt_lens)
                    val_loss_sum += float(vloss.item())
                    val_n += 1

            val_ctc = val_loss_sum / max(val_n, 1)
            is_best = val_ctc < best_val_loss
            if is_best:
                best_val_loss = val_ctc

            logger.info(
                "Stage 1 Epoch %d/%d finished | train_ctc=%.4f | valid_ctc=%.4f (best=%.4f)",
                epoch + 1,
                s1.epochs,
                running_loss / max(n_batches, 1),
                val_ctc,
                best_val_loss,
            )
            tracker.log(
                {
                    "stage1/valid_ctc_loss": val_ctc,
                    "stage1/best_valid_ctc_loss": best_val_loss,
                    "stage1/epoch_done": epoch + 1,
                },
                step=global_step,
            )
            _save_ckpt(epoch + 1, global_step, tag="epoch", is_best=is_best)
    finally:
        signal.signal(signal.SIGTERM, old_sigterm)

    # Resolve best Stage 1 checkpoint locally
    ptr = ckpt_mgr.get_latest_pointer("stage1_encoder")
    if ptr is None:
        raise RuntimeError("Stage 1 finished without producing a checkpoint.")
    best_key = ptr.best_checkpoint_key or ptr.checkpoint_key
    best_local = local_stage_dir / "best_stage1.pt"
    return ckpt_mgr.download_checkpoint(best_key, best_local)


# ==============================================================================
# Stage 2: Feature Extraction Cache & Multi-Task Mini-GOPT Trainer
# ==============================================================================

def extract_or_load_gopt_feature_cache(
    *,
    encoder_ckpt_path: Path,
    samples: List[TrainingSample],
    cache_path: Path,
    backbone_repo: str,
    max_audio_sec: float = 10.5,
) -> List[Dict[str, Any]]:
    """Run Stage-1 adapted encoder once to cache exact 52-dim GOP + 768-dim SUPERB features."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        logger.info("Loading cached Stage-2 features from %s", cache_path)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = HubertCtcSuperbEncoder(
        backbone_repo=backbone_repo,
        freeze_feature_extractor=True,
        freeze_transformer_layers=0,
        gradient_checkpointing=False,
        spec_augment=False,
        load_pretrained_ctc_head=False,
    ).to(device)
    state = torch.load(encoder_ckpt_path, map_location=device, weights_only=False)
    sd = dict(state["model_state_dict"])
    if not hasattr(encoder.hubert, "masked_spec_embed"):
        sd.pop("hubert.masked_spec_embed", None)
    encoder.load_state_dict(sd, strict=True)
    encoder.eval()

    items: List[Dict[str, Any]] = []
    with torch.no_grad():
        for s in tqdm(samples, desc=f"Extract GOPT feats -> {cache_path.name}"):
            rms_wav, z_wav = load_normalized_wav(s.audio_path, max_sec=max_audio_sec)
            if len(z_wav) < 1600 or not s.canonical_phones:
                continue
            inp = torch.from_numpy(z_wav).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits, superb = encoder(inp)
            ctc_np = logits[0].float().cpu().numpy()
            sup_np = superb[0].float().cpu().numpy()
            pf, pe, pids = build_gopt_features_single(
                rms_wav=rms_wav,
                ctc_logits=ctc_np,
                superb_frames=sup_np,
                canonical_phones=s.canonical_phones,
                word_phone_counts=s.word_phone_counts,
            )
            items.append(
                {
                    "utt_id": s.utt_id,
                    "source": s.source,
                    "is_child": s.is_child,
                    "phone_features": pf.astype(np.float16),
                    "phone_embeddings": pe.astype(np.float16),
                    "phone_ids": pids.astype(np.int64),
                    "phone_scores_0_2": np.array(s.phone_scores_0_2, dtype=np.float32) if s.phone_scores_0_2 is not None else None,
                    "utt_scores_0_10": np.array(s.utt_scores_0_10, dtype=np.float32) if s.utt_scores_0_10 is not None else None,
                    "educa_score_10": float((s.educa_score_100 or 0.0) / 10.0),
                    "weak_phone_indices": list(s.weak_phone_indices),
                    "good_phone_indices": list(s.good_phone_indices),
                }
            )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(items, cache_path)
    logger.info("Cached %d utterances -> %s", len(items), cache_path)
    return items


class GoptFeatureDataset(Dataset):
    def __init__(self, items: List[Dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def _collate_gopt(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    B = len(batch)
    N_max = max(len(b["phone_ids"]) for b in batch)
    D = batch[0]["phone_embeddings"].shape[1]

    pf = torch.zeros((B, N_max, 52), dtype=torch.float32)
    pe = torch.zeros((B, N_max, D), dtype=torch.float32)
    pids = torch.zeros((B, N_max), dtype=torch.long)
    pmask = torch.zeros((B, N_max), dtype=torch.bool)
    tgt_phone = torch.zeros((B, N_max), dtype=torch.float32)
    tgt_utt = torch.zeros((B, 4), dtype=torch.float32)
    ed_score10 = torch.zeros((B,), dtype=torch.float32)
    is_so = torch.zeros((B,), dtype=torch.bool)
    weak_list: List[List[int]] = []
    good_list: List[List[int]] = []

    for i, b in enumerate(batch):
        n = len(b["phone_ids"])
        pf[i, :n] = torch.from_numpy(b["phone_features"].astype(np.float32))
        pe[i, :n] = torch.from_numpy(b["phone_embeddings"].astype(np.float32))
        pids[i, :n] = torch.from_numpy(b["phone_ids"])
        pmask[i, :n] = True
        if b["source"] == "speechocean762" and b["phone_scores_0_2"] is not None:
            is_so[i] = True
            tgt_phone[i, :n] = torch.from_numpy(b["phone_scores_0_2"][:n])
            if b["utt_scores_0_10"] is not None:
                tgt_utt[i] = torch.from_numpy(b["utt_scores_0_10"])
        else:
            ed_score10[i] = float(b["educa_score_10"])
        weak_list.append(b["weak_phone_indices"])
        good_list.append(b["good_phone_indices"])

    return {
        "phone_features": pf,
        "phone_embeddings": pe,
        "phone_ids": pids,
        "phone_mask": pmask,
        "is_so762": is_so,
        "target_phone": tgt_phone,
        "target_utt": tgt_utt,
        "educa_score_10": ed_score10,
        "weak_indices_list": weak_list,
        "good_indices_list": good_list,
        "is_child": [bool(b["is_child"]) for b in batch],
    }


@torch.no_grad()
def evaluate_gopt(
    scorer: MiniGoptScorer,
    so762_test_items: List[Dict[str, Any]],
    educa_valid_items: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, float]:
    """Compute Speechocean762 Phone PCC/Kids PCC/Err AUC + Educa Valid PCC/Weak-vs-Good Gap."""
    scorer.eval()
    metrics: Dict[str, float] = {}

    if so762_test_items:
        p_true, p_pred = [], []
        k_true, k_pred = [], []
        u_true, u_pred = [], []
        loader = DataLoader(GoptFeatureDataset(so762_test_items), batch_size=32, shuffle=False, collate_fn=_collate_gopt)
        for batch in loader:
            pp, pu = scorer(
                batch["phone_features"].to(device),
                batch["phone_embeddings"].to(device),
                batch["phone_ids"].to(device),
                src_key_padding_mask=(~batch["phone_mask"]).to(device),
            )
            pp_np = pp.cpu().numpy()
            pu_np = pu.cpu().numpy()
            pm_np = batch["phone_mask"].numpy()
            tp_np = batch["target_phone"].numpy()
            tu_np = batch["target_utt"].numpy()
            for i in range(len(batch["is_child"])):
                n = int(pm_np[i].sum())
                p_true.extend(tp_np[i, :n].tolist())
                p_pred.extend(pp_np[i, :n].tolist())
                if batch["is_child"][i]:
                    k_true.extend(tp_np[i, :n].tolist())
                    k_pred.extend(pp_np[i, :n].tolist())
                u_true.append(float(tu_np[i, 0]))
                u_pred.append(float(pu_np[i, 0]))

        metrics["so762/phone_pcc"] = round(safe_pearson(p_true, p_pred), 4)
        metrics["so762/kids_phone_pcc"] = round(safe_pearson(k_true, k_pred) if k_true else 0.0, 4)
        metrics["so762/utt_acc_pcc"] = round(safe_pearson(u_true, u_pred), 4)
        metrics["so762/err_auc"] = round(
            roc_auc_binary([1 if t <= 1.0 else 0 for t in p_true], [-p for p in p_pred]),
            4,
        )

    if educa_valid_items:
        e_true, e_pred = [], []
        gaps = []
        loader = DataLoader(GoptFeatureDataset(educa_valid_items), batch_size=32, shuffle=False, collate_fn=_collate_gopt)
        for batch in loader:
            pp, pu = scorer(
                batch["phone_features"].to(device),
                batch["phone_embeddings"].to(device),
                batch["phone_ids"].to(device),
                src_key_padding_mask=(~batch["phone_mask"]).to(device),
            )
            pp_np = pp.cpu().numpy()
            pu_np = pu.cpu().numpy()
            pm_np = batch["phone_mask"].numpy()
            es_np = batch["educa_score_10"].numpy()
            for i in range(len(es_np)):
                e_true.append(float(es_np[i]))
                e_pred.append(float(pu_np[i, 0]))
                n = int(pm_np[i].sum())
                w_idx = [j for j in batch["weak_indices_list"][i] if 0 <= j < n]
                g_idx = [j for j in batch["good_indices_list"][i] if 0 <= j < n]
                if w_idx and g_idx:
                    gaps.append(float(np.mean(pp_np[i, g_idx]) - np.mean(pp_np[i, w_idx])))

        metrics["educa_valid/utt_pcc"] = round(safe_pearson(e_true, e_pred), 4)
        metrics["educa_valid/utt_spearman"] = round(safe_spearman(e_true, e_pred), 4)
        metrics["educa_valid/good_minus_weak_gap"] = round(float(np.mean(gaps)) if gaps else 0.0, 4)

    # Composite selection metric prioritizing Kids Phone PCC + Educa valid correlation
    metrics["composite_score"] = round(
        0.55 * metrics.get("so762/kids_phone_pcc", 0.0)
        + 0.25 * metrics.get("so762/phone_pcc", 0.0)
        + 0.20 * max(0.0, metrics.get("educa_valid/utt_pcc", 0.0)),
        4,
    )
    return metrics


def train_stage2_gopt(
    cfg: TrainingPipelineConfig,
    stage1_best_ckpt: Path,
    so762_train: List[TrainingSample],
    so762_test: List[TrainingSample],
    educa_train: List[TrainingSample],
    educa_valid: List[TrainingSample],
    ckpt_mgr: CheckpointManager,
    tracker: WandbTracker,
    reset_stage2: bool = False,
) -> Tuple[Path, Dict[str, float]]:
    """Train or resume Stage 2 (`MiniGoptScorer`) with periodic checkpointing & auto-resume."""
    s2 = cfg.stage2_gopt
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_stage_dir = Path(cfg.work_dir) / "stage2_gopt"
    cache_dir = Path(cfg.work_dir) / "feature_cache"
    local_stage_dir.mkdir(parents=True, exist_ok=True)

    so_tr_items = extract_or_load_gopt_feature_cache(
        encoder_ckpt_path=stage1_best_ckpt,
        samples=so762_train,
        cache_path=cache_dir / "so762_train_feats.pt",
        backbone_repo=cfg.huggingface.base_backbone_repo,
        max_audio_sec=cfg.data.max_audio_sec,
    )
    so_te_items = extract_or_load_gopt_feature_cache(
        encoder_ckpt_path=stage1_best_ckpt,
        samples=so762_test,
        cache_path=cache_dir / "so762_test_feats.pt",
        backbone_repo=cfg.huggingface.base_backbone_repo,
        max_audio_sec=cfg.data.max_audio_sec,
    )
    ed_tr_items = extract_or_load_gopt_feature_cache(
        encoder_ckpt_path=stage1_best_ckpt,
        samples=educa_train,
        cache_path=cache_dir / "educa_train_feats.pt",
        backbone_repo=cfg.huggingface.base_backbone_repo,
        max_audio_sec=cfg.data.max_audio_sec,
    )
    ed_va_items = extract_or_load_gopt_feature_cache(
        encoder_ckpt_path=stage1_best_ckpt,
        samples=educa_valid,
        cache_path=cache_dir / "educa_valid_feats.pt",
        backbone_repo=cfg.huggingface.base_backbone_repo,
        max_audio_sec=cfg.data.max_audio_sec,
    )

    mixed_train = (so_tr_items * max(1, cfg.data.speechocean_repeat_factor)) + ed_tr_items
    train_loader = DataLoader(
        GoptFeatureDataset(mixed_train),
        batch_size=s2.batch_size,
        shuffle=True,
        collate_fn=_collate_gopt,
    )

    scorer = MiniGoptScorer(
        d_model=s2.d_model,
        nhead=s2.nhead,
        num_layers=s2.num_layers,
        dim_feedforward=s2.dim_feedforward,
        dropout=s2.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=s2.learning_rate, weight_decay=s2.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, s2.epochs), eta_min=1e-5)

    start_epoch = 0
    global_step = 0
    best_composite = -1.0
    best_metrics: Dict[str, float] = {}

    if cfg.checkpoint.auto_resume and not reset_stage2:
        ptr = ckpt_mgr.get_latest_pointer("stage2_gopt")
        if ptr is not None:
            resumed = ckpt_mgr.download_checkpoint(
                ptr.checkpoint_key, local_stage_dir / ptr.checkpoint_filename
            )
            state = torch.load(resumed, map_location=device, weights_only=False)
            scorer.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scheduler.load_state_dict(state["scheduler_state_dict"])
            start_epoch = int(state["epoch"])
            global_step = int(state["global_step"])
            best_composite = float(state.get("best_metric", -1.0))
            logger.info(
                "RESUMED Stage 2 from %s (epoch=%d, step=%d, best_composite=%.4f)",
                ptr.checkpoint_filename,
                start_epoch,
                global_step,
                best_composite,
            )

    last_save_wall = time.monotonic()

    for epoch in range(start_epoch, s2.epochs):
        scorer.train()
        loss_acc: Dict[str, float] = {}
        n_b = 0

        for batch in train_loader:
            pf = batch["phone_features"].to(device)
            pe = batch["phone_embeddings"].to(device)
            pids = batch["phone_ids"].to(device)
            pmask = batch["phone_mask"].to(device)

            pred_p, pred_u = scorer(pf, pe, pids, src_key_padding_mask=(~pmask))
            loss, ldict = compute_multitask_gopt_loss(
                pred_phone=pred_p,
                pred_utt=pred_u,
                phone_mask=pmask,
                is_so762=batch["is_so762"].to(device),
                target_phone=batch["target_phone"].to(device),
                target_utt=batch["target_utt"].to(device),
                educa_score_10=batch["educa_score_10"].to(device),
                weak_indices_list=batch["weak_indices_list"],
                good_indices_list=batch["good_indices_list"],
                w_so762_phone=s2.loss_w_so762_phone,
                w_so762_utt=s2.loss_w_so762_utt,
                w_educa_utt=s2.loss_w_educa_utt,
                w_educa_weak_margin=s2.loss_w_educa_weak_margin,
                w_educa_good_floor=s2.loss_w_educa_good_floor,
                margin_delta=s2.weak_margin_delta,
                weak_ceiling=s2.weak_phone_ceiling,
                good_floor=s2.good_phone_floor,
                high_score_utt_threshold=s2.high_score_utt_threshold,
                high_score_phone_floor=s2.high_score_phone_floor,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            optimizer.step()
            global_step += 1

            for k, v in ldict.items():
                loss_acc[k] = loss_acc.get(k, 0.0) + v
            n_b += 1

        scheduler.step()
        val_metrics = evaluate_gopt(scorer, so_te_items, ed_va_items, device=device)
        comp = val_metrics["composite_score"]
        is_best = comp > best_composite
        if is_best:
            best_composite = comp
            best_metrics = dict(val_metrics)

        log_payload = {f"stage2/{k}": v / max(n_b, 1) for k, v in loss_acc.items()}
        log_payload.update({f"stage2_eval/{k}": v for k, v in val_metrics.items()})
        log_payload["stage2/epoch"] = epoch + 1
        tracker.log(log_payload, step=100000 + global_step)

        logger.info(
            "Stage 2 Epoch %02d/%02d | loss=%.4f | SO762 Kids PCC=%.4f | Phone PCC=%.4f | AUC=%.4f | Educa PCC=%.4f | Gap=%.3f%s",
            epoch + 1,
            s2.epochs,
            loss_acc.get("loss_total", 0.0) / max(n_b, 1),
            val_metrics.get("so762/kids_phone_pcc", 0.0),
            val_metrics.get("so762/phone_pcc", 0.0),
            val_metrics.get("so762/err_auc", 0.0),
            val_metrics.get("educa_valid/utt_pcc", 0.0),
            val_metrics.get("educa_valid/good_minus_weak_gap", 0.0),
            "  [BEST]" if is_best else "",
        )

        # Save periodically (every 5 epochs, or on new best, or on final epoch, or elapsed time)
        elapsed_min = (time.monotonic() - last_save_wall) / 60.0
        should_save = (
            is_best
            or ((epoch + 1) % 5 == 0)
            or ((epoch + 1) == s2.epochs)
            or (elapsed_min >= cfg.checkpoint.save_every_n_minutes)
        )
        if should_save:
            ckpt_path = local_stage_dir / f"stage2_ep{epoch + 1:02d}_step{global_step:06d}.pt"
            torch.save(
                {
                    "stage": "stage2_gopt",
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "best_metric": best_composite,
                    "metrics": val_metrics,
                    "model_state_dict": scorer.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scorer_hparams": {
                        "d_model": s2.d_model,
                        "nhead": s2.nhead,
                        "num_layers": s2.num_layers,
                        "dim_feedforward": s2.dim_feedforward,
                        "dropout": s2.dropout,
                    },
                    "wandb_run_id": tracker.run_id,
                },
                ckpt_path,
            )
            ckpt_mgr.save_and_sync(
                ckpt_path,
                stage="stage2_gopt",
                epoch=epoch + 1,
                global_step=global_step,
                best_metric=best_composite,
                is_best=is_best,
                wandb_run_id=tracker.run_id,
            )
            last_save_wall = time.monotonic()

    ptr = ckpt_mgr.get_latest_pointer("stage2_gopt")
    if ptr is None:
        raise RuntimeError("Stage 2 finished without producing a checkpoint.")
    best_key = ptr.best_checkpoint_key or ptr.checkpoint_key
    best_local = local_stage_dir / "best_stage2.pt"
    return ckpt_mgr.download_checkpoint(best_key, best_local), best_metrics
