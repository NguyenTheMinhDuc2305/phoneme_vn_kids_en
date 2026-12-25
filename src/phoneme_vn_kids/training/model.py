"""PyTorch HuBERT-Base CTC+SUPERB Encoder & Mini-GOPT Multi-Task Scorer.

100% compatible with our CPU ONNX Runtime `OpenGopOnnxEngine` contract:
  - `HubertCtcSuperbEncoder(input_values)` -> `(ctc_logits [B, T, 42], superb_frames [B, T, 768])`
  - `MiniGoptScorer(phone_features [B, N, 52], phone_embeddings [B, N, 768], phone_ids [B, N])`
      -> `(phone_scores [B, N], utt_scores [B, 4])`
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from phoneme_vn_kids.opengop_engine import VOCAB_SIZE


class HubertCtcSuperbEncoder(nn.Module):
    """Unified HuBERT-Base encoder outputting CTC logits (42) + SUPERB weighted frame embeddings (768)."""

    def __init__(
        self,
        backbone_repo: str = "facebook/hubert-base-ls960",
        vocab_size: int = VOCAB_SIZE,
        freeze_feature_extractor: bool = True,
        freeze_transformer_layers: int = 4,
        gradient_checkpointing: bool = True,
        spec_augment: bool = True,
    ) -> None:
        super().__init__()
        from transformers import HubertModel

        self.backbone_repo = backbone_repo
        self.vocab_size = vocab_size
        self.hubert = HubertModel.from_pretrained(backbone_repo)
        self.hidden_size = int(self.hubert.config.hidden_size)
        self.num_layers_plus_emb = int(self.hubert.config.num_hidden_layers) + 1

        if spec_augment:
            self.hubert.config.apply_spec_augment = True
            self.hubert.config.mask_time_prob = 0.05
            self.hubert.config.mask_feature_prob = 0.02
        else:
            self.hubert.config.apply_spec_augment = False

        if freeze_feature_extractor:
            self.hubert.feature_extractor._freeze_parameters()

        if freeze_transformer_layers > 0:
            for layer_idx, layer in enumerate(self.hubert.encoder.layers):
                if layer_idx < freeze_transformer_layers:
                    for p in layer.parameters():
                        p.requires_grad = False

        if gradient_checkpointing:
            self.hubert.gradient_checkpointing_enable()

        self.dropout = nn.Dropout(0.1)
        self.ctc_head = nn.Linear(self.hidden_size, vocab_size)
        self.layer_weights = nn.Parameter(torch.zeros(self.num_layers_plus_emb))

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = self.hubert(
            input_values=input_values,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        last_hidden = outputs.last_hidden_state  # [B, T, D]
        ctc_logits = self.ctc_head(self.dropout(last_hidden))  # [B, T, 42]

        # SUPERB learnable weighted average across all 13 hidden states
        stacked = torch.stack(outputs.hidden_states, dim=0)  # [L, B, T, D]
        w = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        superb_frames = torch.sum(stacked * w, dim=0)  # [B, T, D]
        return ctc_logits, superb_frames

    def get_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        return self.hubert._get_feat_extract_output_lengths(input_lengths)


class HubertCtcSuperbOnnxWrapper(nn.Module):
    """Export-clean wrapper disabling SpecAugment and taking only `input_values`."""

    def __init__(self, encoder: HubertCtcSuperbEncoder) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, input_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(input_values=input_values, attention_mask=None)


class MiniGoptScorer(nn.Module):
    """Lightweight Pre-LN Transformer multi-granularity scorer (~1.2 MB ONNX)."""

    def __init__(
        self,
        feature_dim: int = 52,
        embed_dim: int = 768,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.feat_proj = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, 64),
            nn.GELU(),
        )
        self.emb_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 64),
            nn.GELU(),
        )
        self.phone_emb = nn.Embedding(vocab_size, 32)
        self.in_proj = nn.Sequential(
            nn.Linear(64 + 64 + 32, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Learned CLS token for utterance-level pooling
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)

        self.phone_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.utt_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 4),
        )

    def forward(
        self,
        phone_features: torch.Tensor,
        phone_embeddings: torch.Tensor,
        phone_ids: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = phone_features.shape[0]
        f_h = self.feat_proj(phone_features)
        e_h = self.emb_proj(phone_embeddings)
        p_h = self.phone_emb(phone_ids.clamp(0, VOCAB_SIZE - 1))
        x = self.in_proj(torch.cat([f_h, e_h, p_h], dim=-1))  # [B, N, d_model]

        cls = self.cls_token.expand(B, 1, -1)
        seq = torch.cat([cls, x], dim=1)  # [B, 1+N, d_model]

        full_mask = None
        if src_key_padding_mask is not None:
            cls_mask = torch.zeros((B, 1), dtype=torch.bool, device=seq.device)
            full_mask = torch.cat([cls_mask, src_key_padding_mask], dim=1)

        h = self.final_norm(self.transformer(seq, src_key_padding_mask=full_mask))
        utt_h = h[:, 0, :]       # [B, d_model]
        phone_h = h[:, 1:, :]    # [B, N, d_model]

        # Bounded smooth outputs: phone in [0, 2], utterance in [0, 10]
        phone_scores = 2.0 * torch.sigmoid(self.phone_head(phone_h).squeeze(-1))
        utt_scores = 10.0 * torch.sigmoid(self.utt_head(utt_h))
        return phone_scores, utt_scores


class MiniGoptOnnxWrapper(nn.Module):
    """Export-clean wrapper matching exact ONNX signature (phone_features, phone_embeddings, phone_ids)."""

    def __init__(self, scorer: MiniGoptScorer) -> None:
        super().__init__()
        self.scorer = scorer

    def forward(
        self,
        phone_features: torch.Tensor,
        phone_embeddings: torch.Tensor,
        phone_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.scorer(phone_features, phone_embeddings, phone_ids, src_key_padding_mask=None)


def compute_multitask_gopt_loss(
    *,
    pred_phone: torch.Tensor,            # [B, N]
    pred_utt: torch.Tensor,              # [B, 4]
    phone_mask: torch.Tensor,            # [B, N] bool (True = valid phone)
    is_so762: torch.Tensor,              # [B] bool
    target_phone: torch.Tensor,          # [B, N] float (valid where is_so762)
    target_utt: torch.Tensor,            # [B, 4] float (valid where is_so762)
    educa_score_10: torch.Tensor,        # [B] float (valid where ~is_so762)
    weak_indices_list: List[List[int]],
    good_indices_list: List[List[int]],
    w_so762_phone: float = 1.0,
    w_so762_utt: float = 0.35,
    w_educa_utt: float = 0.25,
    w_educa_weak_margin: float = 0.45,
    margin_delta: float = 0.55,
    weak_ceiling: float = 1.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Multi-task loss combining Speechocean762 gold labels + Educa utterance & feedback hints."""
    device = pred_phone.device
    loss_so_phone = torch.tensor(0.0, device=device)
    loss_so_utt = torch.tensor(0.0, device=device)
    loss_ed_utt = torch.tensor(0.0, device=device)
    loss_ed_margin = torch.tensor(0.0, device=device)

    if is_so762.any():
        so_pmask = phone_mask & is_so762.unsqueeze(1)
        if so_pmask.any():
            loss_so_phone = F.mse_loss(pred_phone[so_pmask], target_phone[so_pmask])
        loss_so_utt = F.mse_loss(pred_utt[is_so762], target_utt[is_so762])

    is_educa = ~is_so762
    if is_educa.any():
        # Educa overall score supervises accuracy (index 0) & total (index 3) via robust Huber loss
        ed_acc_loss = F.smooth_l1_loss(pred_utt[is_educa, 0], educa_score_10[is_educa], beta=1.0)
        ed_tot_loss = F.smooth_l1_loss(pred_utt[is_educa, 3], educa_score_10[is_educa], beta=1.0)
        loss_ed_utt = 0.5 * (ed_acc_loss + ed_tot_loss)

        margin_terms: List[torch.Tensor] = []
        N_max = pred_phone.shape[1]
        for b in range(pred_phone.shape[0]):
            if not bool(is_educa[b]):
                continue
            valid_len = int(phone_mask[b].sum().item())
            w_idx = [i for i in weak_indices_list[b] if 0 <= i < min(valid_len, N_max)]
            g_idx = [i for i in good_indices_list[b] if 0 <= i < min(valid_len, N_max)]
            if not w_idx:
                continue
            w_scores = pred_phone[b, w_idx]
            # Push feedback-flagged weak phonemes below ceiling
            ceil_pen = F.relu(w_scores - weak_ceiling).mean()
            if g_idx:
                g_scores = pred_phone[b, g_idx]
                # Pairwise ranking margin: mean(good) - mean(weak) >= margin_delta
                rank_pen = F.relu(margin_delta - (g_scores.mean() - w_scores.mean()))
                margin_terms.append(rank_pen + 0.5 * ceil_pen)
            else:
                margin_terms.append(ceil_pen)
        if margin_terms:
            loss_ed_margin = torch.stack(margin_terms).mean()

    total = (
        w_so762_phone * loss_so_phone
        + w_so762_utt * loss_so_utt
        + w_educa_utt * loss_ed_utt
        + w_educa_weak_margin * loss_ed_margin
    )
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_so762_phone": float(loss_so_phone.detach().item()),
        "loss_so762_utt": float(loss_so_utt.detach().item()),
        "loss_educa_utt": float(loss_ed_utt.detach().item()),
        "loss_educa_margin": float(loss_ed_margin.detach().item()),
    }
    return total, metrics
