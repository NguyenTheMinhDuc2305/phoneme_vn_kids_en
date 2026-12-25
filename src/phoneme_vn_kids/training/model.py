"""PyTorch HuBERT-Base CTC+SUPERB Encoder & Mini-GOPT Multi-Task Scorer.

100% compatible with our CPU ONNX Runtime `OpenGopOnnxEngine` contract:
  - `HubertCtcSuperbEncoder(input_values)` -> `(ctc_logits [B, T, 42], superb_frames [B, T, 768])`
  - `MiniGoptScorer(phone_features [B, N, 52], phone_embeddings [B, N, 768], phone_ids [B, N])`
      -> `(phone_scores [B, N], utt_scores [B, 4])`
"""

from __future__ import annotations

import json
import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from phoneme_vn_kids.opengop_engine import (
    BLANK_ID,
    PHONE_TO_ID,
    SIL_ID,
    UNK_ID,
    VOCAB_SIZE,
)

logger = logging.getLogger(__name__)


def _warm_start_ctc_head_from_hf(
    ctc_head: nn.Linear,
    src_lm_head: nn.Linear,
    backbone_repo: str,
) -> int:
    """Map pretrained ARPAbet CTC rows (e.g. Peacockery/hubert-base-phoneme-en) into OpenGOP 42-id order."""
    from huggingface_hub import hf_hub_download

    try:
        vocab_path = hf_hub_download(repo_id=backbone_repo, filename="vocab.json")
        src_vocab: Dict[str, int] = json.loads(open(vocab_path, encoding="utf-8").read())
    except Exception as exc:
        logger.warning("Could not load vocab.json from %s for CTC warm-start (%s); keeping random head.", backbone_repo, exc)
        return 0

    src_w = src_lm_head.weight.detach()
    src_b = src_lm_head.bias.detach() if src_lm_head.bias is not None else None
    if src_w.shape[1] != ctc_head.weight.shape[1]:
        logger.warning("CTC hidden dim mismatch (%s vs %s); skipping head warm-start.", src_w.shape, ctc_head.weight.shape)
        return 0

    mapped_phones = 0
    with torch.no_grad():
        # Map blank ([PAD] / <pad> / <blank>) -> BLANK_ID (0) and SIL_ID (1)
        pad_id = None
        for k in ("[PAD]", "<pad>", "<blank>", "<blk>"):
            if k in src_vocab:
                pad_id = int(src_vocab[k])
                break
        if pad_id is not None and 0 <= pad_id < src_w.shape[0]:
            ctc_head.weight[BLANK_ID].copy_(src_w[pad_id])
            ctc_head.weight[SIL_ID].copy_(src_w[pad_id])
            if src_b is not None and ctc_head.bias is not None:
                ctc_head.bias[BLANK_ID].copy_(src_b[pad_id])
                ctc_head.bias[SIL_ID].copy_(src_b[pad_id] - 2.0)  # Prefer blank over sil initially

        # Map [UNK] -> UNK_ID (2)
        unk_id = None
        for k in ("[UNK]", "<unk>"):
            if k in src_vocab:
                unk_id = int(src_vocab[k])
                break
        if unk_id is not None and 0 <= unk_id < src_w.shape[0]:
            ctc_head.weight[UNK_ID].copy_(src_w[unk_id])
            if src_b is not None and ctc_head.bias is not None:
                ctc_head.bias[UNK_ID].copy_(src_b[unk_id])

        # Map all 39 ARPAbet phones (AA..ZH -> indices 3..41)
        src_upper = {k.strip().upper(): int(v) for k, v in src_vocab.items()}
        for phone, dst_idx in PHONE_TO_ID.items():
            if phone in src_upper:
                src_idx = src_upper[phone]
                if 0 <= src_idx < src_w.shape[0]:
                    ctc_head.weight[dst_idx].copy_(src_w[src_idx])
                    if src_b is not None and ctc_head.bias is not None:
                        ctc_head.bias[dst_idx].copy_(src_b[src_idx])
                    mapped_phones += 1

    logger.info(
        "Warm-started CTC head from %s: mapped %d/39 ARPAbet phones + blank/unk cleanly!",
        backbone_repo,
        mapped_phones,
    )
    return mapped_phones


class HubertCtcSuperbEncoder(nn.Module):
    """Unified HuBERT-Base encoder outputting CTC logits (42) + SUPERB weighted frame embeddings (768).

    Supports warm-starting both the HuBERT encoder AND the 42-class CTC head from any
    pretrained English ARPAbet `HubertForCTC` repo (default: `Peacockery/hubert-base-phoneme-en`,
    Apache-2.0) as well as plain SSL `HubertModel` repos (e.g. `facebook/hubert-base-ls960`).
    """

    def __init__(
        self,
        backbone_repo: str = "Peacockery/hubert-base-phoneme-en",
        vocab_size: int = VOCAB_SIZE,
        freeze_feature_extractor: bool = True,
        freeze_transformer_layers: int = 2,
        gradient_checkpointing: bool = True,
        spec_augment: bool = True,
        load_pretrained_ctc_head: bool = True,
    ) -> None:
        super().__init__()
        from transformers import AutoConfig, HubertForCTC, HubertModel

        self.backbone_repo = backbone_repo
        self.vocab_size = vocab_size

        hf_cfg = AutoConfig.from_pretrained(backbone_repo)
        archs = getattr(hf_cfg, "architectures", None) or []
        src_lm_head: Optional[nn.Linear] = None

        if load_pretrained_ctc_head and "HubertForCTC" in archs:
            logger.info("Loading pretrained HubertForCTC backbone for warm-start: %s", backbone_repo)
            full_ctc = HubertForCTC.from_pretrained(backbone_repo)
            self.hubert = full_ctc.hubert
            src_lm_head = full_ctc.lm_head
        else:
            logger.info("Loading SSL HubertModel backbone: %s", backbone_repo)
            self.hubert = HubertModel.from_pretrained(backbone_repo)

        self.hidden_size = int(self.hubert.config.hidden_size)
        self.num_layers_plus_emb = int(self.hubert.config.num_hidden_layers) + 1

        if spec_augment:
            self.hubert.config.apply_spec_augment = True
            self.hubert.config.mask_time_prob = 0.04
            self.hubert.config.mask_feature_prob = 0.02
            if not hasattr(self.hubert, "masked_spec_embed"):
                self.hubert.masked_spec_embed = nn.Parameter(
                    torch.empty(self.hidden_size).uniform_(-0.02, 0.02)
                )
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
            # use_reentrant=False is essential when bottom layers / feature_extractor are frozen,
            # otherwise reentrant checkpointing drops gradients when layer inputs have requires_grad=False.
            self.hubert.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        self.dropout = nn.Dropout(0.1)
        self.ctc_head = nn.Linear(self.hidden_size, vocab_size)
        if src_lm_head is not None:
            _warm_start_ctc_head_from_hf(self.ctc_head, src_lm_head, backbone_repo)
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
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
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
    """Export-clean wrapper matching exact ONNX signature (phone_features, phone_embeddings, phone_ids).

    Executes Pre-LN MultiheadAttention with explicit dynamic `-1` sequence reshapes instead of
    `nn.MultiheadAttention.forward`, preventing TorchScript ONNX export from freezing `tgt_len`
    to the dummy trace length. Uses the exact trained weights of `MiniGoptScorer` (zero retraining).
    """

    def __init__(self, scorer: MiniGoptScorer) -> None:
        super().__init__()
        self.scorer = scorer

    def forward(
        self,
        phone_features: torch.Tensor,
        phone_embeddings: torch.Tensor,
        phone_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.scorer
        B = phone_features.shape[0]
        f_h = s.feat_proj(phone_features)
        e_h = s.emb_proj(phone_embeddings)
        p_h = s.phone_emb(phone_ids.clamp(0, VOCAB_SIZE - 1))
        x = s.in_proj(torch.cat([f_h, e_h, p_h], dim=-1))

        cls = s.cls_token.expand(B, 1, -1)
        h = torch.cat([cls, x], dim=1)  # [B, 1+N, d_model]

        for layer in s.transformer.layers:
            nhead = layer.self_attn.num_heads
            d_model = layer.self_attn.embed_dim
            head_dim = d_model // nhead

            h_norm = layer.norm1(h)
            qkv = F.linear(h_norm, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.reshape(B, -1, nhead, head_dim).transpose(1, 2)
            k = k.reshape(B, -1, nhead, head_dim).transpose(1, 2)
            v = v.reshape(B, -1, nhead, head_dim).transpose(1, 2)

            attn_w = torch.softmax(
                torch.matmul(q, k.transpose(-2, -1)) * (head_dim ** -0.5),
                dim=-1,
            )
            attn_out = torch.matmul(attn_w, v).transpose(1, 2).reshape(B, -1, d_model)
            attn_out = F.linear(attn_out, layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias)
            h = h + attn_out

            ff_in = layer.norm2(h)
            ff_out = layer.linear2(F.gelu(layer.linear1(ff_in)))
            h = h + ff_out

        h = s.final_norm(h)
        utt_h = h[:, 0, :]
        phone_h = h[:, 1:, :]
        phone_scores = 2.0 * torch.sigmoid(s.phone_head(phone_h).squeeze(-1))
        utt_scores = 10.0 * torch.sigmoid(s.utt_head(utt_h))
        return phone_scores, utt_scores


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
    w_educa_weak_margin: float = 0.35,
    w_educa_good_floor: float = 0.45,
    margin_delta: float = 0.50,
    weak_ceiling: float = 1.25,
    good_floor: float = 1.75,
    high_score_utt_threshold: float = 8.5,
    high_score_phone_floor: float = 1.70,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Multi-task loss combining Speechocean762 gold labels + Educa utterance, weak margin & good floor."""
    device = pred_phone.device
    loss_so_phone = torch.tensor(0.0, device=device)
    loss_so_utt = torch.tensor(0.0, device=device)
    loss_ed_utt = torch.tensor(0.0, device=device)
    loss_ed_margin = torch.tensor(0.0, device=device)
    loss_ed_good_floor = torch.tensor(0.0, device=device)

    if is_so762.any():
        so_pmask = phone_mask & is_so762.unsqueeze(1)
        if so_pmask.any():
            loss_so_phone = F.mse_loss(pred_phone[so_pmask], target_phone[so_pmask])
        loss_so_utt = F.mse_loss(pred_utt[is_so762], target_utt[is_so762])

    is_educa = ~is_so762
    if is_educa.any():
        ed_acc_loss = F.smooth_l1_loss(pred_utt[is_educa, 0], educa_score_10[is_educa], beta=1.0)
        ed_tot_loss = F.smooth_l1_loss(pred_utt[is_educa, 3], educa_score_10[is_educa], beta=1.0)
        loss_ed_utt = 0.5 * (ed_acc_loss + ed_tot_loss)

        margin_terms: List[torch.Tensor] = []
        good_floor_terms: List[torch.Tensor] = []
        N_max = pred_phone.shape[1]
        for b in range(pred_phone.shape[0]):
            if not bool(is_educa[b]):
                continue
            valid_len = int(phone_mask[b].sum().item())
            lim = min(valid_len, N_max)
            w_idx = [i for i in weak_indices_list[b] if 0 <= i < lim]
            g_idx = [i for i in good_indices_list[b] if 0 <= i < lim]

            # 1) Push feedback-praised good phones UP toward [good_floor .. 2.0]
            if g_idx:
                g_scores = pred_phone[b, g_idx]
                good_floor_terms.append(F.relu(good_floor - g_scores).mean())

            # 2) For high-scoring Educa clips (>= 85/100), pull non-weak phones UP toward high_score_phone_floor
            if float(educa_score_10[b].item()) >= high_score_utt_threshold and lim > 0:
                w_set = set(w_idx)
                clean_idx = [i for i in range(lim) if i not in w_set]
                if clean_idx:
                    good_floor_terms.append(0.6 * F.relu(high_score_phone_floor - pred_phone[b, clean_idx]).mean())

            # 3) Pairwise margin & ceiling on feedback-flagged weak phones
            if w_idx:
                w_scores = pred_phone[b, w_idx]
                ceil_pen = F.relu(w_scores - weak_ceiling).mean()
                if g_idx:
                    g_scores = pred_phone[b, g_idx]
                    rank_pen = F.relu(margin_delta - (g_scores.mean() - w_scores.mean()))
                    margin_terms.append(rank_pen + 0.5 * ceil_pen)
                else:
                    margin_terms.append(ceil_pen)

        if margin_terms:
            loss_ed_margin = torch.stack(margin_terms).mean()
        if good_floor_terms:
            loss_ed_good_floor = torch.stack(good_floor_terms).mean()

    total = (
        w_so762_phone * loss_so_phone
        + w_so762_utt * loss_so_utt
        + w_educa_utt * loss_ed_utt
        + w_educa_weak_margin * loss_ed_margin
        + w_educa_good_floor * loss_ed_good_floor
    )
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_so762_phone": float(loss_so_phone.detach().item()),
        "loss_so762_utt": float(loss_so_utt.detach().item()),
        "loss_educa_utt": float(loss_ed_utt.detach().item()),
        "loss_educa_margin": float(loss_ed_margin.detach().item()),
        "loss_educa_good_floor": float(loss_ed_good_floor.detach().item()),
    }
    return total, metrics
