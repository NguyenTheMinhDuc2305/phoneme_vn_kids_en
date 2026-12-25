"""Standalone CPU ONNX converter and Selective INT8 quantizer for CTC phoneme models.

Supports two workflows cleanly on CPU (no GPU required):
  1. `quantize_onnx_selective_int8`: Converts any FP32 ONNX model -> Selective INT8 ONNX
     (quantizing Transformer `MatMul`/`Gemm` ops to QUInt8 while preserving `Conv1d` in FP32)
     using only `onnxruntime` (zero PyTorch required).
  2. `export_hf_ctc_to_onnx`: Exports any Hugging Face PyTorch CTC model (`Wav2Vec2ForCTC`,
     `HubertForCTC`, `WavLMForCTC`) -> FP32 ONNX -> Selective INT8 ONNX (requires optional
     `export` extra: `torch`, `transformers`).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

logger = logging.getLogger(__name__)


@dataclass
class ExportedOnnxBundle:
    model_id: str
    output_dir: Path
    fp32_path: Path
    int8_path: Path
    vocab_path: Path
    meta_path: Path
    fp32_size_mb: float
    int8_size_mb: float
    max_abs_diff_fp32: float
    cosine_sim_int8: float


def quantize_onnx_selective_int8(
    fp32_path: Path,
    int8_path: Path,
    *,
    verify_parity: bool = True,
) -> dict[str, float]:
    """Quantize an FP32 ONNX speech encoder to Selective INT8 (MatMul/Gemm only, Conv FP32)."""
    fp32_path = Path(fp32_path)
    int8_path = Path(int8_path)
    int8_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Selective INT8 quantizing %s -> %s", fp32_path.name, int8_path.name)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QUInt8,
    )

    fp32_mb = round(fp32_path.stat().st_size / (1024 * 1024), 2)
    int8_mb = round(int8_path.stat().st_size / (1024 * 1024), 2)
    cos_sim = 1.0

    if verify_parity:
        rng = np.random.default_rng(42)
        dummy_np = (rng.standard_normal((1, 32000)).astype(np.float32)) * 0.1
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1

        s_fp = ort.InferenceSession(str(fp32_path), opts, providers=["CPUExecutionProvider"])
        s_q = ort.InferenceSession(str(int8_path), opts, providers=["CPUExecutionProvider"])

        in_name = s_fp.get_inputs()[0].name
        feeds = {in_name: dummy_np}
        if any(i.name == "attention_mask" for i in s_fp.get_inputs()):
            feeds["attention_mask"] = np.ones(dummy_np.shape, dtype=np.int64)

        out_fp = s_fp.run(None, feeds)[0].reshape(-1).astype(np.float64)
        out_q = s_q.run(None, feeds)[0].reshape(-1).astype(np.float64)
        cos_sim = float(np.dot(out_fp, out_q) / ((np.linalg.norm(out_fp) * np.linalg.norm(out_q)) + 1e-12))

    return {
        "fp32_size_mb": fp32_mb,
        "int8_size_mb": int8_mb,
        "compression_ratio": round(fp32_mb / max(int8_mb, 1e-6), 2),
        "cosine_sim_int8": round(cos_sim, 6),
    }


def _detect_blank_and_special_ids(tokenizer, vocab: dict[str, int]) -> tuple[int, list[int]]:
    blank_id = getattr(tokenizer, "pad_token_id", None)
    if blank_id is None:
        for cand in ("<pad>", "<blk>", "[PAD]", "<blank>"):
            if cand in vocab:
                blank_id = vocab[cand]
                break
    if blank_id is None:
        blank_id = 0

    special_tokens = {
        "<pad>", "<blk>", "[PAD]", "<blank>",
        "<s>", "</s>", "<unk>", "[UNK]", "|", " ", "[SIL]", "sil", "spn", "h#", "pau", "epi",
    }
    ignore_ids = sorted({tid for tok, tid in vocab.items() if tok in special_tokens})
    if blank_id not in ignore_ids:
        ignore_ids.append(int(blank_id))
    return int(blank_id), ignore_ids


def export_hf_ctc_to_onnx(
    hf_repo_id: str,
    output_dir: Path,
    *,
    opset: int = 17,
    force: bool = False,
    vocab_type: str = "auto",
) -> ExportedOnnxBundle:
    """Export a Hugging Face PyTorch CTC model -> FP32 ONNX -> Selective INT8 ONNX on CPU."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCTC, AutoProcessor, AutoTokenizer

    class _LogitsOnlyWrapper(torch.nn.Module):
        def __init__(self, model: torch.nn.Module) -> None:
            super().__init__()
            self.model = model

        def forward(self, input_values: torch.Tensor) -> torch.Tensor:
            return self.model(input_values=input_values).logits

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / "model.fp32.onnx"
    int8_path = output_dir / "model.int8.onnx"
    vocab_path = output_dir / "vocab.json"
    meta_path = output_dir / "export_meta.json"

    if not force and fp32_path.exists() and int8_path.exists() and vocab_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return ExportedOnnxBundle(
            model_id=hf_repo_id,
            output_dir=output_dir,
            fp32_path=fp32_path,
            int8_path=int8_path,
            vocab_path=vocab_path,
            meta_path=meta_path,
            fp32_size_mb=round(fp32_path.stat().st_size / (1024 * 1024), 2),
            int8_size_mb=round(int8_path.stat().st_size / (1024 * 1024), 2),
            max_abs_diff_fp32=float(meta.get("max_abs_diff_fp32", 0.0)),
            cosine_sim_int8=float(meta.get("cosine_sim_int8", 1.0)),
        )

    logger.info("Loading PyTorch model on CPU: %s", hf_repo_id)
    tokenizer = None
    vocab: dict[str, int] = {}
    try:
        tokenizer = AutoTokenizer.from_pretrained(hf_repo_id)
        vocab = tokenizer.get_vocab()
    except Exception:
        try:
            proc = AutoProcessor.from_pretrained(hf_repo_id)
            tokenizer = getattr(proc, "tokenizer", None)
            if tokenizer is not None:
                vocab = tokenizer.get_vocab()
        except Exception:
            pass
    if not vocab:
        vf = hf_hub_download(repo_id=hf_repo_id, filename="vocab.json")
        vocab = json.loads(Path(vf).read_text(encoding="utf-8"))

    model = AutoModelForCTC.from_pretrained(hf_repo_id).eval().to("cpu")
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    blank_id, ignore_ids = _detect_blank_and_special_ids(tokenizer, vocab)

    wrapper = _LogitsOnlyWrapper(model).eval()
    rng = np.random.default_rng(42)
    dummy_np = (rng.standard_normal((1, 32000)).astype(np.float32)) * 0.1
    dummy_pt = torch.from_numpy(dummy_np)

    with torch.no_grad():
        pt_logits = wrapper(dummy_pt).numpy()

    torch.onnx.export(
        wrapper,
        (dummy_pt,),
        str(fp32_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input_values"],
        output_names=["logits"],
        dynamic_axes={
            "input_values": {0: "batch", 1: "num_samples"},
            "logits": {0: "batch", 1: "num_frames"},
        },
        dynamo=False,
    )

    q_info = quantize_onnx_selective_int8(fp32_path, int8_path, verify_parity=True)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess_fp32 = ort.InferenceSession(str(fp32_path), opts, providers=["CPUExecutionProvider"])
    ort_fp32_logits = sess_fp32.run(None, {"input_values": dummy_np})[0]
    max_abs_diff = float(np.max(np.abs(pt_logits - ort_fp32_logits)))
    frame_shift_sec = round(2.0 / max(int(ort_fp32_logits.shape[1]), 1), 5)

    meta = {
        "hf_repo_id": hf_repo_id,
        "opset": opset,
        "vocab_size": len(vocab),
        "vocab_type": vocab_type,
        "blank_id": blank_id,
        "ignore_ids": ignore_ids,
        "frame_shift_sec": frame_shift_sec,
        "fp32_size_mb": q_info["fp32_size_mb"],
        "int8_size_mb": q_info["int8_size_mb"],
        "max_abs_diff_fp32": round(max_abs_diff, 6),
        "cosine_sim_int8": q_info["cosine_sim_int8"],
        "quantization": "Selective INT8 (MatMul/Gemm QUInt8, Conv1d FP32)",
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    _ = onnx.load(str(int8_path), load_external_data=False)

    return ExportedOnnxBundle(
        model_id=hf_repo_id,
        output_dir=output_dir,
        fp32_path=fp32_path,
        int8_path=int8_path,
        vocab_path=vocab_path,
        meta_path=meta_path,
        fp32_size_mb=q_info["fp32_size_mb"],
        int8_size_mb=q_info["int8_size_mb"],
        max_abs_diff_fp32=round(max_abs_diff, 6),
        cosine_sim_int8=q_info["cosine_sim_int8"],
    )
