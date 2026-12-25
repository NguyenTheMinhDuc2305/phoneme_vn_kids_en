"""Fast multi-stream ONNX downloader & CPU Selective INT8 converter for candidate models.

Uses 8-way parallel HTTP Range requests for large ONNX files (greatly accelerating downloads
when single-stream international bandwidth is throttled) and converts FP32 ONNX models to
Selective INT8 (`MatMul`/`Gemm` QUInt8, `Conv1d` FP32) locally on CPU.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import requests

from phoneme_vn_kids.converter import export_hf_ctc_to_onnx, quantize_onnx_selective_int8
from phoneme_vn_kids.registry import CANDIDATE_MODELS, ModelSpec, get_model_spec

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _download_chunk(url: str, start: int, end: int, retries: int = 4) -> bytes:
    headers = {"Range": f"bytes={start}-{end}"}
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=headers, timeout=60)
            if r.status_code in (200, 206) and len(r.content) == (end - start + 1):
                return r.content
            if r.status_code == 200 and start == 0:
                return r.content
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed downloading range {start}-{end} from {url}")


def download_hf_file_fast(
    repo_id: str,
    filename: str,
    dst: Path,
    *,
    force: bool = False,
    num_workers: int = 8,
    chunk_mb: int = 2,
) -> Path:
    """Download a file from Hugging Face using parallel HTTP Range requests."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not force and dst.stat().st_size > 0:
        return dst

    base_endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{base_endpoint}/{repo_id}/resolve/main/{filename}"

    head = requests.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    final_url = head.url
    total_size = int(head.headers.get("Content-Length", "0") or "0")
    accept_ranges = head.headers.get("Accept-Ranges", "").lower() == "bytes"

    t0 = time.perf_counter()
    if total_size < 4 * 1024 * 1024 or not accept_ranges:
        r = requests.get(final_url, timeout=120)
        r.raise_for_status()
        dst.write_bytes(r.content)
        return dst

    chunk_bytes = chunk_mb * 1024 * 1024
    ranges = []
    pos = 0
    while pos < total_size:
        end = min(pos + chunk_bytes - 1, total_size - 1)
        ranges.append((pos, end))
        pos = end + 1

    tmp_dst = dst.with_suffix(dst.suffix + ".part")
    # Pre-allocate target file
    with open(tmp_dst, "wb") as f:
        f.seek(total_size - 1)
        f.write(b"\x00")

    done_bytes = 0
    next_log_mb = 25
    with open(tmp_dst, "r+b") as out_f:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            fut_map = {pool.submit(_download_chunk, final_url, s, e): (s, e) for s, e in ranges}
            for fut in as_completed(fut_map):
                s, e = fut_map[fut]
                data = fut.result()
                out_f.seek(s)
                out_f.write(data)
                done_bytes += len(data)
                done_mb = done_bytes / (1024 * 1024)
                if done_mb >= next_log_mb or done_bytes == total_size:
                    dt = max(time.perf_counter() - t0, 1e-3)
                    logger.info(
                        "  %s: %.1f / %.1f MB (%.2f MB/s)",
                        dst.name,
                        done_mb,
                        total_size / (1024 * 1024),
                        done_mb / dt,
                    )
                    next_log_mb += 25

    tmp_dst.replace(dst)
    return dst


def prepare_model(spec: ModelSpec, models_dir: Path, force: bool = False) -> Path:
    """Ensure a candidate model's ONNX artifacts exist locally under `models_dir`."""
    if spec.engine_type == "hf_ctc_export":
        safe_name = spec.hf_repo_id.replace("/", "__")
        out_dir = models_dir / safe_name
        bundle = export_hf_ctc_to_onnx(spec.hf_repo_id, out_dir, force=force, vocab_type=spec.vocab_type)
        logger.info("[%s] Ready | FP32=%.1f MB, INT8=%.1f MB", spec.key, bundle.fp32_size_mb, bundle.int8_size_mb)
        return out_dir

    out_dir = models_dir / spec.key
    out_dir.mkdir(parents=True, exist_ok=True)

    if spec.engine_type == "opengop_onnx":
        for fname in ("model_config.json", "mini_gopt_scorer.onnx", "encoder_ctc_superb_int8.onnx"):
            download_hf_file_fast(spec.hf_repo_id, fname, out_dir / fname, force=force)
        enc_mb = (out_dir / "encoder_ctc_superb_int8.onnx").stat().st_size / (1024 * 1024)
        scr_mb = (out_dir / "mini_gopt_scorer.onnx").stat().st_size / (1024 * 1024)
        logger.info("[%s] Ready | Encoder=%.1f MB + Scorer=%.1f MB", spec.key, enc_mb, scr_mb)
        return out_dir

    if spec.engine_type == "hf_onnx_ctc":
        onnx_dst = out_dir / "model.onnx"
        vocab_dst = out_dir / "vocab.json"
        meta_dst = out_dir / "export_meta.json"
        download_hf_file_fast(spec.hf_repo_id, spec.onnx_filename, onnx_dst, force=force)

        if force or not vocab_dst.exists():
            vocab_repo = spec.vocab_repo_id or spec.hf_repo_id
            for vf in ("vocab.json", "tokenizer.json"):
                try:
                    tmp_v = out_dir / f"_tmp_{vf}"
                    download_hf_file_fast(vocab_repo, vf, tmp_v, force=True)
                    if vf == "vocab.json":
                        tmp_v.replace(vocab_dst)
                        break
                    tok_data = json.loads(tmp_v.read_text(encoding="utf-8"))
                    tmp_v.unlink(missing_ok=True)
                    vocab_dict = tok_data.get("model", {}).get("vocab")
                    if isinstance(vocab_dict, dict):
                        vocab_dst.write_text(json.dumps(vocab_dict, ensure_ascii=False, indent=2), encoding="utf-8")
                        break
                except Exception:
                    continue

        if force or not meta_dst.exists():
            vocab = json.loads(vocab_dst.read_text(encoding="utf-8")) if vocab_dst.exists() else {}
            blank_id = 0
            for cand in ("<pad>", "<blk>", "[PAD]", "<blank>"):
                if cand in vocab:
                    blank_id = int(vocab[cand])
                    break
            specials = {
                "<pad>", "<blk>", "[PAD]", "<blank>", "<s>", "</s>", "<unk>", "[UNK]",
                "|", " ", "[SIL]", "sil", "spn", "h#", "pau", "epi",
            }
            ignore_ids = sorted({int(tid) for tok, tid in vocab.items() if tok in specials} | {blank_id})
            size_mb = round(onnx_dst.stat().st_size / (1024 * 1024), 2)
            meta = {
                "hf_repo_id": spec.hf_repo_id,
                "onnx_filename": spec.onnx_filename,
                "vocab_size": len(vocab),
                "vocab_type": spec.vocab_type,
                "blank_id": blank_id,
                "ignore_ids": ignore_ids,
                "frame_shift_sec": 0.02,
                "size_mb": size_mb,
            }
            meta_dst.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("[%s] Ready | ONNX=%.1f MB", spec.key, onnx_dst.stat().st_size / (1024 * 1024))
        return out_dir

    if spec.engine_type == "onnx_selective_int8":
        src_spec = get_model_spec(spec.source_key)
        src_dir = prepare_model(src_spec, models_dir, force=False)
        src_fp32 = src_dir / "model.onnx"
        dst_int8 = out_dir / "model.onnx"
        vocab_dst = out_dir / "vocab.json"
        meta_dst = out_dir / "export_meta.json"
        if not vocab_dst.exists():
            vocab_dst.write_bytes((src_dir / "vocab.json").read_bytes())
        if force or not dst_int8.exists() or not meta_dst.exists():
            q_info = quantize_onnx_selective_int8(src_fp32, dst_int8, verify_parity=True)
            src_meta = json.loads((src_dir / "export_meta.json").read_text(encoding="utf-8"))
            src_meta["quantization"] = "Selective INT8 (MatMul/Gemm QUInt8, Conv1d FP32)"
            src_meta.update(q_info)
            src_meta["size_mb"] = q_info["int8_size_mb"]
            meta_dst.write_text(json.dumps(src_meta, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info(
                "[%s] Converted FP32 (%.1f MB) -> Selective INT8 (%.1f MB, %.2fx smaller, cos_sim=%.5f)",
                spec.key,
                q_info["fp32_size_mb"],
                q_info["int8_size_mb"],
                q_info["compression_ratio"],
                q_info["cosine_sim_int8"],
            )
        return out_dir

    raise ValueError(f"Unsupported engine_type: {spec.engine_type}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare/Export ONNX CPU candidate models")
    parser.add_argument("--models", nargs="*", default=None, help="Specific model keys to prepare")
    parser.add_argument("--models-dir", default=str(Path(__file__).resolve().parents[1] / "models"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    specs: List[ModelSpec] = (
        [get_model_spec(k) for k in args.models] if args.models else list(CANDIDATE_MODELS)
    )
    models_dir = Path(args.models_dir)
    # Also ensure lightweight Silero VAD ONNX (~2.1 MB) is downloaded for CPU silence trimming
    vad_dst = models_dir / "vad" / "silero_vad.onnx"
    if args.force or not vad_dst.exists():
        try:
            download_hf_file_fast("onnx-community/silero-vad", "onnx/model.onnx", vad_dst, force=args.force)
            logger.info("[silero_vad] Ready | ONNX=%.2f MB", vad_dst.stat().st_size / (1024 * 1024))
        except Exception as e:
            logger.warning("Could not download silero_vad.onnx: %s", e)

    for spec in specs:
        try:
            prepare_model(spec, models_dir, force=args.force)
        except Exception as e:
            logger.exception("Failed preparing %s (%s): %s", spec.key, spec.hf_repo_id, e)


if __name__ == "__main__":
    main()
