"""End-to-end CLI: Pilot audit & Crash-Safe Wave Cleaning -> PRIVATE Hugging Face Incremental Shards.

Step 1 — Run a local Pilot Audit first (NO upload, keeps local FLACs + full diagnostics):
    phoneme_vn_kids/.venv/Scripts/python.exe phoneme_vn_kids/scripts/prepare_and_upload_data.py \
        --batch-id pilot_v1 \
        --target-clean-clips 80 \
        --wave-docs 150 \
        --max-waves 1 \
        --max-per-prompt 15 \
        --max-per-speaker 2 \
        --keep-local-flacs

Step 2 — After approving pilot thresholds, scale in waves & push ONLY new shards privately using HF_TOKEN2:
    phoneme_vn_kids/.venv/Scripts/python.exe phoneme_vn_kids/scripts/prepare_and_upload_data.py \
        --batch-id v1_2000 \
        --target-clean-clips 2000 \
        --wave-docs 300 \
        --max-per-prompt 200 \
        --max-per-speaker 4 \
        --hf-repo phoneme-vn-kids-en-clean \
        --hf-token-env HF_TOKEN2 \
        --hf-tag v1-2000 \
        --push-to-hf
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from phoneme_vn_kids.data_pipeline.cleaner import CleaningThresholds
from phoneme_vn_kids.data_pipeline.mongo_builder import run_cleaning_pipeline
from phoneme_vn_kids.engines import load_engine
from phoneme_vn_kids.vad import SileroVadOnnx

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pilot audit & incremental wave cleaning from MongoDB -> PRIVATE HF Dataset"
    )
    parser.add_argument("--batch-id", default="pilot_v1", help="Batch identifier")
    parser.add_argument("--target-clean-clips", type=int, default=80, help="Target clean clips for this batch")
    parser.add_argument("--wave-docs", type=int, default=150, help="Candidate docs processed per wave")
    parser.add_argument("--max-waves", type=int, default=20, help="Max waves in this run")
    parser.add_argument("--max-per-prompt", type=int, default=200, help="Max clips per identical correct_text (0=unlimited)")
    parser.add_argument("--max-per-speaker", type=int, default=4, help="Max clips per student profile_id in batch (0=unlimited)")
    parser.add_argument("--max-scan-docs", type=int, default=60000, help="Max MongoDB docs walked per wave")
    parser.add_argument("--download-workers", type=int, default=6, help="Concurrent HTTP+ffmpeg workers")
    parser.add_argument("--success-only", action="store_true", help="Only pull status=SUCCESS (skip PENDING)")
    parser.add_argument("--no-ctc-gate", action="store_true", help="Disable Layer-4 CPU ONNX CTC alignment gate")
    parser.add_argument("--ctc-gate-model", default="hubert_base_l2_arpabet_int8", help="CPU ONNX model for Layer-4 gate")
    parser.add_argument("--ctc-threads", type=int, default=4, help="CPU threads for Layer-4 CTC gate")

    # Tunable thresholds (so pilot adjustments can be tested cleanly from CLI)
    parser.add_argument("--min-snr-db", type=float, default=8.0)
    parser.add_argument("--min-phones-per-sec", type=float, default=2.2)
    parser.add_argument("--min-ctc-match-ratio", type=float, default=0.35)
    parser.add_argument("--min-ctc-mean-gop", type=float, default=-6.5)

    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parents[1] / "data" / "training_prep"),
    )
    parser.add_argument(
        "--models-dir",
        default=str(Path(__file__).resolve().parents[1] / "models"),
    )
    parser.add_argument("--push-to-hf", action="store_true", help="Upload incremental paired shards to PRIVATE HF Dataset")
    parser.add_argument("--keep-local-flacs", action="store_true", help="Keep local FLAC files after HF upload")
    parser.add_argument("--hf-repo", default="phoneme-vn-kids-en-clean", help="HF dataset name or user/name")
    parser.add_argument("--hf-token-env", default="HF_TOKEN2", help="Environment variable name for HF token")
    parser.add_argument("--hf-tag", default=None, help="Optional Git tag created when batch target is reached")
    parser.add_argument("--shard-size", type=int, default=1000, help="Max FLAC clips per paired shard")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    vad_path = models_dir / "vad" / "silero_vad.onnx"
    if not vad_path.exists():
        raise FileNotFoundError(f"Silero VAD ONNX not found at {vad_path}. Run scripts/export_models.py first.")
    vad = SileroVadOnnx(vad_path, num_threads=1)

    ctc_engine = None
    if not args.no_ctc_gate:
        logger.info("Loading Layer-4 CPU ONNX CTC alignment gate: %s (%d threads)", args.ctc_gate_model, args.ctc_threads)
        ctc_engine = load_engine(args.ctc_gate_model, models_dir=models_dir, num_threads=args.ctc_threads)

    thresholds = CleaningThresholds(
        min_snr_db=args.min_snr_db,
        min_phones_per_sec=args.min_phones_per_sec,
        min_ctc_match_ratio=args.min_ctc_match_ratio,
        min_ctc_mean_gop=args.min_ctc_mean_gop,
    )

    diag = run_cleaning_pipeline(
        Path(args.output_dir),
        batch_id=args.batch_id,
        target_clean_clips=args.target_clean_clips,
        wave_docs=args.wave_docs,
        max_waves=args.max_waves,
        max_per_prompt=args.max_per_prompt,
        max_per_speaker=args.max_per_speaker,
        include_pending=(not args.success_only),
        max_scan_docs=args.max_scan_docs,
        download_workers=args.download_workers,
        vad=vad,
        ctc_gate_engine=ctc_engine,
        thresholds=thresholds,
        push_to_hf=args.push_to_hf,
        hf_repo=args.hf_repo,
        hf_token_env=args.hf_token_env,
        hf_tag=args.hf_tag,
        shard_size=args.shard_size,
        keep_local_flacs=args.keep_local_flacs,
    )
    print("\n=== CLEANING SUMMARY ===")
    print(json.dumps(diag["summary"], ensure_ascii=False, indent=2))
    print("\n=== BY SCORE BUCKET BREAKDOWN ===")
    print(json.dumps(diag["by_score_bucket_breakdown"], ensure_ascii=False, indent=2))
    if "hf_upload" in diag:
        print("\n=== PRIVATE HUGGING FACE UPLOAD RESULT ===")
        print(json.dumps(diag["hf_upload"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
