#!/usr/bin/env python3
"""Launch the CPU-only FastAPI pronunciation assessment server (`POST /check`).

Example:
    phoneme_vn_kids/.venv/Scripts/python.exe phoneme_vn_kids/scripts/run_api.py \
        --host 0.0.0.0 --port 8000 --model vn_kids_hubert_gopt_v2 --threads 4
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import uvicorn

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run phoneme_vn_kids CPU-only FastAPI server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="vn_kids_hubert_gopt_v2", help="Model key from registry")
    parser.add_argument(
        "--models-dir",
        default=str(Path(__file__).resolve().parents[1] / "models"),
    )
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime CPU intra-op threads")
    parser.add_argument("--max-concurrent", type=int, default=2, help="Max concurrent CPU inferences")
    args = parser.parse_args()

    os.environ["PHONEME_MODEL_KEY"] = args.model
    os.environ["PHONEME_MODELS_DIR"] = str(Path(args.models_dir).resolve())
    os.environ["ORT_NUM_THREADS"] = str(args.threads)
    os.environ["MAX_CONCURRENT_INFER"] = str(args.max_concurrent)

    from phoneme_vn_kids.api import create_app

    app = create_app(
        model_key=args.model,
        models_dir=Path(args.models_dir).resolve(),
        num_threads=args.threads,
        max_concurrent=args.max_concurrent,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
