"""PoC CLI for single-utterance CPU ONNX phoneme pronunciation scoring.

Example:
    uv run --project E:\\WORK\\Agent\\phoneme_vn_kids python E:\\WORK\\Agent\\phoneme_vn_kids\\scripts\\infer_cli.py \
        --model opengop_distilhubert_int8 \
        --audio path/to/sample.wav \
        --text "I am going to visit a forest" \
        --threads 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tabulate import tabulate

from phoneme_vn_kids.audio import load_audio_16k
from phoneme_vn_kids.engines import load_engine
from phoneme_vn_kids.g2p import text_to_word_phones
from phoneme_vn_kids.postprocess import CALIBRATION_PROFILES, postprocess_utterance_result
from phoneme_vn_kids.vad import load_default_vad


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only ONNX English Phoneme Scoring PoC")
    parser.add_argument("--model", default="vn_kids_hubert_gopt_v2", help="Model key from registry")
    parser.add_argument("--audio", required=True, help="Path to input WAV/FLAC audio file")
    parser.add_argument("--text", required=True, help="Target English sentence read by the student")
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime CPU intra-op threads")
    parser.add_argument("--vad", action="store_true", help="Trim leading/trailing silence using Silero VAD ONNX")
    parser.add_argument("--vad-threshold", type=float, default=0.35, help="Silero VAD speech probability threshold")
    parser.add_argument("--vad-pad-ms", type=float, default=200.0, help="Edge padding (ms) to preserve final consonants")
    parser.add_argument("--vad-max-pause-ms", type=float, default=None, help="Optional cap for long internal silences (ms)")
    parser.add_argument(
        "--calibration",
        choices=list(CALIBRATION_PROFILES.keys()),
        default="v2",
        help="Post-process calibration profile (v2 | ver1 | gentle | raw)",
    )
    parser.add_argument(
        "--models-dir",
        default=str(Path(__file__).resolve().parents[1] / "models"),
        help="Directory holding downloaded/exported ONNX models",
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON result")
    args = parser.parse_args()

    wav, dur = load_audio_16k(args.audio)
    vad_info = None
    if args.vad:
        vad = load_default_vad(Path(args.models_dir), num_threads=1)
        if vad is not None:
            vad_info = vad.trim_audio(
                wav,
                threshold=args.vad_threshold,
                pad_ms=args.vad_pad_ms,
                max_internal_silence_ms=args.vad_max_pause_ms,
            )
            wav = vad_info.wav
            dur = vad_info.trimmed_sec

    word_phones = text_to_word_phones(args.text, strip_stress_digits=False)
    words = [w for w, _ in word_phones]
    word_phone_counts = [len(phs) for _, phs in word_phones]
    canonical_phones = [ph for _, phs in word_phones for ph in phs]

    engine = load_engine(args.model, models_dir=Path(args.models_dir), num_threads=args.threads)
    res = engine.score_utterance(
        wav=wav,
        duration_sec=dur,
        canonical_phones=canonical_phones,
        words=words,
        word_phone_counts=word_phone_counts,
    )

    cal_profile = CALIBRATION_PROFILES[args.calibration]
    payload = postprocess_utterance_result(res, profile=cal_profile)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"\nModel      : {res.model_name} ({res.model_size_mb:.1f} MB ONNX, CPU {args.threads} threads)")
    print(f"Calibration: {cal_profile.name} (US-IPA-41)")
    print(f"Target Text: {args.text}")
    if vad_info is not None:
        print(
            f"Silero VAD : {vad_info.orig_sec:.2f}s -> {vad_info.trimmed_sec:.2f}s "
            f"(trimmed lead={vad_info.leading_trimmed_sec:.2f}s, trail={vad_info.trailing_trimmed_sec:.2f}s, "
            f"VAD={vad_info.vad_ms:.1f} ms)"
        )
    print(
        f"Timing     : Total={res.total_ms:.1f} ms "
        f"(Encoder={res.encoder_ms:.1f} ms, Align+Score={res.align_score_ms:.1f} ms) | "
        f"Audio={res.audio_sec:.2f}s | RTF={res.rtf:.4f}"
    )
    print(
        f"Overall    : Score={payload['total_score_100']:.1f}/100 ({payload['star']}★, {payload['level'].upper()}) "
        f"| Raw={payload['score_origin_100']:.1f}/100"
    )

    print("\n--- Word Scores ---")
    w_rows = [
        [w["word"], f"/{w['ipa']}/", f"{w['score_origin_100']:.1f}", f"{w['score_100']:.1f}", w["level"].upper()]
        for w in payload["words"]
    ]
    print(tabulate(w_rows, headers=["Word", "IPA-41", "Raw (/100)", "Cal (/100)", "Level"], tablefmt="github"))

    print("\n--- Phoneme Scores (41 Standard US-IPA) ---")
    p_rows = [
        [
            ph["arpabet"],
            f"/{ph['ipa']}/",
            f"{ph['start_sec']:.2f}-{ph['end_sec']:.2f}s",
            f"{ph['score_origin_100']:.1f}",
            f"{ph['score_100']:.1f}",
            ph["heard_ipa"],
            ph["level"].upper(),
        ]
        for w in payload["words"]
        for ph in w["phonemes"]
    ]
    print(
        tabulate(
            p_rows,
            headers=["Target", "IPA-41", "Time", "Raw (/100)", "Cal (/100)", "Heard", "Level"],
            tablefmt="github",
        )
    )


if __name__ == "__main__":
    main()
