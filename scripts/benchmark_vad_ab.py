"""A/B Benchmark comparing No-VAD vs Silero VAD ONNX on real Educa VN-Kids audio (CPU-only)."""

from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from tabulate import tabulate

from phoneme_vn_kids.audio import load_audio_16k
from phoneme_vn_kids.educa_data import prepare_educa_vn_kids_subset
from phoneme_vn_kids.engines import load_engine
from phoneme_vn_kids.metrics import roc_auc_binary, safe_pearson, safe_spearman
from phoneme_vn_kids.vad import SileroVadOnnx

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Silero VAD ONNX A/B Benchmark on Educa VN-Kids")
    parser.add_argument(
        "--models",
        nargs="*",
        default=[
            "opengop_distilhubert_int8",
            "opengop_hubert_base_int8",
            "hubert_base_l2_arpabet_int8",
        ],
    )
    parser.add_argument("--educa-samples", type=int, default=60)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models-dir", default=str(Path(__file__).resolve().parents[1] / "models"))
    parser.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[1] / "data"))
    parser.add_argument(
        "--report-path",
        default=str(Path(__file__).resolve().parents[1] / "docs" / "vad_ab_benchmark_report.md"),
    )
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    vad = SileroVadOnnx(models_dir / "vad" / "silero_vad.onnx", num_threads=1)
    utterances = prepare_educa_vn_kids_subset(Path(args.data_dir) / "educa_vn_kids", num_samples=args.educa_samples)
    raw_audio = {u.utt_id: load_audio_16k(u.audio_path) for u in utterances}

    # Precompute 3 audio variants & measure VAD overhead cleanly
    modes: List[tuple[str, str, Optional[float]]] = [
        ("no_vad", "Không VAD (Audio gốc)", None),
        ("vad_edges", "Silero VAD (Cắt đầu/cuối, pad 200ms)", None),
        ("vad_compact", "Silero VAD (Cắt đầu/cuối + nén lặng >0.8s)", 800.0),
    ]

    audio_by_mode: Dict[str, Dict[str, tuple[np.ndarray, float, float]]] = {}
    vad_stats: Dict[str, Dict[str, float]] = {}

    # Warmup Silero VAD
    _ = vad.trim_audio(raw_audio[utterances[0].utt_id][0])

    for mode_key, mode_label, max_pause in modes:
        cache: Dict[str, tuple[np.ndarray, float, float]] = {}
        orig_durs, new_durs, vad_ms_list = [], [], []
        for u in utterances:
            wav, dur = raw_audio[u.utt_id]
            orig_durs.append(dur)
            if mode_key == "no_vad":
                cache[u.utt_id] = (wav, dur, 0.0)
                new_durs.append(dur)
                vad_ms_list.append(0.0)
            else:
                tr = vad.trim_audio(
                    wav,
                    threshold=0.35,
                    pad_ms=200.0,
                    max_internal_silence_ms=max_pause,
                )
                cache[u.utt_id] = (tr.wav, tr.trimmed_sec, tr.vad_ms)
                new_durs.append(tr.trimmed_sec)
                vad_ms_list.append(tr.vad_ms)
        audio_by_mode[mode_key] = cache
        vad_stats[mode_key] = {
            "label": mode_label,
            "avg_orig_sec": round(float(np.mean(orig_durs)), 2),
            "avg_trimmed_sec": round(float(np.mean(new_durs)), 2),
            "reduction_pct": round(100.0 * (1.0 - sum(new_durs) / max(sum(orig_durs), 1e-6)), 1),
            "vad_p50_ms": round(float(np.percentile(vad_ms_list, 50)), 1),
        }
        logger.info(
            "Mode [%s]: avg_dur %.2fs -> %.2fs (-%.1f%%) | VAD p50=%.1f ms",
            mode_key,
            vad_stats[mode_key]["avg_orig_sec"],
            vad_stats[mode_key]["avg_trimmed_sec"],
            vad_stats[mode_key]["reduction_pct"],
            vad_stats[mode_key]["vad_p50_ms"],
        )

    all_rows: List[Dict[str, Any]] = []
    for model_key in args.models:
        engine = load_engine(model_key, models_dir=models_dir, num_threads=args.threads)
        # Warmup
        for u in utterances[:3]:
            wav, dur = raw_audio[u.utt_id]
            _ = engine.score_utterance(
                wav=wav,
                duration_sec=dur,
                canonical_phones=u.canonical_phones,
                words=u.words,
                word_phone_counts=u.word_phone_counts,
            )

        for mode_key, mode_label, _ in modes:
            cache = audio_by_mode[mode_key]
            educa_scores, pred_scores = [], []
            e2e_ms, model_ms = [], []
            total_orig_sec = 0.0

            for u in utterances:
                wav, dur, v_ms = cache[u.utt_id]
                res = engine.score_utterance(
                    wav=wav,
                    duration_sec=dur,
                    canonical_phones=u.canonical_phones,
                    words=u.words,
                    word_phone_counts=u.word_phone_counts,
                )
                educa_scores.append(u.educa_score)
                pred_scores.append(res.sentence_score_100)
                model_ms.append(res.total_ms)
                e2e_ms.append(res.total_ms + v_ms)
                total_orig_sec += raw_audio[u.utt_id][1]

            pcc = safe_pearson(educa_scores, pred_scores)
            rho = safe_spearman(educa_scores, pred_scores)
            y_low = [1 if s < 60.0 else 0 for s in educa_scores]
            auc = roc_auc_binary(y_low, [-p for p in pred_scores])
            e2e_arr = np.asarray(e2e_ms, dtype=np.float64)
            rtf_orig = float((np.sum(e2e_arr) / 1000.0) / max(total_orig_sec, 1e-6))

            row = {
                "model_key": model_key,
                "mode_key": mode_key,
                "mode_label": mode_label,
                "avg_audio_sec": vad_stats[mode_key]["avg_trimmed_sec"],
                "vad_p50_ms": vad_stats[mode_key]["vad_p50_ms"],
                "e2e_p50_ms": round(float(np.percentile(e2e_arr, 50)), 1),
                "e2e_p95_ms": round(float(np.percentile(e2e_arr, 95)), 1),
                "rtf_vs_orig": round(rtf_orig, 4),
                "pcc_vs_educa": round(pcc, 3),
                "spearman_vs_educa": round(rho, 3),
                "low_score_auc": round(auc, 3),
                "avg_pred_score": round(float(np.mean(pred_scores)), 1),
            }
            all_rows.append(row)
            logger.info(
                "[%s | %s] E2E p50=%.1fms (p95=%.1fms, RTF=%.4f) | PCC=%.3f | Spearman=%.3f | AUC=%.3f | Avg=%.1f",
                model_key,
                mode_key,
                row["e2e_p50_ms"],
                row["e2e_p95_ms"],
                row["rtf_vs_orig"],
                row["pcc_vs_educa"],
                row["spearman_vs_educa"],
                row["low_score_auc"],
                row["avg_pred_score"],
            )
        del engine
        gc.collect()

    # Write Markdown report
    lines = [
        "# Benchmark A/B: Tác động của Silero VAD ONNX trên 60 câu thật học sinh Educa (CPU 4 threads)\n",
        "## 1. Thống kê cắt khoảng lặng bằng Silero VAD ONNX (`silero_vad.onnx`, 2.2 MB)\n",
    ]
    v_tbl = [
        [v["label"], f"{v['avg_orig_sec']:.2f}s", f"{v['avg_trimmed_sec']:.2f}s", f"-{v['reduction_pct']:.1f}%", f"{v['vad_p50_ms']:.1f} ms"]
        for v in vad_stats.values()
    ]
    lines.append(tabulate(v_tbl, headers=["Chế độ VAD", "TB Audio gốc", "TB sau VAD", "Giảm độ dài", "Chi phí VAD (p50)"], tablefmt="github"))
    lines.append("")

    lines.append("## 2. So sánh Hiệu năng & Độ khớp điểm Educa (End-to-End = VAD + Model ONNX)\n")
    t_rows = [
        [
            r["model_key"],
            r["mode_key"],
            f"{r['avg_audio_sec']:.2f}s",
            f"**{r['e2e_p50_ms']:.1f}**",
            f"{r['e2e_p95_ms']:.1f}",
            f"{r['rtf_vs_orig']:.4f}",
            f"**{r['pcc_vs_educa']:.3f}**",
            f"{r['spearman_vs_educa']:.3f}",
            f"{r['low_score_auc']:.3f}",
            f"{r['avg_pred_score']:.1f}",
        ]
        for r in all_rows
    ]
    lines.append(
        tabulate(
            t_rows,
            headers=[
                "Model",
                "Chế độ VAD",
                "TB Audio",
                "E2E p50 (ms)↓",
                "E2E p95 (ms)↓",
                "RTF↓",
                "PCC vs Educa↑",
                "Spearman↑",
                "Low-Score AUC↑",
                "Avg Score",
            ],
            tablefmt="github",
        )
    )
    lines.append("")

    Path(args.report_path).write_text("\n".join(lines), encoding="utf-8")
    out_json = Path(__file__).resolve().parents[1] / "results" / "vad_ab_benchmark.json"
    out_json.write_text(json.dumps({"vad_stats": vad_stats, "rows": all_rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved VAD A/B report -> %s", args.report_path)


if __name__ == "__main__":
    main()
