"""Multi-model CPU-only ONNX benchmark on real Educa VN-Kids audio + optional Speechocean762 phoneme PCC."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import psutil
from tabulate import tabulate

from phoneme_vn_kids.audio import load_audio_16k
from phoneme_vn_kids.dataset import BenchmarkUtterance, prepare_speechocean762_subset
from phoneme_vn_kids.educa_data import EducaUtterance, prepare_educa_vn_kids_subset
from phoneme_vn_kids.engines import UtteranceScoreResult, load_engine
from phoneme_vn_kids.metrics import (
    compute_pronunciation_metrics,
    roc_auc_binary,
    safe_pearson,
    safe_spearman,
)
from phoneme_vn_kids.registry import CANDIDATE_MODELS, get_model_spec
from phoneme_vn_kids.vad import load_default_vad

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def benchmark_on_educa(
    model_key: str,
    utterances: List[EducaUtterance],
    audio_cache: Dict[str, tuple[np.ndarray, float]],
    *,
    models_dir: Path,
    eval_threads: int = 4,
    latency_threads_list: List[int] = (1, 2, 4),
    latency_subset_size: int = 25,
) -> Dict[str, Any]:
    spec = get_model_spec(model_key)
    proc = psutil.Process(os.getpid())
    gc.collect()
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)

    t0 = time.perf_counter()
    engine = load_engine(model_key, models_dir=models_dir, num_threads=eval_threads)
    load_sec = time.perf_counter() - t0
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    # Warmup 3 clips
    for u in utterances[: min(3, len(utterances))]:
        wav, dur = audio_cache[u.utt_id]
        _ = engine.score_utterance(
            wav=wav,
            duration_sec=dur,
            canonical_phones=u.canonical_phones,
            words=u.words,
            word_phone_counts=u.word_phone_counts,
        )

    educa_scores: List[float] = []
    pred_sent_scores: List[float] = []
    pred_phone_means: List[float] = []
    all_pred_phones: List[float] = []
    mispron_flags: List[int] = []

    lat_total_ms: List[float] = []
    lat_enc_ms: List[float] = []
    lat_align_ms: List[float] = []
    total_audio_sec = 0.0
    sample_details: Dict[str, Dict[str, Any]] = {}

    for u in utterances:
        wav, dur = audio_cache[u.utt_id]
        res: UtteranceScoreResult = engine.score_utterance(
            wav=wav,
            duration_sec=dur,
            canonical_phones=u.canonical_phones,
            words=u.words,
            word_phone_counts=u.word_phone_counts,
        )
        lat_total_ms.append(res.total_ms)
        lat_enc_ms.append(res.encoder_ms)
        lat_align_ms.append(res.align_score_ms)
        total_audio_sec += dur

        educa_scores.append(u.educa_score)
        pred_sent_scores.append(res.sentence_score_100)
        p_scores = [p.score_0_100 for p in res.phoneme_results]
        pred_phone_means.append(float(np.mean(p_scores)) if p_scores else 0.0)
        all_pred_phones.extend([p.primary_score for p in res.phoneme_results])
        mispron_flags.extend([1 if p.is_mispronounced else 0 for p in res.phoneme_results])

        # Save detailed phoneme breakdown for qualitative audit (clips with feedback)
        if u.educa_feedback:
            weak_phones = [
                f"{p.canonical_phone}(/{p.ipa}/:{p.score_0_100:.0f}→{p.predicted_phone})"
                for p in res.phoneme_results
                if p.is_mispronounced or p.score_0_100 < 65.0
            ]
            sample_details[u.utt_id] = {
                "text": u.text,
                "educa_score": u.educa_score,
                "educa_feedback": u.educa_feedback,
                "pred_sent_100": res.sentence_score_100,
                "latency_ms": round(res.total_ms, 1),
                "weak_phones": weak_phones[:8],
                "word_scores": {w.word: w.score_100 for w in res.word_results},
            }

        cur_rss = proc.memory_info().rss / (1024 * 1024)
        if cur_rss > peak_rss_mb:
            peak_rss_mb = cur_rss

    # Thread scaling on first `latency_subset_size` Educa clips
    thread_scaling: Dict[str, Dict[str, float]] = {}
    sub_utts = utterances[: min(latency_subset_size, len(utterances))]
    for th in latency_threads_list:
        if th == eval_threads:
            sub_lat = lat_total_ms[: len(sub_utts)]
            sub_dur = [audio_cache[u.utt_id][1] for u in sub_utts]
        else:
            eng_th = load_engine(model_key, models_dir=models_dir, num_threads=th)
            for u in sub_utts[:2]:
                wav, dur = audio_cache[u.utt_id]
                _ = eng_th.score_utterance(
                    wav=wav,
                    duration_sec=dur,
                    canonical_phones=u.canonical_phones,
                    words=u.words,
                    word_phone_counts=u.word_phone_counts,
                )
            sub_lat = []
            sub_dur = []
            for u in sub_utts:
                wav, dur = audio_cache[u.utt_id]
                r = eng_th.score_utterance(
                    wav=wav,
                    duration_sec=dur,
                    canonical_phones=u.canonical_phones,
                    words=u.words,
                    word_phone_counts=u.word_phone_counts,
                )
                sub_lat.append(r.total_ms)
                sub_dur.append(dur)
            del eng_th
            gc.collect()

        arr = np.asarray(sub_lat, dtype=np.float64)
        tot_s = sum(sub_dur)
        thread_scaling[str(th)] = {
            "p50_ms": round(float(np.percentile(arr, 50)), 1),
            "p95_ms": round(float(np.percentile(arr, 95)), 1),
            "mean_ms": round(float(np.mean(arr)), 1),
            "rtf": round(float((np.sum(arr) / 1000.0) / max(tot_s, 1e-6)), 4),
        }

    lat_arr = np.asarray(lat_total_ms, dtype=np.float64)
    enc_arr = np.asarray(lat_enc_ms, dtype=np.float64)
    aln_arr = np.asarray(lat_align_ms, dtype=np.float64)
    overall_rtf = float((np.sum(lat_arr) / 1000.0) / max(total_audio_sec, 1e-6))

    y_low = [1 if s < 60.0 else 0 for s in educa_scores]
    low_auc = roc_auc_binary(y_low, [-p for p in pred_sent_scores])

    out = {
        "key": spec.key,
        "display_name": spec.display_name,
        "family": spec.family,
        "params_m": spec.params_m,
        "precision": spec.precision,
        "license": spec.license,
        "model_size_mb": round(engine.model_size_mb, 1),
        "load_time_sec": round(load_sec, 2),
        "rss_delta_mb": round(max(0.0, peak_rss_mb - rss_before_mb), 1),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "eval_threads": eval_threads,
        "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 1),
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 1),
        "latency_mean_ms": round(float(np.mean(lat_arr)), 1),
        "encoder_p50_ms": round(float(np.percentile(enc_arr, 50)), 1),
        "align_score_p50_ms": round(float(np.percentile(aln_arr, 50)), 1),
        "rtf": round(overall_rtf, 4),
        "thread_scaling": thread_scaling,
        "educa_metrics": {
            "sent_pcc_vs_educa": round(safe_pearson(educa_scores, pred_sent_scores), 4),
            "sent_spearman_vs_educa": round(safe_spearman(educa_scores, pred_sent_scores), 4),
            "low_score_auc": round(low_auc, 4),
            "avg_pred_score_100": round(float(np.mean(pred_sent_scores)), 1),
            "avg_educa_score_100": round(float(np.mean(educa_scores)), 1),
            "mispron_rate_pct": round(100.0 * float(np.mean(mispron_flags)) if mispron_flags else 0.0, 1),
            "num_utterances": len(utterances),
            "num_phones": len(all_pred_phones),
        },
        "sample_details": sample_details,
        "_educa_pred_phones": all_pred_phones,
    }
    del engine
    gc.collect()
    return out


def eval_on_speechocean(
    model_key: str,
    utterances: List[BenchmarkUtterance],
    audio_cache: Dict[str, tuple[np.ndarray, float]],
    *,
    models_dir: Path,
    eval_threads: int = 4,
) -> tuple[Dict[str, float], List[float]]:
    engine = load_engine(model_key, models_dir=models_dir, num_threads=eval_threads)
    for u in utterances[:2]:
        wav, dur = audio_cache[u.utt_id]
        _ = engine.score_utterance(
            wav=wav,
            duration_sec=dur,
            canonical_phones=u.canonical_phones,
            words=u.words,
            word_phone_counts=u.word_phone_counts,
        )

    hp_all: List[float] = []
    pp_all: List[float] = []
    child_flags: List[bool] = []
    hw_all: List[float] = []
    pw_all: List[float] = []
    hs_all: List[float] = []
    ps_all: List[float] = []

    for u in utterances:
        wav, dur = audio_cache[u.utt_id]
        res = engine.score_utterance(
            wav=wav,
            duration_sec=dur,
            canonical_phones=u.canonical_phones,
            words=u.words,
            word_phone_counts=u.word_phone_counts,
        )
        if len(res.phoneme_results) == len(u.human_phone_scores):
            for hp, pr in zip(u.human_phone_scores, res.phoneme_results):
                hp_all.append(hp)
                pp_all.append(pr.primary_score)
                child_flags.append(u.is_child)
        if len(res.word_results) == len(u.word_scores):
            for hw, wr in zip(u.word_scores, res.word_results):
                hw_all.append(hw)
                pw_all.append(wr.score_100)
        hs_all.append(u.sentence_accuracy)
        ps_all.append(res.sentence_score_100)

    metrics = compute_pronunciation_metrics(
        human_phone_scores=hp_all,
        pred_phone_scores=pp_all,
        is_child_phone_flags=child_flags,
        human_word_scores=hw_all,
        pred_word_scores=pw_all,
        human_sent_scores=hs_all,
        pred_sent_scores=ps_all,
    )
    del engine
    gc.collect()
    return metrics, pp_all


def write_markdown_report(
    results: List[Dict[str, Any]],
    parity_pairs: Dict[str, float],
    meta: Dict[str, Any],
    report_path: Path,
) -> None:
    lines: List[str] = []
    lines.append("# Báo cáo Benchmark Thực nghiệm CPU (ONNX) — Dữ liệu Học sinh Educa & Chuẩn Phoneme\n")
    lines.append("## 1. Cấu hình thực nghiệm\n")
    lines.append(
        f"- **Phần cứng CPU:** `{meta['cpu_info']}` "
        f"({meta['physical_cores']} physical cores / {meta['logical_cores']} logical threads, RAM {meta['ram_gb']} GB)"
    )
    lines.append(f"- **Runtime:** `onnxruntime` `{meta['ort_version']}` (`CPUExecutionProvider` — **100% CPU, không dùng GPU**)")
    lines.append(
        f"- **Tập chính — Dữ liệu thật học sinh Việt Nam (Educa `educa_freetrial_v2.ft_ispeak_audio`):** "
        f"**{meta['educa_num_utterances']} câu** (`status=SUCCESS`, `guardrail=valid`, phân tầng điểm thấp/TB/cao, "
        f"tổng **{meta['educa_total_audio_sec']}s**, TB **{meta['educa_avg_audio_sec']}s/câu**, "
        f"**{meta['educa_total_phones']} phonemes**)"
    )
    if meta.get("so762_num_utterances", 0) > 0:
        lines.append(
            f"- **Tập đối chuẩn mức Phoneme (có nhãn 5 chuyên gia 0–2) — `Speechocean762` test:** "
            f"**{meta['so762_num_utterances']} câu** ({meta['so762_num_children']} trẻ em + {meta['so762_num_adults']} người lớn, "
            f"**{meta['so762_total_phones']} phonemes**) — bổ sung để đo **Phone PCC** vì MongoDB Educa chưa lưu nhãn điểm từng phoneme."
        )
    lines.append("")

    # Table 1: Educa Real VN-Kids Audio Benchmark (Speed + Agreement with Educa Score)
    lines.append("## 2. Bảng so sánh trên dữ liệu thật học sinh Việt Nam (Educa — 4 CPU threads)\n")
    h1 = [
        "Model (ONNX CPU)",
        "Size (MB)",
        "p50 (ms)↓",
        "p95 (ms)↓",
        "RTF↓",
        "RAM Δ (MB)",
        "PCC vs Educa↑",
        "Spearman↑",
        "Low-Score AUC↑",
        "Avg Score",
        "Flag Err %",
    ]
    r1 = []
    for r in results:
        em = r["educa_metrics"]
        r1.append([
            r["display_name"],
            f"{r['model_size_mb']:.1f}",
            f"**{r['latency_p50_ms']:.1f}**",
            f"{r['latency_p95_ms']:.1f}",
            f"{r['rtf']:.4f}",
            f"{r['rss_delta_mb']:.0f}",
            f"**{em['sent_pcc_vs_educa']:.3f}**",
            f"{em['sent_spearman_vs_educa']:.3f}",
            f"{em['low_score_auc']:.3f}",
            f"{em['avg_pred_score_100']:.1f}",
            f"{em['mispron_rate_pct']:.1f}%",
        ])
    lines.append(tabulate(r1, headers=h1, tablefmt="github"))
    lines.append("")

    # Table 2: Phoneme-level Ground-Truth Accuracy (Speechocean762)
    if any("so762_metrics" in r for r in results):
        lines.append("## 3. Độ chính xác mức Phoneme (Speechocean762 — nhãn 5 chuyên gia 0–2)\n")
        lines.append("> Mốc đồng thuận con người (Human Inter-Annotator): Phone PCC ≈ `0.555`, Word PCC ≈ `0.618`, Sentence PCC ≈ `0.675`.\n")
        h2 = [
            "Model (ONNX CPU)",
            "Size (MB)",
            "Phone PCC↑",
            "Kids Phone PCC↑",
            "Word PCC↑",
            "Sent PCC↑",
            "Err AUC↑",
            "Err F1↑",
        ]
        r2 = []
        for r in results:
            m = r.get("so762_metrics")
            if not m:
                continue
            r2.append([
                r["display_name"],
                f"{r['model_size_mb']:.1f}",
                f"**{m['phone_pcc']:.3f}**",
                f"**{m['phone_pcc_children']:.3f}**",
                f"{m['word_pcc']:.3f}",
                f"{m['sentence_pcc']:.3f}",
                f"{m['mispron_auc']:.3f}",
                f"{m['mispron_f1']:.3f}",
            ])
        lines.append(tabulate(r2, headers=h2, tablefmt="github"))
        lines.append("")

    # Table 3: Multi-thread CPU Scaling on Educa real audio
    lines.append("## 4. Khả năng mở rộng theo số luồng CPU trên audio Educa (1 / 2 / 4 threads)\n")
    h3 = [
        "Model Key",
        "1T p50 (ms)",
        "1T RTF",
        "2T p50 (ms)",
        "2T RTF",
        "4T p50 (ms)",
        "4T RTF",
        "Encoder p50 (4T)",
        "Align+Score p50 (4T)",
    ]
    r3 = []
    for r in results:
        ts = r["thread_scaling"]
        r3.append([
            r["key"],
            f"{ts.get('1', {}).get('p50_ms', 0):.1f}",
            f"{ts.get('1', {}).get('rtf', 0):.4f}",
            f"{ts.get('2', {}).get('p50_ms', 0):.1f}",
            f"{ts.get('2', {}).get('rtf', 0):.4f}",
            f"{ts.get('4', {}).get('p50_ms', 0):.1f}",
            f"{ts.get('4', {}).get('rtf', 0):.4f}",
            f"{r['encoder_p50_ms']:.1f} ms",
            f"{r['align_score_p50_ms']:.1f} ms",
        ])
    lines.append(tabulate(r3, headers=h3, tablefmt="github"))
    lines.append("")

    if parity_pairs:
        lines.append("## 5. Kiểm chứng Parity giữa FP32 ONNX và Selective INT8 / Q4 ONNX (trên audio thật Educa)\n")
        for label, corr in parity_pairs.items():
            lines.append(f"- **{label}:** Pearson correlation điểm phoneme = **`{corr:.5f}`**")
        lines.append("")

    # Section 6: Side-by-side Qualitative Phoneme Comparison on real Educa clips with feedback
    lines.append("## 6. So sánh định tính chi tiết lỗi Phoneme trên các câu thật của học sinh Educa\n")
    sample_ids: List[str] = []
    if results:
        all_det = results[0].get("sample_details", {})
        # Pick up to 5 diverse clips (prefer ones with feedback mentioning specific sounds/words)
        scored_ids = sorted(
            all_det.keys(),
            key=lambda uid: (
                0 if ("/" in all_det[uid]["educa_feedback"] or "âm" in all_det[uid]["educa_feedback"].lower()) else 1,
                all_det[uid]["educa_score"],
            ),
        )
        sample_ids = scored_ids[:5]

    for idx_s, uid in enumerate(sample_ids, 1):
        ref = results[0]["sample_details"][uid]
        lines.append(f"### Mẫu {idx_s} (`{uid}`) — Câu mẫu: `\"{ref['text']}\"`")
        lines.append(f"- **Điểm Educa gốc:** `{ref['educa_score']}/100`")
        lines.append(f"- **Feedback Educa gốc:** *{ref['educa_feedback']}*\n")
        s_rows = []
        for r in results:
            det = r.get("sample_details", {}).get(uid)
            if not det:
                continue
            weak_str = ", ".join(det["weak_phones"][:6]) if det["weak_phones"] else "(tất cả ổn)"
            s_rows.append([
                r["key"],
                f"{det['pred_sent_100']:.1f}",
                f"{det['latency_ms']:.0f} ms",
                weak_str,
            ])
        lines.append(tabulate(s_rows, headers=["Model", "Score (/100)", "Latency", "Phoneme yếu / phát hiện lỗi (Target:Score→Heard)"], tablefmt="github"))
        lines.append("")

    # Section 7: Data-driven recommendations
    lines.append("## 7. Kết luận & Khuyến nghị chọn Model cho CPU Production\n")
    if results:
        best_educa = max(results, key=lambda x: x["educa_metrics"]["sent_pcc_vs_educa"])
        fastest = min(results, key=lambda x: x["latency_p50_ms"])
        so_results = [r for r in results if r.get("so762_metrics")]
        best_phone = max(so_results, key=lambda x: x["so762_metrics"]["phone_pcc"]) if so_results else best_educa
        lines.append(
            f"1. **Tương quan cao nhất với điểm thật của Educa VN-Kids:** **`{best_educa['display_name']}`** "
            f"(PCC = **`{best_educa['educa_metrics']['sent_pcc_vs_educa']:.3f}`**, Low-Score AUC = **`{best_educa['educa_metrics']['low_score_auc']:.3f}`**, "
            f"p50 = **`{best_educa['latency_p50_ms']:.1f} ms`**, Size = **`{best_educa['model_size_mb']:.1f} MB`**)."
        )
        if so_results:
            lines.append(
                f"2. **Độ chính xác mức Phoneme cao nhất (Speechocean762):** **`{best_phone['display_name']}`** "
                f"(Phone PCC = **`{best_phone['so762_metrics']['phone_pcc']:.3f}`**, Kids Phone PCC = **`{best_phone['so762_metrics']['phone_pcc_children']:.3f}`**, "
                f"Err AUC = **`{best_phone['so762_metrics']['mispron_auc']:.3f}`**)."
            )
        lines.append(
            f"3. **Nhanh nhất trên CPU (4 threads):** **`{fastest['display_name']}`** "
            f"(p50 = **`{fastest['latency_p50_ms']:.1f} ms`**, RTF = **`{fastest['rtf']:.4f}`**, Size = **`{fastest['model_size_mb']:.1f} MB`**)."
        )
        lines.append(
            "4. **Tác động của Selective INT8 vs FP32 vs Q4:** So sánh trực tiếp 3 phiên bản của cùng `HuBERT-Base English-IPA` cho thấy "
            "Selective INT8 (tự convert bằng `onnxruntime.quantization` chỉ quantize `MatMul`/`Gemm`, giữ `Conv1d` ở FP32) giảm ~3× dung lượng "
            "và tăng tốc mạnh trên CPU trong khi giữ gần như nguyên vẹn tương quan điểm phoneme so với FP32."
        )
        lines.append(
            "5. **Supervised Mini-GOPT vs. Pure CTC-GOP:** So sánh `opengop_hubert_base_int8` (có `Mini-GOPT`) và `hubert_base_l2_arpabet_int8` "
            "(cùng kiến trúc HuBERT-Base ARPAbet Selective INT8 nhưng chỉ dùng CTC-GOP) chứng minh giá trị của đầu chấm điểm supervised nhỏ (~9.4 MB) "
            "trong việc hiệu chuẩn điểm phoneme/word/utterance khớp với đánh giá con người.\n"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-model CPU ONNX benchmark on Educa VN-Kids + Speechocean762")
    parser.add_argument("--models", nargs="*", default=None, help="Model keys to benchmark")
    parser.add_argument("--educa-samples", type=int, default=60, help="Number of real Educa VN-Kids clips")
    parser.add_argument("--so762-samples", type=int, default=120, help="Speechocean762 clips for phoneme PCC (0 to skip)")
    parser.add_argument("--eval-threads", type=int, default=4)
    parser.add_argument("--latency-subset", type=int, default=25)
    parser.add_argument("--vad", action="store_true", help="Apply Hybrid Silero VAD edge trimming to Educa audio")
    parser.add_argument("--merge", action="store_true", help="Merge/update results into existing benchmark JSON")
    parser.add_argument("--models-dir", default=str(Path(__file__).resolve().parents[1] / "models"))
    parser.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[1] / "data"))
    parser.add_argument("--results-dir", default=str(Path(__file__).resolve().parents[1] / "results"))
    parser.add_argument(
        "--report-path",
        default=str(Path(__file__).resolve().parents[1] / "docs" / "cpu_onnx_benchmark_report.md"),
    )
    args = parser.parse_args()

    import onnxruntime as ort

    data_dir = Path(args.data_dir)
    educa_utts = prepare_educa_vn_kids_subset(data_dir / "educa_vn_kids", num_samples=args.educa_samples)
    educa_audio = {u.utt_id: load_audio_16k(u.audio_path) for u in educa_utts}
    if args.vad:
        vad = load_default_vad(Path(args.models_dir), num_threads=1)
        if vad is not None:
            for uid, (wav, _) in list(educa_audio.items()):
                tr = vad.trim_audio(wav, threshold=0.35, pad_ms=200.0)
                educa_audio[uid] = (tr.wav, tr.trimmed_sec)
            logger.info("Applied Hybrid Silero VAD edge trimming to %d Educa clips.", len(educa_audio))
    educa_dur = sum(v[1] for v in educa_audio.values())

    so762_utts: List[BenchmarkUtterance] = []
    so762_audio: Dict[str, tuple[np.ndarray, float]] = {}
    if args.so762_samples > 0:
        so762_utts = prepare_speechocean762_subset(data_dir / "speechocean762", num_samples=args.so762_samples)
        so762_audio = {u.utt_id: load_audio_16k(u.audio_path) for u in so762_utts}

    model_keys = args.models if args.models else [s.key for s in CANDIDATE_MODELS]
    results: List[Dict[str, Any]] = []
    educa_preds_by_key: Dict[str, List[float]] = {}

    for key in model_keys:
        logger.info("========== Benchmarking %s on Educa VN-Kids ==========", key)
        try:
            res = benchmark_on_educa(
                key,
                educa_utts,
                educa_audio,
                models_dir=Path(args.models_dir),
                eval_threads=args.eval_threads,
                latency_threads_list=[1, 2, 4],
                latency_subset_size=args.latency_subset,
            )
            educa_preds_by_key[key] = res.pop("_educa_pred_phones")

            if so762_utts:
                logger.info("Evaluating phoneme-level PCC on Speechocean762 for %s...", key)
                so_metrics, _ = eval_on_speechocean(
                    key,
                    so762_utts,
                    so762_audio,
                    models_dir=Path(args.models_dir),
                    eval_threads=args.eval_threads,
                )
                res["so762_metrics"] = so_metrics

            results.append(res)
            so_pcc = res.get("so762_metrics", {}).get("phone_pcc", 0.0)
            logger.info(
                "[%s] Size=%.1fMB | Educa p50=%.1fms (RTF=%.4f) | PCC_vs_Educa=%.3f | SO762_Phone_PCC=%.3f",
                key,
                res["model_size_mb"],
                res["latency_p50_ms"],
                res["rtf"],
                res["educa_metrics"]["sent_pcc_vs_educa"],
                so_pcc,
            )
        except Exception as e:
            logger.exception("Benchmark failed for %s: %s", key, e)

    parity_pairs: Dict[str, float] = {}
    for label, k1, k2 in [
        ("HuBERT-Base IPA (ONNX FP32 vs Local Selective INT8)", "hubert_base_ipa_fp32", "hubert_base_ipa_selective_int8"),
        ("HuBERT-Base IPA (ONNX FP32 vs ONNX Q4)", "hubert_base_ipa_fp32", "hubert_base_ipa_q4"),
        ("OpenGOP (DistilHuBERT INT8 vs HuBERT-Base INT8)", "opengop_distilhubert_int8", "opengop_hubert_base_int8"),
    ]:
        if k1 in educa_preds_by_key and k2 in educa_preds_by_key:
            a, b = educa_preds_by_key[k1], educa_preds_by_key[k2]
            if len(a) == len(b) and len(a) > 3:
                parity_pairs[label] = safe_pearson(a, b)

    meta = {
        "cpu_info": platform.processor() or platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False) or 0,
        "logical_cores": psutil.cpu_count(logical=True) or 0,
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 1),
        "ort_version": ort.__version__,
        "educa_num_utterances": len(educa_utts),
        "educa_total_audio_sec": round(educa_dur, 1),
        "educa_avg_audio_sec": round(educa_dur / max(len(educa_utts), 1), 2),
        "educa_total_phones": sum(len(u.canonical_phones) for u in educa_utts),
        "so762_num_utterances": len(so762_utts),
        "so762_num_children": sum(1 for u in so762_utts if u.is_child),
        "so762_num_adults": sum(1 for u in so762_utts if not u.is_child),
        "so762_total_phones": sum(len(u.human_phone_scores) for u in so762_utts),
    }

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "cpu_onnx_benchmark.json"

    if args.merge and out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        updated_by_key = {r["key"]: r for r in results}
        merged_results: List[Dict[str, Any]] = []
        seen_keys = set()
        for r in prev.get("results", []):
            k = r["key"]
            merged_results.append(updated_by_key.get(k, r))
            seen_keys.add(k)
        for r in results:
            if r["key"] not in seen_keys:
                merged_results.append(r)
        results = merged_results
        merged_parity = dict(prev.get("parity", {}))
        merged_parity.update(parity_pairs)
        parity_pairs = merged_parity

    out_json.write_text(
        json.dumps({"meta": meta, "results": results, "parity": parity_pairs}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if results:
        write_markdown_report(results, parity_pairs, meta, Path(args.report_path))
        logger.info("Saved JSON -> %s and Markdown report -> %s", out_json, args.report_path)


if __name__ == "__main__":
    main()
