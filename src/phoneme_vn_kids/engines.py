"""Unified CPU-only ONNX Runtime inference engines for phoneme pronunciation assessment."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import onnxruntime as ort

from phoneme_vn_kids.alignment import (
    AlignedPhoneme,
    ctc_viterbi_align,
    log_softmax,
    score_aligned_phonemes_ctc_gop,
)
from phoneme_vn_kids.audio import normalize_waveform
from phoneme_vn_kids.g2p import arpabet_to_ipa, map_arpabet_sequence_to_vocab, strip_stress
from phoneme_vn_kids.registry import ModelSpec, get_model_spec


@dataclass
class PhonemeScoreItem:
    index: int
    canonical_phone: str
    ipa: str
    start_sec: float
    end_sec: float
    primary_score: float     # Used for PCC evaluation (0..2 for GOPT, blended GOP for CTC-GOP)
    score_0_100: float
    gop_raw: float
    predicted_phone: str
    is_mispronounced: bool


@dataclass
class WordScoreItem:
    word: str
    phones: List[str]
    score_100: float


@dataclass
class UtteranceScoreResult:
    model_key: str
    model_name: str
    model_size_mb: float
    audio_sec: float
    encoder_ms: float
    align_score_ms: float
    total_ms: float
    rtf: float
    sentence_score_100: float
    phoneme_results: List[PhonemeScoreItem] = field(default_factory=list)
    word_results: List[WordScoreItem] = field(default_factory=list)
    extra_utterance_scores: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_key": self.model_key,
            "model_name": self.model_name,
            "model_size_mb": self.model_size_mb,
            "audio_sec": round(self.audio_sec, 3),
            "encoder_ms": round(self.encoder_ms, 2),
            "align_score_ms": round(self.align_score_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "rtf": round(self.rtf, 4),
            "sentence_score_100": round(self.sentence_score_100, 2),
            "extra_utterance_scores": self.extra_utterance_scores,
            "word_results": [w.__dict__ for w in self.word_results],
            "phoneme_results": [p.__dict__ for p in self.phoneme_results],
        }


def _make_cpu_session(onnx_path: Path, num_threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def _aggregate_word_scores(
    words: Sequence[str],
    word_phone_counts: Sequence[int],
    phoneme_items: Sequence[PhonemeScoreItem],
) -> List[WordScoreItem]:
    out: List[WordScoreItem] = []
    offset = 0
    for w, cnt in zip(words, word_phone_counts):
        chunk = phoneme_items[offset : offset + cnt]
        offset += cnt
        if not chunk:
            continue
        sc = float(np.mean([p.score_0_100 for p in chunk]))
        out.append(
            WordScoreItem(
                word=w,
                phones=[p.canonical_phone for p in chunk],
                score_100=round(sc, 2),
            )
        )
    return out


class BasePhonemeEngine:
    model_key: str
    model_name: str
    model_size_mb: float

    def score_utterance(
        self,
        *,
        wav: np.ndarray,
        duration_sec: float,
        canonical_phones: Sequence[str],
        words: Sequence[str],
        word_phone_counts: Sequence[int],
    ) -> UtteranceScoreResult:
        raise NotImplementedError


class CtcGopOnnxEngine(BasePhonemeEngine):
    """Pure CPU ONNX Runtime engine for CTC phoneme encoders + Viterbi Forced Alignment + GOP."""

    def __init__(
        self,
        spec: ModelSpec,
        onnx_path: Path,
        vocab_path: Path,
        meta_path: Path,
        num_threads: int = 4,
    ) -> None:
        self.spec = spec
        self.model_key = spec.key
        self.model_name = spec.display_name
        self.onnx_path = Path(onnx_path)
        self.meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        self.vocab: Dict[str, int] = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.id_to_token: Dict[int, str] = {int(v): str(k) for k, v in self.vocab.items()}
        self.blank_id = int(self.meta.get("blank_id", 0))
        self.ignore_ids = [int(i) for i in self.meta.get("ignore_ids", [self.blank_id])]
        # Some HF CTC models emit word-delimiter ('|' or ' ') heavily on silence/blank frames.
        self.silence_absorb_ids = sorted(
            {
                int(self.vocab[tok])
                for tok in ("|", " ", "[SIL]", "sil", "h#", "pau")
                if tok in self.vocab and int(self.vocab[tok]) != self.blank_id
            }
        )
        self.vocab_type = str(self.meta.get("vocab_type", spec.vocab_type))
        self.frame_shift_sec = float(self.meta.get("frame_shift_sec", 0.02))

        size_bytes = self.onnx_path.stat().st_size
        ext_data = self.onnx_path.parent / (self.onnx_path.name + "_data")
        if ext_data.exists():
            size_bytes += ext_data.stat().st_size
        self.model_size_mb = size_bytes / (1024 * 1024)

        self.session = _make_cpu_session(self.onnx_path, num_threads=num_threads)
        self.input_name = self.session.get_inputs()[0].name
        self.input_names = [i.name for i in self.session.get_inputs()]

    def score_utterance(
        self,
        *,
        wav: np.ndarray,
        duration_sec: float,
        canonical_phones: Sequence[str],
        words: Sequence[str],
        word_phone_counts: Sequence[int],
    ) -> UtteranceScoreResult:
        t_start = time.perf_counter()

        norm_wav = normalize_waveform(wav)[None, :]
        feeds: Dict[str, np.ndarray] = {self.input_name: norm_wav}
        if "attention_mask" in self.input_names:
            feeds["attention_mask"] = np.ones(norm_wav.shape, dtype=np.int64)

        t_enc0 = time.perf_counter()
        logits = self.session.run(None, feeds)[0][0]  # [T, V]
        encoder_ms = (time.perf_counter() - t_enc0) * 1000.0

        t_aln0 = time.perf_counter()
        log_probs = log_softmax(logits, axis=-1)
        # Fold silence/word-delimiter tokens ('|', ' ', sil) into the CTC blank channel so
        # Viterbi forced alignment never gets trapped stretching a phoneme across silence.
        if self.silence_absorb_ids:
            log_probs = log_probs.copy()
            for sid in self.silence_absorb_ids:
                if 0 <= sid < log_probs.shape[1]:
                    log_probs[:, self.blank_id] = np.logaddexp(
                        log_probs[:, self.blank_id], log_probs[:, sid]
                    )
                    log_probs[:, sid] = -30.0
        frame_shift = duration_sec / max(log_probs.shape[0], 1)

        target_ids, orig_indices = map_arpabet_sequence_to_vocab(
            canonical_phones, self.vocab, vocab_type=self.vocab_type
        )
        mapped_phones = [canonical_phones[i] for i in orig_indices]

        aligned: List[AlignedPhoneme] = score_aligned_phonemes_ctc_gop(
            log_probs=log_probs,
            canonical_phones=mapped_phones,
            target_ids=target_ids,
            id_to_token=self.id_to_token,
            ipa_lookup=arpabet_to_ipa,
            blank_id=self.blank_id,
            ignore_ids=self.ignore_ids,
            frame_shift_sec=frame_shift,
        )

        # Map back to full canonical_phones length (preserving 1-to-1 alignment with human labels)
        aligned_by_orig: Dict[int, AlignedPhoneme] = {
            orig_idx: item for orig_idx, item in zip(orig_indices, aligned)
        }
        phoneme_items: List[PhonemeScoreItem] = []
        for idx, ph in enumerate(canonical_phones):
            al = aligned_by_orig.get(idx)
            if al is None:
                phoneme_items.append(
                    PhonemeScoreItem(
                        index=idx,
                        canonical_phone=ph,
                        ipa=arpabet_to_ipa(ph),
                        start_sec=0.0,
                        end_sec=0.0,
                        primary_score=0.0,
                        score_0_100=50.0,
                        gop_raw=-4.0,
                        predicted_phone="?",
                        is_mispronounced=False,
                    )
                )
            else:
                # Use blended GOP (peak + mean) as continuous primary score for PCC
                blended_gop = 0.7 * al.gop_peak + 0.3 * al.gop_mean
                phoneme_items.append(
                    PhonemeScoreItem(
                        index=idx,
                        canonical_phone=ph,
                        ipa=al.ipa,
                        start_sec=al.start_sec,
                        end_sec=al.end_sec,
                        primary_score=round(blended_gop, 4),
                        score_0_100=al.score_0_100,
                        gop_raw=round(al.gop_peak, 4),
                        predicted_phone=al.predicted_phone,
                        is_mispronounced=al.is_mispronounced,
                    )
                )

        word_items = _aggregate_word_scores(words, word_phone_counts, phoneme_items)
        sent_score = float(np.mean([p.score_0_100 for p in phoneme_items])) if phoneme_items else 0.0
        align_score_ms = (time.perf_counter() - t_aln0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0
        rtf = (total_ms / 1000.0) / max(duration_sec, 1e-6)

        return UtteranceScoreResult(
            model_key=self.model_key,
            model_name=self.model_name,
            model_size_mb=round(self.model_size_mb, 2),
            audio_sec=duration_sec,
            encoder_ms=encoder_ms,
            align_score_ms=align_score_ms,
            total_ms=total_ms,
            rtf=rtf,
            sentence_score_100=round(sent_score, 2),
            phoneme_results=phoneme_items,
            word_results=word_items,
        )


def load_engine(model_key: str, *, models_dir: Path, num_threads: int = 4) -> BasePhonemeEngine:
    """Factory to instantiate any benchmark candidate engine by key."""
    spec = get_model_spec(model_key)
    models_dir = Path(models_dir)

    if spec.engine_type == "hf_ctc_export":
        safe_name = spec.hf_repo_id.replace("/", "__")
        mdir = models_dir / safe_name
        onnx_file = mdir / ("model.fp32.onnx" if spec.precision == "fp32" else "model.int8.onnx")
        return CtcGopOnnxEngine(
            spec=spec,
            onnx_path=onnx_file,
            vocab_path=mdir / "vocab.json",
            meta_path=mdir / "export_meta.json",
            num_threads=num_threads,
        )

    if spec.engine_type in ("hf_onnx_ctc", "onnx_selective_int8"):
        mdir = models_dir / spec.key
        return CtcGopOnnxEngine(
            spec=spec,
            onnx_path=mdir / "model.onnx",
            vocab_path=mdir / "vocab.json",
            meta_path=mdir / "export_meta.json",
            num_threads=num_threads,
        )

    if spec.engine_type == "opengop_onnx":
        from phoneme_vn_kids.opengop_engine import OpenGopOnnxEngine

        mdir = models_dir / spec.key
        return OpenGopOnnxEngine(spec=spec, model_dir=mdir, num_threads=num_threads)

    raise ValueError(f"Unknown engine_type: {spec.engine_type}")
