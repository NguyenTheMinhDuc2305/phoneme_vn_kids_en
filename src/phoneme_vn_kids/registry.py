"""Catalog of candidate ONNX CPU models for phoneme pronunciation assessment benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    family: str
    params_m: float
    hf_repo_id: str
    engine_type: str       # "opengop_onnx" | "hf_onnx_ctc" | "onnx_selective_int8" | "hf_ctc_export"
    precision: str         # "fp32" | "selective_int8" | "int8" | "q4"
    vocab_type: str        # "arpabet" | "ipa" | "auto"
    license: str
    onnx_filename: str = ""
    vocab_repo_id: str = ""  # Optional separate HF repo for vocab.json
    source_key: str = ""   # For local FP32 -> Selective INT8 conversion
    notes: str = ""


CANDIDATE_MODELS: List[ModelSpec] = [
    ModelSpec(
        key="vn_kids_hubert_gopt_v2",
        display_name="VN-Kids HuBERT-Base + Mini-GOPT v2 (Ours, Good-Floor + Selective INT8)",
        family="HuBERT-Base (12-layer VN-Kids Tuned + GOPT v2)",
        params_m=95.0,
        hf_repo_id="local/minio:phoneme",
        engine_type="opengop_onnx",
        precision="selective_int8",
        vocab_type="arpabet",
        license="Apache-2.0",
        notes="Ver 2 with good_phone_floor=1.75 + high_score_phone_floor=1.70 (full 0..100 phoneme scale)",
    ),
    ModelSpec(
        key="vn_kids_hubert_gopt_v1",
        display_name="VN-Kids HuBERT-Base + Mini-GOPT v1 (Ours, Selective INT8)",
        family="HuBERT-Base (12-layer VN-Kids Tuned + GOPT)",
        params_m=95.0,
        hf_repo_id="local/minio:phoneme",
        engine_type="opengop_onnx",
        precision="selective_int8",
        vocab_type="arpabet",
        license="Apache-2.0",
        notes="Fine-tuned on Educa VN-Kids v1-3000 + Speechocean762 (Stage 1 Warm-Start + Stage 2 Multi-Task Mini-GOPT)",
    ),
    ModelSpec(
        key="opengop_distilhubert_int8",
        display_name="OpenGOP DistilHuBERT (Selective INT8 + Mini-GOPT)",
        family="DistilHuBERT (2-layer SSL + GOPT)",
        params_m=23.5,
        hf_repo_id="hoangkhaiminh/opengop-distilhubert-int8",
        engine_type="opengop_onnx",
        precision="selective_int8",
        vocab_type="arpabet",
        license="Apache-2.0",
        notes="Distilled HuBERT Selective INT8 (~50.5MB) + supervised Mini-GOPT (~9.9MB)",
    ),
    ModelSpec(
        key="opengop_hubert_base_int8",
        display_name="OpenGOP HuBERT-Base (Selective INT8 + Mini-GOPT)",
        family="HuBERT-Base (12-layer SSL + GOPT)",
        params_m=94.4,
        hf_repo_id="hoangkhaiminh/opengop-hubert-base-int8",
        engine_type="opengop_onnx",
        precision="selective_int8",
        vocab_type="arpabet",
        license="Apache-2.0",
        notes="12-layer HuBERT-Base Selective INT8 (~122MB) + supervised Mini-GOPT (~9.9MB)",
    ),
    ModelSpec(
        key="hubert_base_ipa_fp32",
        display_name="HuBERT-Base English-IPA (ONNX FP32 + CTC-GOP)",
        family="HuBERT-Base (12-layer SSL, CTC-GOP)",
        params_m=94.4,
        hf_repo_id="onnx-community/hubert-base-english-ipa-ONNX",
        engine_type="hf_onnx_ctc",
        precision="fp32",
        vocab_type="ipa",
        license="MIT",
        onnx_filename="onnx/model.onnx",
        notes="FP32 reference for exact FP32 vs Selective INT8 vs Q4 comparison",
    ),
    ModelSpec(
        key="hubert_base_ipa_selective_int8",
        display_name="HuBERT-Base English-IPA (Local Selective INT8 + CTC-GOP)",
        family="HuBERT-Base (12-layer SSL, CTC-GOP)",
        params_m=94.4,
        hf_repo_id="onnx-community/hubert-base-english-ipa-ONNX",
        engine_type="onnx_selective_int8",
        precision="selective_int8",
        vocab_type="ipa",
        license="MIT",
        source_key="hubert_base_ipa_fp32",
        notes="Converted locally on CPU: FP32 -> Selective INT8 (MatMul/Gemm QUInt8, Conv1d FP32)",
    ),
    ModelSpec(
        key="hubert_base_ipa_q4",
        display_name="HuBERT-Base English-IPA (ONNX Q4 + CTC-GOP)",
        family="HuBERT-Base (12-layer SSL, CTC-GOP)",
        params_m=94.4,
        hf_repo_id="onnx-community/hubert-base-english-ipa-ONNX",
        engine_type="hf_onnx_ctc",
        precision="q4",
        vocab_type="ipa",
        license="MIT",
        onnx_filename="onnx/model_q4.onnx",
        notes="4-bit weight-quantized HuBERT-Base ONNX (~86MB)",
    ),
    ModelSpec(
        key="hubert_base_l2_arpabet_int8",
        display_name="HuBERT-Base L2-ARPAbet (Selective INT8 + CTC-GOP)",
        family="HuBERT-Base (12-layer L2-tuned, CTC-GOP)",
        params_m=94.4,
        hf_repo_id="ron-jo/hubert-base-phoneme-en-onnx",
        vocab_repo_id="Peacockery/hubert-base-phoneme-en",
        engine_type="hf_onnx_ctc",
        precision="selective_int8",
        vocab_type="arpabet",
        license="Apache-2.0",
        onnx_filename="hubert_phoneme_int8.onnx",
        notes="HuBERT-Base fine-tuned on LibriSpeech + L2 English, Selective INT8 (~116MB), pure CTC-GOP",
    ),
    ModelSpec(
        key="wav2vec2_xlsr_300m_int8",
        display_name="Wav2Vec2-XLS-R-300M TIMIT-Phoneme (ONNX INT8 + CTC-GOP)",
        family="Wav2Vec2-Large (24-layer SSL, CTC-GOP)",
        params_m=315.5,
        hf_repo_id="proclivitystudios/vitouphy-wav2vec2-xls-r-300m-timit-phoneme-ONNX",
        engine_type="hf_onnx_ctc",
        precision="int8",
        vocab_type="auto",
        license="Apache-2.0",
        onnx_filename="onnx/model_quantized.onnx",
        notes="315M Wav2Vec2-XLS-R INT8 (~303MB) CPU benchmark (Large-SSL latency trade-off)",
    ),
    ModelSpec(
        key="wavlm_large_phoneme_q4",
        display_name="WavLM-Large English-Phoneme (ONNX Q4 + CTC-GOP)",
        family="WavLM-Large (24-layer SSL, CTC-GOP)",
        params_m=315.5,
        hf_repo_id="onnx-community/wavlm-large-english-phoneme-ONNX",
        engine_type="hf_onnx_ctc",
        precision="q4",
        vocab_type="auto",
        license="MIT/Check",
        onnx_filename="onnx/model_q4.onnx",
        notes="315M WavLM-Large Q4 (~230MB) CPU benchmark (strong denoising SSL reference)",
    ),
]


def get_model_spec(key: str) -> ModelSpec:
    for spec in CANDIDATE_MODELS:
        if spec.key == key:
            return spec
    valid = ", ".join(s.key for s in CANDIDATE_MODELS)
    raise KeyError(f"Unknown model key '{key}'. Available: {valid}")
