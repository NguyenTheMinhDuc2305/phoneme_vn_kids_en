# `phoneme_vn_kids` — CPU-Only ONNX English Phoneme Pronunciation Assessment

A standalone English pronunciation assessment system at the **phoneme, word, and sentence** levels tailored for Vietnamese children. Inference runs **100% on CPU via ONNX Runtime (`CPUExecutionProvider`)** with zero GPU requirement, using **41 strict International US-IPA symbols** (`ʃ, ŋ, oʊ, ɛ, ʌ/ə, ɜːr/ər`), a **Kids-Safe Hybrid Silero VAD ONNX** front-end, and a two-stage **`HuBERT-Base + Mini-GOPT`** training & Selective INT8 ONNX export pipeline for Google Colab T4.

## Documentation & Reports
- [docs/survey_model_and_data.md](docs/survey_model_and_data.md): Survey of CPU-friendly phoneme scoring architectures, public datasets (commercial vs. non-commercial), and internal MongoDB data sources.
- [docs/cpu_onnx_benchmark_report.md](docs/cpu_onnx_benchmark_report.md): Empirical CPU ONNX benchmark across **7 models** on **60 real Vietnamese kids' utterances (Educa MongoDB `ft_ispeak_audio`)** and **120 Speechocean762 test utterances**.
- [docs/vad_ab_benchmark_report.md](docs/vad_ab_benchmark_report.md): A/B benchmark evaluating the impact of **Hybrid Silero VAD ONNX** (`silero_vad.onnx`, 2.1 MB) on CPU latency and Educa score correlation.
- [docs/data_cleaning_and_prep_spec.md](docs/data_cleaning_and_prep_spec.md): 5-layer MongoDB `ft_ispeak_audio` data cleaning specification and multi-source training data mixing strategy.
- [docs/pilot_audit_report.md](docs/pilot_audit_report.md): 160-utterance pilot audit report, 4-layer deduplication architecture, and incremental shard storage on Private Hugging Face.

## Project Structure
```text
phoneme_vn_kids/
├── Dockerfile                         # CPU-only production container image (Python 3.12 + ffmpeg + FastAPI)
├── configs/
│   └── train_hubert_gopt_t4.yaml      # Colab T4 training config (HF, MinIO, W&B, periodic checkpoints)
├── docs/
│   ├── survey_model_and_data.md       # Model & dataset survey
│   ├── cpu_onnx_benchmark_report.md   # Multi-model CPU ONNX benchmark report
│   ├── vad_ab_benchmark_report.md     # Hybrid Silero VAD A/B benchmark report
│   ├── data_cleaning_and_prep_spec.md # 5-layer cleaning & data preparation spec
│   └── pilot_audit_report.md          # Pilot cleaning audit & deduplication report
├── notebooks/
│   └── colab_train_t4.ipynb           # Colab T4 launcher with placeholders (HF, MinIO, W&B)
├── scripts/
│   ├── export_models.py               # Parallel download & CPU ONNX conversion (FP32 -> Selective INT8)
│   ├── run_benchmark.py               # Multi-model CPU benchmark (1/2/4 threads) -> JSON & Markdown
│   ├── benchmark_vad_ab.py            # A/B benchmark for Hybrid Silero VAD ONNX on Educa clips
│   ├── prepare_and_upload_data.py     # Crash-safe wave cleaner from MongoDB -> Private HF paired shards
│   ├── train_colab.py                 # CLI training runner (Stage 1 / Stage 2 / Selective INT8 ONNX export)
│   ├── run_api.py                     # CPU-only FastAPI server launcher (`POST /check`, `GET /health`)
│   └── infer_cli.py                   # CPU-only CLI pronunciation scorer for a single audio file + prompt
├── src/phoneme_vn_kids/
│   ├── audio.py                       # 16kHz mono audio loading, polyphase resampling, normalization
│   ├── vad.py                         # Kids-Safe Hybrid Silero VAD ONNX (2.1 MB) + energy rescue
│   ├── g2p.py                         # CMUdict G2P + OOV fallback + ARPAbet <-> IPA mapping
│   ├── ipa_standard.py                # Strict 41-symbol International US-IPA inventory
│   ├── postprocess.py                 # Monotonic calibration, 3-level colors, star ratings, US-IPA-41 JSON
│   ├── api.py                         # CPU-only FastAPI service (`POST /check`, `GET /health`, `GET /docs`)
│   ├── alignment.py                   # Pure-NumPy CTC Viterbi forced alignment + CTC-GOP
│   ├── converter.py                   # CPU ONNX exporter & Selective INT8 quantizer (MatMul/Gemm QUInt8)
│   ├── engines.py                     # CtcGopOnnxEngine + load_engine() factory
│   ├── opengop_engine.py              # OpenGopOnnxEngine (Selective INT8 encoder + Mini-GOPT ONNX)
│   ├── educa_data.py                  # Read-only MongoDB Educa (`ft_ispeak_audio`) benchmark loader
│   ├── dataset.py                     # Speechocean762 (CC-BY-4.0) phoneme benchmark loader
│   ├── metrics.py                     # Phone/Word/Sentence PCC, Spearman, ROC-AUC, F1
│   ├── registry.py                    # Candidate ONNX model registry
│   ├── data_pipeline/                 # 5-layer cleaning + 4-layer dedup + incremental Private HF uploader
│   │   ├── cleaner.py                 # 16kHz FLAC decode, technical audio gate, VAD gate, CTC health gate
│   │   ├── feedback_miner.py          # Mines weak/good words & IPA hints from Vietnamese teacher feedback
│   │   ├── registry.py                # Thread-safe SQLite WAL registry (doc_id, url_hash, audio_sha256, shards)
│   │   ├── mongo_builder.py           # 14-day _id-windowed stratified sampler & wave processor
│   │   └── hf_packager.py             # Incremental paired shard packager & strictly-private HF uploader
│   └── training/                      # Colab T4 two-stage training & Selective INT8 ONNX export
│       ├── config.py                  # YAML + `${ENV_VAR:-default}` config loader with secret redaction
│       ├── checkpoint_store.py        # Atomic periodic checkpoint manager (MinIO S3 + Drive/local fallback)
│       ├── wandb_tracker.py           # W&B tracker with automatic run_id resume across Colab restarts
│       ├── data_loader.py             # Private HF Educa shards + Speechocean762 + OpenGOP feature extractor
│       ├── model.py                   # HubertCtcSuperbEncoder + MiniGoptScorer + Multi-Task & Weak-Margin loss
│       ├── trainer.py                 # Stage 1 (FP16 + Grad Ckpt) & Stage 2 (Multi-Task GOPT) auto-resume
│       └── exporter.py                # Selective INT8 ONNX export + CPU ORT smoke verification
└── tests/                             # Unit tests (pytest)
```

## Quick Start (CPU-Only Inference & Benchmarks)

### 1. Create the standalone environment
```bash
uv sync --python 3.12 --extra dev --link-mode=copy
```
*(Install `--extra export` as well if exporting PyTorch Hugging Face checkpoints to ONNX locally.)*

### 2. Run unit tests
```bash
.venv/Scripts/python.exe -m pytest tests -v
```

### 3. Download / convert candidate ONNX models (including local Selective INT8 quantization)
```bash
.venv/Scripts/python.exe scripts/export_models.py \
  --models opengop_distilhubert_int8 opengop_hubert_base_int8 hubert_base_l2_arpabet_int8 \
           hubert_base_ipa_fp32 hubert_base_ipa_selective_int8 hubert_base_ipa_q4 wavlm_large_phoneme_q4
```

### 4. Score a single utterance on CPU (with Kids-Safe Hybrid Silero VAD)
```bash
.venv/Scripts/python.exe scripts/infer_cli.py \
  --model opengop_hubert_base_int8 \
  --audio data/educa_vn_kids/wavs/sample.wav \
  --text "I have a stomach ache" \
  --threads 4 --vad
```

### 5. Run the Hybrid Silero VAD A/B benchmark
```bash
.venv/Scripts/python.exe scripts/benchmark_vad_ab.py --educa-samples 60 --threads 4
```

### 6. Run the full multi-model CPU benchmark
```bash
.venv/Scripts/python.exe scripts/run_benchmark.py \
  --models opengop_distilhubert_int8 opengop_hubert_base_int8 hubert_base_l2_arpabet_int8 \
           hubert_base_ipa_fp32 hubert_base_ipa_selective_int8 hubert_base_ipa_q4 wavlm_large_phoneme_q4 \
  --educa-samples 60 --so762-samples 120 --eval-threads 4
```

## Data Cleaning & Incremental Private Hugging Face Upload

The cleaning pipeline enforces **4-layer deduplication** (`doc_id` PK including rejected/failed docs, `url_hash`, decoded 16kHz PCM `audio_sha256`, and deterministic speaker-disjoint `90/5/5` split) and appends paired shards (`{split}/meta.<XXXXXX>.jsonl.gz` + `{split}/audio.<XXXXXX>.tar`) to a strictly private Hugging Face Dataset repository (`private=True`).

- **Current Private Dataset Release (`v1-3000`):** `3,000` clean 16kHz FLAC utterances (`2.41 hours`, `2,549` anonymized speakers, `55` prompts, balanced across 4 score buckets).

Scale incrementally to a new batch (automatically resumes via `registry.sqlite`, skips all previously seen documents, and continues shard numbering without overwriting prior shards):
```bash
.venv/Scripts/python.exe scripts/prepare_and_upload_data.py \
  --batch-id v2_5000 \
  --target-clean-clips 2000 \
  --wave-docs 450 \
  --max-per-prompt 250 \
  --max-per-speaker 6 \
  --download-workers 8 \
  --success-only \
  --hf-repo phoneme-vn-kids-en-clean \
  --hf-token-env HF_TOKEN2 \
  --hf-tag v2-5000 \
  --push-to-hf
```

## Training on Google Colab T4 GPU & Auto-Resume

1. Open [notebooks/colab_train_t4.ipynb](notebooks/colab_train_t4.ipynb) in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Fill in the placeholders in **Cell 1** (never commit real secrets to Git):
   - **Hugging Face:** `HF_TOKEN` (token with read access to your private dataset), `HF_DATASET_REPO`, `HF_DATASET_REVISION` (`v1-3000`).
   - **MinIO (S3-compatible):** `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_BUCKET` (`phoneme`), `MINIO_PREFIX` *(stores periodic checkpoints, atomic `latest_<stage>.json` pointers, and the final ONNX bundle)*.
   - **Weights & Biases:** `WANDB_API_KEY`, `WANDB_PROJECT`, `WANDB_RUN_NAME` *(automatically resumes the same `wandb_run_id` after Colab disconnects)*.
3. Run the cells sequentially:
   - **Stage 1 (`HuBERT-Base` CTC + SUPERB):** FP16 AMP + gradient checkpointing on mixed Speechocean762 + Educa VN-Kids audio, saving periodic checkpoints every `100` steps / `15` minutes / epoch end.
   - **Stage 2 (`Mini-GOPT` Multi-Task Scorer):** Trained jointly on Speechocean762 gold phoneme/utterance labels + Educa utterance Huber loss + pairwise weak-vs-good margin loss mined from teacher feedback.
   - **Export Selective INT8 ONNX:** Produces `encoder_ctc_superb_int8.onnx` (~120 MB) + `mini_gopt_scorer.onnx` (~1.2 MB) + `model_config.json`, verifies CPU ONNX Runtime execution, and uploads the bundle to **MinIO** (`onnx_bundle/<experiment_name>/`) so you can pull it directly to your local CPU machine for inference.

## CPU-Only FastAPI Service & Cloudflare Tunnel

Start the local CPU server (`vn_kids_hubert_gopt_v2` + Hybrid Silero VAD, `~192 ms` p50 on 4 CPU threads):
```bash
.venv/Scripts/python.exe scripts/run_api.py --host 0.0.0.0 --port 8000 --model vn_kids_hubert_gopt_v2 --threads 4
```

Expose as a public HTTPS endpoint via Cloudflare Quick Tunnel:
```bash
tools/cloudflared.exe tunnel --url http://127.0.0.1:8000
```

Send a pronunciation assessment request (`multipart/form-data`, matching `ispeak.edupia.vn/check`):
```bash
curl --location "https://<your-cloudflare-url>/check" \
  --form 'file=@"path/to/student_audio.mp3"' \
  --form 'transcript="I have a stomach ache"'
```
