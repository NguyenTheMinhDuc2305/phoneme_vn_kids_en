# `phoneme_vn_kids` — CPU-Only ONNX English Phoneme Pronunciation Assessment PoC & Benchmark

Dự án độc lập đánh giá phát âm tiếng Anh ở mức **phoneme / word / sentence** dành cho học sinh Việt Nam, chạy **100% trên CPU bằng ONNX Runtime (`CPUExecutionProvider`)**, không phụ thuộc GPU khi inference.

## Tài liệu & Báo cáo
- [docs/survey_model_and_data.md](docs/survey_model_and_data.md): Khảo sát kiến trúc model CPU, public datasets (thương mại vs. phi thương mại) và kho dữ liệu MongoDB nội bộ.
- [docs/cpu_onnx_benchmark_report.md](docs/cpu_onnx_benchmark_report.md): Bảng so sánh thực nghiệm **7 model ONNX** trên **60 câu thật học sinh Việt Nam (Educa MongoDB `ft_ispeak_audio`)** và đối chuẩn mức phoneme trên **120 câu Speechocean762**.
- [docs/vad_ab_benchmark_report.md](docs/vad_ab_benchmark_report.md): Benchmark A/B tác động của **Hybrid Silero VAD ONNX** (`silero_vad.onnx`, 2.1 MB) đối với độ trễ CPU và độ khớp điểm Educa.
- [docs/data_cleaning_and_prep_spec.md](docs/data_cleaning_and_prep_spec.md): Đặc tả 5 tầng làm sạch dữ liệu MongoDB `ft_ispeak_audio` và chiến lược trộn dữ liệu train.
- [docs/pilot_audit_report.md](docs/pilot_audit_report.md): Báo cáo Pilot Audit 160 mẫu, kiến trúc chống trùng 4 tầng và lưu trữ shard tăng dần trên Private Hugging Face.

## Cấu trúc dự án
```text
phoneme_vn_kids/
├── docs/
│   ├── survey_model_and_data.md       # Báo cáo khảo sát Model & Data
│   └── cpu_onnx_benchmark_report.md   # Báo cáo benchmark thực nghiệm CPU ONNX
├── src/phoneme_vn_kids/
│   ├── audio.py                       # Nạp audio 16kHz mono + chuẩn hóa waveform
│   ├── vad.py                         # Hybrid Silero VAD ONNX (2.1MB) + bảo vệ giọng trẻ em
│   ├── g2p.py                         # CMUdict G2P + fallback + map ARPAbet <-> IPA
│   ├── ipa_standard.py                # Chuẩn 41 ký hiệu US-IPA quốc tế (ʃ, ŋ, oʊ, ɛ, ʌ/ə, ɜːr/ər)
│   ├── data_pipeline/                 # Pipeline 5 tầng làm sạch MongoDB + chống trùng 4 tầng + Private HF shards
│   │   ├── cleaner.py                 # Decode 16kHz FLAC, audio gate, Hybrid VAD gate, Layer-4 CTC gate
│   │   ├── feedback_miner.py          # Trích xuất weak_words / good_words / IPA từ nhận xét tiếng Việt
│   │   ├── registry.py                # SQLite WAL registry (doc_id, url_hash, audio_sha256, incremental shards)
│   │   ├── mongo_builder.py           # Quét phân tầng theo cửa sổ _id 14 ngày + chạy theo wave crash-safe
│   │   └── hf_packager.py             # Đóng gói meta/audio shards tăng dần & đẩy Private HF (HF_TOKEN2)
│   ├── training/                      # Luồng training Colab T4 (HuBERT-Base + Mini-GOPT -> Selective INT8 ONNX)
│   │   ├── config.py                  # YAML + env-var config loader (MinIO, W&B, Hugging Face)
│   │   ├── checkpoint_store.py        # Lưu checkpoint định kỳ nguyên tử (MinIO S3 + fallback Google Drive)
│   │   ├── wandb_tracker.py           # W&B tracker tự động resume cùng run_id khi Colab đứt phiên
│   │   ├── data_loader.py             # Đọc shard Private HF Educa + Speechocean762 + feature pipeline chuẩn OpenGOP
│   │   ├── model.py                   # HubertCtcSuperbEncoder + MiniGoptScorer + Multi-Task & Weak-Margin Loss
│   │   ├── trainer.py                 # Stage 1 (FP16 + Grad Ckpt) & Stage 2 (Multi-Task GOPT) auto-resume
│   │   └── exporter.py                # Export Selective INT8 ONNX + verify chạy thật trên CPU ORT
│   ├── alignment.py                   # CTC Viterbi Forced Alignment + CTC-GOP (thuần NumPy)
│   ├── converter.py                   # Convert PyTorch/FP32 ONNX -> Selective INT8 ONNX trên CPU
│   ├── engines.py                     # CtcGopOnnxEngine + factory load_engine()
│   ├── opengop_engine.py              # OpenGopOnnxEngine (Selective INT8 + Mini-GOPT ONNX)
│   ├── educa_data.py                  # Rút mẫu read-only từ MongoDB Educa (ft_ispeak_audio)
│   ├── dataset.py                     # Bộ đối chuẩn phoneme Speechocean762 (CC BY 4.0)
│   ├── metrics.py                     # Phone/Word/Sentence PCC, Spearman, AUC, F1
│   └── registry.py                    # Danh mục các model ONNX ứng viên
├── configs/
│   └── train_hubert_gopt_t4.yaml      # Cấu hình training Colab T4 (HF, MinIO, W&B, periodic checkpoint)
├── notebooks/
│   └── colab_train_t4.ipynb           # Colab T4 Launcher có sẵn placeholders (HF, MinIO, W&B, GitHub/Drive)
├── scripts/
│   ├── export_models.py               # Tải song song & convert ONNX (FP32 -> Selective INT8)
│   ├── run_benchmark.py               # Benchmark đa model (1/2/4 CPU threads) -> JSON & Markdown
│   ├── benchmark_vad_ab.py            # Benchmark A/B tác động của Silero VAD ONNX trên Educa
│   ├── prepare_and_upload_data.py     # Làm sạch theo wave từ MongoDB & đẩy Private HF Dataset (HF_TOKEN2)
│   ├── train_colab.py                 # CLI training Stage 1 / Stage 2 / Export ONNX trên Colab T4
│   └── infer_cli.py                   # PoC CLI chấm phát âm 1 file audio + câu mẫu trên CPU
└── tests/                             # Unit tests (pytest)
```

## Hướng dẫn chạy nhanh (CPU-only)

### 1. Cài đặt môi trường độc lập
```bash
uv sync --project phoneme_vn_kids --python 3.12 --extra dev --link-mode=copy
```
*(Nếu muốn tự export thêm model PyTorch Hugging Face mới sang ONNX, cài thêm `--extra export`.)*

### 2. Chạy unit tests
```bash
phoneme_vn_kids/.venv/Scripts/python.exe -m pytest phoneme_vn_kids/tests -v
```

### 3. Tải / Convert các model sang ONNX (bao gồm tự lượng tử hóa Selective INT8 trên CPU)
```bash
phoneme_vn_kids/.venv/Scripts/python.exe phoneme_vn_kids/scripts/export_models.py \
  --models opengop_distilhubert_int8 opengop_hubert_base_int8 hubert_base_l2_arpabet_int8 \
           hubert_base_ipa_fp32 hubert_base_ipa_selective_int8 hubert_base_ipa_q4 wavlm_large_phoneme_q4
```

### 4. Chạy PoC chấm phát âm 1 câu trên CPU (có bật Hybrid Silero VAD)
```bash
phoneme_vn_kids/.venv/Scripts/python.exe phoneme_vn_kids/scripts/infer_cli.py \
  --model opengop_hubert_base_int8 \
  --audio phoneme_vn_kids/data/educa_vn_kids/wavs/educa_6b2904e59dac777c0f291a2c.wav \
  --text "I have a stomach ache" \
  --threads 4 --vad
```

### 5. Chạy Benchmark A/B cho Silero VAD trên 60 câu Educa
```bash
phoneme_vn_kids/.venv/Scripts/python.exe phoneme_vn_kids/scripts/benchmark_vad_ab.py \
  --educa-samples 60 --threads 4
```

### 6. Chạy lại toàn bộ Benchmark đa model trên CPU
```bash
phoneme_vn_kids/.venv/Scripts/python.exe phoneme_vn_kids/scripts/run_benchmark.py \
  --models opengop_distilhubert_int8 opengop_hubert_base_int8 hubert_base_l2_arpabet_int8 \
           hubert_base_ipa_fp32 hubert_base_ipa_selective_int8 hubert_base_ipa_q4 wavlm_large_phoneme_q4 \
  --educa-samples 60 --so762-samples 120 --eval-threads 4
```

### 7. Làm sạch dữ liệu MongoDB & Đẩy lên Private Hugging Face Dataset (`HF_TOKEN2`)
Dataset Private hiện tại: **`NgTMDuc/phoneme-vn-kids-en-clean`** (đã có tag **`v1-3000`**: `3,000` audio sạch 16kHz FLAC, `2,549` học sinh, `2.41` giờ sạch, `private=True`).

Mở rộng tăng dần sang Ver 2 (tự động đọc `registry.sqlite`, không tải trùng bài cũ và nối tiếp shard từ `000011` trở đi):
```bash
phoneme_vn_kids/.venv/Scripts/python.exe phoneme_vn_kids/scripts/prepare_and_upload_data.py \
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

### 8. Training trên Google Colab T4 & Auto-Resume (MinIO + W&B + Hugging Face)
1. Mở [notebooks/colab_train_t4.ipynb](notebooks/colab_train_t4.ipynb) trên Google Colab (chọn **Runtime → T4 GPU**).
2. Điền các **placeholders** ở **Cell 1**:
   - **Hugging Face:** `HF_TOKEN` (dùng `HF_TOKEN2`), `HF_DATASET_REPO=NgTMDuc/phoneme-vn-kids-en-clean`, `HF_DATASET_REVISION=v1-3000`.
   - **MinIO (S3):** `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_BUCKET`, `MINIO_PREFIX` *(nếu chưa mở MinIO ra Internet, hệ thống tự động fallback sang Google Drive mà vẫn giữ nguyên cơ chế `latest_<stage>.json` auto-resume)*.
   - **Weights & Biases:** `WANDB_API_KEY`, `WANDB_PROJECT`, `WANDB_RUN_NAME` *(tự động nối tiếp cùng `wandb_run_id` sau khi Colab restart)*.
3. Chạy lần lượt các cell: **Stage 1** (`HuBERT-Base` CTC+SUPERB, lưu checkpoint định kỳ mỗi `100` steps / `15` phút + cuối mỗi epoch) → **Stage 2** (`Mini-GOPT` Multi-Task + Weak-Feedback Margin Loss) → **Export Selective INT8 ONNX** (`~120 MB` encoder + `~1.2 MB` scorer) tương thích thẳng `OpenGopOnnxEngine` trên CPU.
