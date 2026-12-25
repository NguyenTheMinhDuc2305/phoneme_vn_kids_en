# Báo cáo Benchmark CPU ONNX — Ver 2 (`vn_kids_hubert_gopt_v2`) vs Ver 1 & Baselines (60 câu Educa)

- **Tập đánh giá:** `60` audio thật học sinh Việt Nam (`educa_freetrial_v2.ft_ispeak_audio`: `32` có mặt trong train + **`28` câu hoàn toàn chưa từng thấy — strictly unseen**).
- **Môi trường:** `100% CPU` (`ONNX Runtime CPUExecutionProvider`, `4 threads`).
- **Artifacts MinIO:** `s3://phoneme/phoneme-vn-kids-v1-warm/onnx_bundle/phoneme-vn-kids-hubert-gopt-v2/` (đã tải về `models/vn_kids_hubert_gopt_v2/`).

## Bảng so sánh tổng hợp *(In đậm giá trị tốt nhất từng cột)*

| Model (ONNX CPU, 4 threads) | VAD | Size (MB) | p50 (ms) | p95 (ms) | RTF | Educa PCC (60) | Educa Spearman (60) | Unseen PCC (28) | Unseen Spearman (28) | Good − Weak Gap |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VN-Kids HuBERT + Mini-GOPT v2 (Ours)** | `no_vad` | 118.2 | 280.7 | 706.3 | 0.0501 | **0.8327** | **0.8426** | **0.7588** | **0.7563** | +15.81 |
| **VN-Kids HuBERT + Mini-GOPT v2 (Ours)** | `vad_edges` | 118.2 | 192.0 | 621.8 | 0.0405 | 0.8072 | 0.8143 | 0.6774 | 0.6506 | +15.77 |
| VN-Kids HuBERT + Mini-GOPT v1 (Ours) | `no_vad` | 118.2 | 288.1 | 699.2 | 0.0486 | 0.7799 | 0.7751 | 0.6872 | 0.6376 | **+26.51** |
| VN-Kids HuBERT + Mini-GOPT v1 (Ours) | `vad_edges` | 118.2 | 199.5 | 653.6 | 0.0438 | 0.7584 | 0.7735 | 0.6044 | 0.6093 | +24.96 |
| OpenGOP HuBERT-Base (Pretrained) | `no_vad` | 125.7 | 301.8 | 748.3 | 0.0518 | 0.5167 | 0.5006 | 0.5621 | 0.4783 | +9.12 |
| OpenGOP HuBERT-Base (Pretrained) | `vad_edges` | 125.7 | 198.5 | 634.7 | 0.0419 | 0.5057 | 0.4884 | 0.5869 | 0.5108 | +10.33 |
| OpenGOP DistilHuBERT (Pretrained) | `vad_edges` | **57.5** | **133.8** | **398.1** | **0.0260** | 0.3793 | 0.4345 | 0.2449 | 0.2733 | +8.03 |
| HuBERT-Base L2-ARPAbet (CTC-GOP) | `vad_edges` | 116.3 | 143.1 | 450.8 | 0.0287 | 0.6201 | 0.6946 | 0.6878 | 0.6567 | +11.86 |

## So sánh thang điểm thô (Raw Calibration) Ver 1 vs Ver 2

| Chỉ số điểm thô (chưa qua post-process) | Ver 1 (trước `good_phone_floor`) | **Ver 2 (sau `good_phone_floor`)** |
| :--- | ---: | ---: |
| `GOOD_WORDS_PHONES` median (`p50`) | 55.1 *(bị nén trần ~67)* | **94.8** *(tự nhiên, đúng chuẩn!)* |
| `WEAK_WORDS_PHONES` median (`p50`) | 3.2 *(quá gắt)* | **67.4** *(rõ lỗi, không tàn nhẫn)* |
| `high (85–100)` `model_utt` / `mean_phone` | 84.9 / 37.9 *(lệch lớn)* | **88.5 / 84.3** *(khớp mượt câu ↔ từ ↔ âm!)* |
| `good (65–84)` `model_utt` / `mean_phone` | 63.2 / 33.9 | **68.8 / 80.0** |
| `mid (40–64)` `model_utt` / `mean_phone` | 52.3 / 27.6 | **53.8 / 77.1** |
| `low (< 40)` `model_utt` / `mean_phone` | 50.7 / 31.0 | **43.8 / 75.0** |
| Ví dụ unseen `"That's a mango"` (`educa=33`) | `That's=1.3`, `mango=23.4`, `utt=45.7` | **`That's=65.2`, `mango=91.6`, `utt=38.9`** |

## Khuyến nghị cấu hình Production cho Ver 2
- Dùng thẳng điểm thô của **Ver 2** (`--calibration raw` — không cần nâng tuyến tính mạnh như Ver 1 vì Ver 2 đã tự cân chuẩn `[0..100]`), với ngưỡng hiển thị 3 màu gợi ý: **`Xanh >= 80`**, **`Vàng 65–79`**, **`Đỏ < 65`**.
- Cả Stage 1 (`best.pt`) & Stage 2 (`best.pt`) đều đã lưu an toàn trên MinIO (`s3://phoneme/phoneme-vn-kids-v1-warm/checkpoints/`).
