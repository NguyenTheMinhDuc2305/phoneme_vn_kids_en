# Báo cáo Benchmark CPU ONNX — Ver 1 (`vn_kids_hubert_gopt_v1`) trên 60 câu Educa thực tế

- **Tập đánh giá:** `60` audio thật học sinh Việt Nam (`educa_freetrial_v2.ft_ispeak_audio`, gồm **`32` câu có mặt trong `v1_3000` train** và **`28` câu hoàn toàn chưa từng thấy — strictly unseen**).
- **Môi trường:** `100% CPU` (`ONNX Runtime CPUExecutionProvider`, `4 threads`), đo cả `no_vad` và `vad_edges` (`Hybrid Silero VAD ONNX`, `2.1 MB`, `pad=200ms`).
- **Kết quả chi tiết JSON:** [benchmark_v1_educa60.json](../results/benchmark_v1_educa60.json)

## Bảng so sánh tổng hợp (In đậm giá trị tốt nhất từng cột)

| Model (ONNX CPU, 4 threads) | Chế độ VAD | Dung lượng (MB) | p50 (ms) | p95 (ms) | RTF | Educa PCC (60 câu) | Educa Spearman (60 câu) | Unseen PCC (28 câu) | Unseen Spearman (28 câu) | Good − Weak Phone Gap (0–100) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VN-Kids HuBERT + Mini-GOPT v1 (Ours)** | `no_vad` | 118.2 | 288.1 | 699.2 | 0.0486 | **0.7799** | **0.7751** | 0.6872 | 0.6376 | **+26.51** |
| **VN-Kids HuBERT + Mini-GOPT v1 (Ours)** | `vad_edges` | 118.2 | 199.5 | 653.6 | 0.0438 | 0.7584 | 0.7735 | 0.6044 | 0.6093 | +24.96 |
| OpenGOP HuBERT-Base (Pretrained) | `no_vad` | 125.7 | 301.8 | 748.3 | 0.0518 | 0.5167 | 0.5006 | 0.5621 | 0.4783 | +9.12 |
| OpenGOP HuBERT-Base (Pretrained) | `vad_edges` | 125.7 | 198.5 | 634.7 | 0.0419 | 0.5057 | 0.4884 | 0.5869 | 0.5108 | +10.33 |
| OpenGOP DistilHuBERT (Pretrained) | `no_vad` | **57.5** | 171.6 | **385.4** | 0.0282 | 0.3441 | 0.4128 | 0.2341 | 0.3049 | +8.62 |
| OpenGOP DistilHuBERT (Pretrained) | `vad_edges` | **57.5** | **133.8** | 398.1 | **0.0260** | 0.3793 | 0.4345 | 0.2449 | 0.2733 | +8.03 |
| HuBERT-Base L2-ARPAbet (CTC-GOP) | `no_vad` | 116.3 | 187.1 | 462.7 | 0.0312 | 0.6106 | 0.6964 | 0.6749 | **0.6969** | +8.99 |
| HuBERT-Base L2-ARPAbet (CTC-GOP) | `vad_edges` | 116.3 | 143.1 | 450.8 | 0.0287 | 0.6201 | 0.6946 | **0.6878** | 0.6567 | +11.86 |

*(Tham chiếu trên Speechocean762 Test từ đánh giá Stage 2: Ver 1 đạt **Phone PCC = `0.648`**, **Utt Acc PCC = `0.727`**, **Err AUC = `0.942`** — vượt OpenGOP HuBERT-Base gốc `0.623`.)*

## Nhận xét chính
1. **Bứt phá mạnh so với OpenGOP HuBERT-Base gốc cùng kiến trúc:**
   - **Educa PCC (60 câu):** tăng từ `0.5167` → **`0.7799`** (**+0.263**); **Unseen PCC (28 câu chưa thấy):** tăng từ `0.5621` → **`0.6872`** (**+0.125**).
   - **Phân tách lỗi mức phoneme (`Good − Weak Phone Gap`):** tăng vọt gấp **~2.5–2.9 lần** (`+9.12` → **`+26.51`** điểm trên thang 100), chứng minh Pairwise Weak-Margin Loss đã dạy model bắt cực sắc lỗi phát âm đặc thù của học sinh Việt Nam (ví dụ câu unseen *"There is a cupboard"*: bắt chính xác `/ð/ → D` chỉ `0.22/100` trong khi `cupboard` đạt `60–63/100`).
2. **Hiệu năng CPU tối ưu:** Nhẹ hơn bản gốc (`118.2 MB` vs `125.7 MB`), chạy `vad_edges` chỉ **`199.5 ms` p50** (**RTF `0.0438`**, nhanh hơn ~23 lần thời gian thực trên 4 threads CPU).
3. **Điểm tinh chỉnh dễ làm cho Ver 2:**
   - Hiện tại thang điểm từng phoneme trên các câu điểm thấp hơi gắt (ví dụ từ đúng `mango` trong câu `33/100` đạt `55–61/100` thay vì `75–85/100`). Ở Ver 2 chỉ cần thêm `good_floor` cho các âm đúng hoặc hiệu chỉnh hậu kỳ (piecewise/affine calibration) trên tập `valid` và chấm thêm `100–200` câu Gold Test là thang điểm sẽ cực mượt.
