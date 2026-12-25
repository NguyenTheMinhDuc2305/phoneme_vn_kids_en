# Benchmark A/B: Tác động của Silero VAD ONNX trên 60 câu thật học sinh Educa (CPU 4 threads)

## 1. Thống kê cắt khoảng lặng bằng Hybrid Silero VAD ONNX (`silero_vad.onnx`, 2.1 MB)

| Chế độ VAD | TB Audio gốc | TB sau VAD | Giảm độ dài | Chi phí VAD (p50) |
| :--- | :---: | :---: | :---: | :---: |
| Không VAD (`no_vad`) | 6.88s | 6.88s | 0.0% | 0.0 ms |
| Cắt đầu/cuối, pad 200ms (`vad_edges`) | 6.88s | 5.33s | -22.5% | 25.1 ms |
| Cắt đầu/cuối + nén lặng >0.8s (`vad_compact`) | 6.88s | **4.61s** | **-33.0%** | 24.1 ms |

## 2. So sánh Hiệu năng & Độ khớp điểm Educa (End-to-End = VAD + Model ONNX)

> Giá trị **in đậm** là kết quả tốt nhất của từng cột.

| Model | Chế độ VAD | E2E p50 (ms)↓ | E2E p95 (ms)↓ | RTF↓ | PCC vs Educa↑ | Spearman↑ | Low-Score AUC↑ | Avg Score |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `opengop_distilhubert_int8` | `no_vad` | 155.7 | 389.1 | 0.0279 | 0.344 | 0.413 | 0.639 | 62.4 |
| `opengop_distilhubert_int8` | `vad_edges` | 136.3 | 415.0 | 0.0265 | 0.379 | 0.435 | 0.670 | 65.1 |
| `opengop_distilhubert_int8` | `vad_compact` | **128.3** | **335.1** | **0.0235** | 0.370 | 0.427 | 0.682 | 65.6 |
| `opengop_hubert_base_int8` | `no_vad` | 291.3 | 690.7 | 0.0494 | 0.517 | 0.501 | 0.705 | 60.1 |
| `opengop_hubert_base_int8` | `vad_edges` | 219.1 | 651.7 | 0.0423 | 0.506 | 0.488 | 0.701 | 61.6 |
| `opengop_hubert_base_int8` | `vad_compact` | 196.2 | 559.5 | 0.0373 | 0.464 | 0.464 | 0.693 | 62.2 |
| `hubert_base_l2_arpabet_int8` | `no_vad` | 194.1 | 468.4 | 0.0328 | 0.611 | 0.696 | **0.782** | 80.2 |
| `hubert_base_l2_arpabet_int8` | `vad_edges` | 168.1 | 501.6 | 0.0318 | **0.620** | 0.695 | 0.774 | 80.6 |
| `hubert_base_l2_arpabet_int8` | `vad_compact` | 143.4 | 417.1 | 0.0276 | 0.618 | **0.699** | 0.779 | 80.8 |
