# Báo cáo Benchmark Thực nghiệm CPU (ONNX) — Dữ liệu Học sinh Educa & Chuẩn Phoneme

## 1. Cấu hình thực nghiệm

- **Phần cứng CPU:** `Intel64 Family 6 Model 191 Stepping 2, GenuineIntel` (10 physical cores / 16 logical threads, RAM 31.8 GB)
- **Runtime:** `onnxruntime` `1.32.0` (`CPUExecutionProvider` — **100% CPU, không dùng GPU**)
- **Tập chính — Dữ liệu thật học sinh Việt Nam (Educa `educa_freetrial_v2.ft_ispeak_audio`):** **60 câu** (`status=SUCCESS`, `guardrail=valid`, phân tầng điểm thấp/TB/cao, tổng **412.7s**, TB **6.88s/câu**, **817 phonemes**)
- **Tập đối chuẩn mức Phoneme (có nhãn 5 chuyên gia 0–2) — `Speechocean762` test:** **120 câu** (60 trẻ em + 60 người lớn, **2114 phonemes**) — bổ sung để đo **Phone PCC** vì MongoDB Educa chưa lưu nhãn điểm từng phoneme.

## 2. Bảng so sánh trên dữ liệu thật học sinh Việt Nam (Educa — 4 CPU threads)

| Model (ONNX CPU)                                         |   Size (MB) | p50 (ms)↓   |   p95 (ms)↓ |   RTF↓ |   RAM Δ (MB) | PCC vs Educa↑   |   Spearman↑ |   Low-Score AUC↑ |   Avg Score | Flag Err %   |
|----------------------------------------------------------|-------------|-------------|-------------|--------|--------------|-----------------|-------------|------------------|-------------|--------------|
| OpenGOP DistilHuBERT (Selective INT8 + Mini-GOPT)        |        57.5 | **157.5**   |       367.1 | 0.0274 |          517 | **0.344**       |       0.413 |            0.639 |        62.4 | 52.8%        |
| OpenGOP HuBERT-Base (Selective INT8 + Mini-GOPT)         |       125.7 | **255.6**   |       630.4 | 0.0457 |          580 | **0.517**       |       0.501 |            0.705 |        60.1 | 43.8%        |
| HuBERT-Base L2-ARPAbet (Selective INT8 + CTC-GOP)        |       116.3 | **174.0**   |       426.8 | 0.0305 |          570 | **0.611**       |       0.696 |            0.782 |        80.2 | 38.6%        |
| HuBERT-Base English-IPA (ONNX FP32 + CTC-GOP)            |       360.3 | **302.9**   |       749.8 | 0.0535 |          810 | **0.414**       |       0.426 |            0.728 |        67.6 | 55.9%        |
| HuBERT-Base English-IPA (Local Selective INT8 + CTC-GOP) |       116.3 | **223.3**   |       557.5 | 0.0396 |          554 | **0.441**       |       0.482 |            0.735 |        67.3 | 55.7%        |
| HuBERT-Base English-IPA (ONNX Q4 + CTC-GOP)              |        85.6 | **269.2**   |       650.7 | 0.0468 |          530 | **0.417**       |       0.462 |            0.744 |        67.6 | 58.3%        |
| WavLM-Large English-Phoneme (ONNX Q4 + CTC-GOP)          |       230   | **837.6**   |      1958.2 | 0.1406 |          682 | **0.565**       |       0.575 |            0.739 |        66.9 | 50.7%        |

## 3. Độ chính xác mức Phoneme (Speechocean762 — nhãn 5 chuyên gia 0–2)

> Mốc đồng thuận con người (Human Inter-Annotator): Phone PCC ≈ `0.555`, Word PCC ≈ `0.618`, Sentence PCC ≈ `0.675`.

| Model (ONNX CPU)                                         |   Size (MB) | Phone PCC↑   | Kids Phone PCC↑   |   Word PCC↑ |   Sent PCC↑ |   Err AUC↑ |   Err F1↑ |
|----------------------------------------------------------|-------------|--------------|-------------------|-------------|-------------|------------|-----------|
| OpenGOP DistilHuBERT (Selective INT8 + Mini-GOPT)        |        57.5 | **0.590**    | **0.625**         |       0.538 |       0.636 |      0.918 |     0.513 |
| OpenGOP HuBERT-Base (Selective INT8 + Mini-GOPT)         |       125.7 | **0.623**    | **0.731**         |       0.525 |       0.709 |      0.944 |     0.516 |
| HuBERT-Base L2-ARPAbet (Selective INT8 + CTC-GOP)        |       116.3 | **0.475**    | **0.540**         |       0.452 |       0.58  |      0.841 |     0.376 |
| HuBERT-Base English-IPA (ONNX FP32 + CTC-GOP)            |       360.3 | **0.200**    | **0.210**         |       0.175 |       0.363 |      0.719 |     0.14  |
| HuBERT-Base English-IPA (Local Selective INT8 + CTC-GOP) |       116.3 | **0.209**    | **0.228**         |       0.186 |       0.373 |      0.739 |     0.142 |
| HuBERT-Base English-IPA (ONNX Q4 + CTC-GOP)              |        85.6 | **0.197**    | **0.211**         |       0.171 |       0.368 |      0.715 |     0.141 |
| WavLM-Large English-Phoneme (ONNX Q4 + CTC-GOP)          |       230   | **0.248**    | **0.302**         |       0.219 |       0.485 |      0.78  |     0.174 |

## 4. Khả năng mở rộng theo số luồng CPU trên audio Educa (1 / 2 / 4 threads)

| Model Key                      |   1T p50 (ms) |   1T RTF |   2T p50 (ms) |   2T RTF |   4T p50 (ms) |   4T RTF | Encoder p50 (4T)   | Align+Score p50 (4T)   |
|--------------------------------|---------------|----------|---------------|----------|---------------|----------|--------------------|------------------------|
| opengop_distilhubert_int8      |         322   |   0.0746 |         176.8 |   0.0422 |         107.3 |   0.0271 | 132.6 ms           | 24.6 ms                |
| opengop_hubert_base_int8       |         563.1 |   0.1329 |         305.8 |   0.0798 |         207   |   0.0467 | 229.5 ms           | 25.7 ms                |
| hubert_base_l2_arpabet_int8    |         376.8 |   0.0941 |         214.9 |   0.0511 |         127.1 |   0.0301 | 168.3 ms           | 4.9 ms                 |
| hubert_base_ipa_fp32           |         621.2 |   0.1492 |         314.4 |   0.0747 |         223.3 |   0.0529 | 298.1 ms           | 5.5 ms                 |
| hubert_base_ipa_selective_int8 |         533.8 |   0.1274 |         288   |   0.0658 |         173.1 |   0.039  | 218.7 ms           | 4.9 ms                 |
| hubert_base_ipa_q4             |         654.2 |   0.151  |         403.7 |   0.0897 |         199.1 |   0.0461 | 264.0 ms           | 5.3 ms                 |
| wavlm_large_phoneme_q4         |        1591.9 |   0.3803 |         867.2 |   0.2035 |         573   |   0.1426 | 831.3 ms           | 6.2 ms                 |

## 5. Kiểm chứng Parity giữa FP32 ONNX và Selective INT8 / Q4 ONNX (trên audio thật Educa)

- **HuBERT-Base IPA (ONNX FP32 vs Local Selective INT8):** Pearson correlation điểm phoneme = **`0.96692`**
- **HuBERT-Base IPA (ONNX FP32 vs ONNX Q4):** Pearson correlation điểm phoneme = **`0.84635`**
- **OpenGOP (DistilHuBERT INT8 vs HuBERT-Base INT8):** Pearson correlation điểm phoneme = **`0.64955`**

## 6. So sánh định tính chi tiết lỗi Phoneme trên các câu thật của học sinh Educa

### Mẫu 1 (`6b292836ef5ac469c3f035f8`) — Câu mẫu: `"What can you see"`
- **Điểm Educa gốc:** `8.0/100`
- **Feedback Educa gốc:** *Cô nghe thấy con phát âm từ see rất hay và rõ ràng, tuy nhiên con cần chú ý không đọc lẫn lộn từ what sang and để câu hỏi được chính xác.*

| Model                          |   Score (/100) | Latency   | Phoneme yếu / phát hiện lỗi (Target:Score→Heard)                                                         |
|--------------------------------|----------------|-----------|----------------------------------------------------------------------------------------------------------|
| opengop_distilhubert_int8      |           65.5 | 215 ms    | W(/w/:53→<del>), AH1(/ʌ/:82→<del>), T(/t/:96→<del>), K(/k/:62→<del>), AE1(/æ/:78→<del>), N(/n/:95→<del>) |
| opengop_hubert_base_int8       |           28.8 | 326 ms    | W(/w/:46→<del>), AH1(/ʌ/:3→<del>), T(/t/:31→<del>), K(/k/:35→<del>), AE1(/æ/:60→AA), Y(/j/:55→<del>)     |
| hubert_base_l2_arpabet_int8    |           59.2 | 221 ms    | W(/w/:24→IH), K(/k/:67→HH), AE1(/æ/:77→IH), Y(/j/:17→L), UW1(/u/:24→EH), S(/s/:49→T)                     |
| hubert_base_ipa_fp32           |           64   | 384 ms    | T(/t/:75→v), K(/k/:82→ɡ), AE1(/æ/:76→ɛ), Y(/j/:12→n), UW1(/u/:10→aj), S(/s/:51→t)                        |
| hubert_base_ipa_selective_int8 |           61.3 | 296 ms    | T(/t/:36→i), K(/k/:82→ɡ), Y(/j/:14→n), UW1(/u/:6→aj), S(/s/:48→t), IY1(/i/:54→n)                         |
| hubert_base_ipa_q4             |           59.9 | 329 ms    | T(/t/:83→d), K(/k/:65→d), AE1(/æ/:57→ɛ), Y(/j/:20→aj), UW1(/u/:16→æ), S(/s/:47→d)                        |
| wavlm_large_phoneme_q4         |           51.1 | 1106 ms   | W(/w/:15→æ), AH1(/ʌ/:9→ɪ), T(/t/:74→t), AE1(/æ/:77→ɪ), N(/n/:39→ɹ̩), Y(/j/:0→ɹ̩)                         |

### Mẫu 2 (`6b2a6ba5ef5ac469c3f17256`) — Câu mẫu: `"I clean the floor"`
- **Điểm Educa gốc:** `25.0/100`
- **Feedback Educa gốc:** *Cụm "I clean" con đọc rất rõ và tự tin, tuy nhiên con cần chú ý âm cuối từ "floor" để không bị nhầm sang từ "flower" hay "frog" nhé.*

| Model                          |   Score (/100) | Latency   | Phoneme yếu / phát hiện lỗi (Target:Score→Heard)                                                          |
|--------------------------------|----------------|-----------|-----------------------------------------------------------------------------------------------------------|
| opengop_distilhubert_int8      |           77   | 103 ms    | L(/l/:83→<del>), IY1(/i/:67→<del>), DH(/ð/:96→<del>), L(/l/:72→<del>)                                     |
| opengop_hubert_base_int8       |           65.2 | 164 ms    | L(/l/:67→<del>), IY1(/i/:35→<del>), N(/n/:96→<del>), DH(/ð/:92→<del>), AH0(/ʌ/:46→<del>), F(/f/:63→<del>) |
| hubert_base_l2_arpabet_int8    |           77.8 | 96 ms     | L(/l/:42→N), DH(/ð/:65→JH), L(/l/:64→AO), R(/ɹ/:0→L)                                                      |
| hubert_base_ipa_fp32           |           78.5 | 210 ms    | N(/n/:72→j), DH(/ð/:14→j), F(/f/:0→ʌ)                                                                     |
| hubert_base_ipa_selective_int8 |           78.1 | 131 ms    | N(/n/:67→j), DH(/ð/:10→j), F(/f/:0→ʌ)                                                                     |
| hubert_base_ipa_q4             |           86.1 | 162 ms    | N(/n/:86→l), DH(/ð/:52→j), L(/l/:35→ɔ)                                                                    |
| wavlm_large_phoneme_q4         |           68.1 | 526 ms    | L(/l/:24→h), IY1(/i/:26→ɪ), DH(/ð/:13→aw), L(/l/:0→f)                                                     |

### Mẫu 3 (`6b2a6e56ef5ac469c3f17e87`) — Câu mẫu: `"I will wear new clothes"`
- **Điểm Educa gốc:** `30.0/100`
- **Feedback Educa gốc:** *Con có âm cuối ở từ clothes rất tốt, tuy nhiên con cần phát âm từ wear rõ hơn để không nghe gần giống với từ were trong câu này.*

| Model                          |   Score (/100) | Latency   | Phoneme yếu / phát hiện lỗi (Target:Score→Heard)                                                            |
|--------------------------------|----------------|-----------|-------------------------------------------------------------------------------------------------------------|
| opengop_distilhubert_int8      |           61.4 | 84 ms     | IH1(/ɪ/:72→<del>), L(/l/:89→<del>), EH1(/ɛ/:94→<del>), R(/ɹ/:72→<del>), UW1(/u/:61→<del>), L(/l/:79→<del>)  |
| opengop_hubert_base_int8       |           55.9 | 140 ms    | IH1(/ɪ/:29→<del>), L(/l/:63→<del>), EH1(/ɛ/:57→<del>), R(/ɹ/:58→<del>), L(/l/:74→<del>), OW1(/oʊ/:68→<del>) |
| hubert_base_l2_arpabet_int8    |           71.5 | 85 ms     | IH1(/ɪ/:48→AH), L(/l/:67→AH), EH1(/ɛ/:78→AH), R(/ɹ/:32→AH), L(/l/:43→R), OW1(/oʊ/:73→AH)                    |
| hubert_base_ipa_fp32           |           55   | 148 ms    | W(/w/:61→ow), IH1(/ɪ/:10→ow), R(/ɹ/:63→t), UW1(/u/:37→i), L(/l/:0→ɹ), OW1(/oʊ/:0→ɹ)                         |
| hubert_base_ipa_selective_int8 |           57.3 | 115 ms    | W(/w/:73→ow), IH1(/ɪ/:19→ow), R(/ɹ/:59→ɛ), UW1(/u/:46→i), L(/l/:1→ɹ), OW1(/oʊ/:0→ɹ)                         |
| hubert_base_ipa_q4             |           58.9 | 133 ms    | IH1(/ɪ/:24→ow), R(/ɹ/:50→ɛ), UW1(/u/:63→i), L(/l/:0→ɹ), OW1(/oʊ/:0→ɹ), DH(/ð/:0→ʌ)                          |
| wavlm_large_phoneme_q4         |           55.4 | 454 ms    | IH1(/ɪ/:0→w), L(/l/:3→w), W(/w/:82→w), EH1(/ɛ/:27→ɔ), UW1(/u/:0→i), L(/l/:7→ɹ̩)                             |

### Mẫu 4 (`6b27a2c1ef5ac469c3eec74d`) — Câu mẫu: `"That's a mango"`
- **Điểm Educa gốc:** `33.0/100`
- **Feedback Educa gốc:** *Con phát âm từ mango rất rõ ràng và dễ nghe, lần sau con nhớ đọc chính xác từ That's thay vì đọc thành âm d của tiếng Việt nhé.*

| Model                          |   Score (/100) | Latency   | Phoneme yếu / phát hiện lỗi (Target:Score→Heard)                                                          |
|--------------------------------|----------------|-----------|-----------------------------------------------------------------------------------------------------------|
| opengop_distilhubert_int8      |           49.1 | 220 ms    | DH(/ð/:60→<del>), T(/t/:38→<del>), S(/s/:22→<del>), M(/m/:90→<del>), NG(/ŋ/:78→<del>), OW0(/oʊ/:64→<del>) |
| opengop_hubert_base_int8       |           59.8 | 387 ms    | S(/s/:46→<del>), M(/m/:91→<del>)                                                                          |
| hubert_base_l2_arpabet_int8    |           88   | 258 ms    | AH0(/ʌ/:75→L), AE1(/æ/:60→IH), NG(/ŋ/:76→N)                                                               |
| hubert_base_ipa_fp32           |           71.4 | 463 ms    | DH(/ð/:75→w), AE1(/æ/:60→ɹ̩), T(/t/:74→ɹ̩), S(/s/:71→i), M(/m/:65→ɹ), AE1(/æ/:60→i)                       |
| hubert_base_ipa_selective_int8 |           69.8 | 315 ms    | DH(/ð/:72→w), AE1(/æ/:56→ɹ̩), T(/t/:70→ɹ̩), S(/s/:69→ɹ̩), M(/m/:61→ɹ), AE1(/æ/:59→i)                      |
| hubert_base_ipa_q4             |           68.2 | 421 ms    | DH(/ð/:75→aj), AE1(/æ/:55→aj), T(/t/:76→i), S(/s/:63→i), M(/m/:51→ɹ), AE1(/æ/:52→i)                       |
| wavlm_large_phoneme_q4         |           66.2 | 1214 ms   | DH(/ð/:79→m), AE1(/æ/:44→ɛ), T(/t/:77→ow), S(/s/:59→æ), AH0(/ʌ/:17→ɹ̩), AE1(/æ/:83→ɛ)                     |

### Mẫu 5 (`6b2a5b94ef5ac469c3f1303f`) — Câu mẫu: `"It was rainy"`
- **Điểm Educa gốc:** `33.0/100`
- **Feedback Educa gốc:** *Con thể hiện nhịp điệu câu rất tốt và rõ ràng, tuy nhiên âm /z/ ở từ was nghe hơi lẫn sang âm /r/ nên con cần đọc dứt khoát hơn.*

| Model                          |   Score (/100) | Latency   | Phoneme yếu / phát hiện lỗi (Target:Score→Heard)                        |
|--------------------------------|----------------|-----------|-------------------------------------------------------------------------|
| opengop_distilhubert_int8      |           87.1 | 61 ms     | T(/t/:96→<del>), AA1(/ɑ/:97→<del>), Z(/z/:83→<del>)                     |
| opengop_hubert_base_int8       |           69.1 | 79 ms     | T(/t/:64→<del>), AA1(/ɑ/:69→<del>), Z(/z/:34→<del>), EY1(/eɪ/:56→<del>) |
| hubert_base_l2_arpabet_int8    |           80.7 | 50 ms     | T(/t/:82→S), AA1(/ɑ/:64→ER), Z(/z/:30→R), EY1(/eɪ/:59→IH)               |
| hubert_base_ipa_fp32           |           58.7 | 91 ms     | AA1(/ɑ/:0→ɹ̩), Z(/z/:0→ɹ̩), R(/ɹ/:25→ɪ), EY1(/eɪ/:6→ɪ)                  |
| hubert_base_ipa_selective_int8 |           60.4 | 72 ms     | AA1(/ɑ/:0→ɹ̩), Z(/z/:0→ɹ̩), R(/ɹ/:32→ɪ), EY1(/eɪ/:15→ɪ)                 |
| hubert_base_ipa_q4             |           61.6 | 82 ms     | AA1(/ɑ/:7→ɹ̩), Z(/z/:9→æ), R(/ɹ/:33→æ), EY1(/eɪ/:7→æ)                   |
| wavlm_large_phoneme_q4         |           70.2 | 270 ms    | IH1(/ɪ/:72→h), AA1(/ɑ/:26→ɔ), Z(/z/:0→ɔ), EY1(/eɪ/:38→ɹ)                |

## 7. Kết luận & Khuyến nghị chọn Model cho CPU Production

1. **Tương quan cao nhất với điểm thật của Educa VN-Kids:** **`HuBERT-Base L2-ARPAbet (Selective INT8 + CTC-GOP)`** (PCC = **`0.611`**, Low-Score AUC = **`0.782`**, p50 = **`174.0 ms`**, Size = **`116.3 MB`**).
2. **Độ chính xác mức Phoneme cao nhất (Speechocean762):** **`OpenGOP HuBERT-Base (Selective INT8 + Mini-GOPT)`** (Phone PCC = **`0.623`**, Kids Phone PCC = **`0.731`**, Err AUC = **`0.944`**).
3. **Nhanh nhất trên CPU (4 threads):** **`OpenGOP DistilHuBERT (Selective INT8 + Mini-GOPT)`** (p50 = **`157.5 ms`**, RTF = **`0.0274`**, Size = **`57.5 MB`**).
4. **Tác động của Selective INT8 vs FP32 vs Q4:** So sánh trực tiếp 3 phiên bản của cùng `HuBERT-Base English-IPA` cho thấy Selective INT8 (tự convert bằng `onnxruntime.quantization` chỉ quantize `MatMul`/`Gemm`, giữ `Conv1d` ở FP32) giảm ~3× dung lượng và tăng tốc mạnh trên CPU trong khi giữ gần như nguyên vẹn tương quan điểm phoneme so với FP32.
5. **Supervised Mini-GOPT vs. Pure CTC-GOP:** So sánh `opengop_hubert_base_int8` (có `Mini-GOPT`) và `hubert_base_l2_arpabet_int8` (cùng kiến trúc HuBERT-Base ARPAbet Selective INT8 nhưng chỉ dùng CTC-GOP) chứng minh giá trị của đầu chấm điểm supervised nhỏ (~9.4 MB) trong việc hiệu chuẩn điểm phoneme/word/utterance khớp với đánh giá con người.
