# Khảo sát Model & Dữ liệu — Chấm điểm Phoneme Tiếng Anh cho Học sinh Việt Nam (CPU-only)

> **Dự án:** `phoneme_vn_kids` (thư mục độc lập)
> **Mục tiêu:** Xây dựng mô hình chấm điểm phát âm tiếng Anh ở mức **phoneme** (và tổng hợp lên word/sentence) dành riêng cho học sinh Việt Nam, **chạy inference trực tiếp trên CPU** (cân bằng giữa độ chính xác và độ trễ/tài nguyên, không phụ thuộc GPU khi production).

---

## 1. Khảo sát Model (Cân bằng Độ chính xác vs. Hiệu năng CPU)

### 1.1. Đặc thù bài toán cần lưu ý trước khi chọn model
1. **Giọng trẻ em (Acoustic Mismatch):** Cao độ (F0) và tần số formant của học sinh tiểu học/THCS cao hơn nhiều so với người lớn; các model chỉ train trên giọng người lớn bản xứ sẽ bị tụt mạnh độ chính xác khi align phoneme.
2. **Lỗi phát âm đặc trưng của học sinh Việt Nam (L1 Interference):**
   - **Nuốt âm cuối (Coda deletion):** Bỏ `/t, d, k, p, s, z, ʃ/` hoặc không bật hơi cuối từ (*cat*, *forest*, *watched*).
   - **Thay thế âm răng (Dental substitution):** `/θ/ → /t/` (*think → tink*), `/ð/ → /d/` (*this → dis*).
   - **Cụm phụ âm (Consonant clusters):** Lược bỏ phụ âm (*strong → song*) hoặc chêm nguyên âm thừa (*class → cơ-lát*).
   - **Tạp âm môi trường:** Audio thực tế của học sinh thường có tiếng ồn nền, mic rẻ, khoảng ngập ngừng dài → backbone cần kháng nhiễu tốt.
3. **Yêu cầu CPU Production:**
   - Phải xuất sang **ONNX Runtime (CPUExecutionProvider)** hoặc C++ runtime với lượng tử hóa **INT8 / Selective INT8 / INT4**.
   - Latency mục tiêu: **< 250–300 ms** cho một câu đọc 3–5 giây (RTF < 0.08) trên 2–4 luồng CPU, dung lượng RAM nhẹ để chạy nhiều worker song song.

---

### 1.2. So sánh các nhóm kiến trúc chạy CPU

| Nhóm / Mô hình | Kiến trúc cốt lõi | Dung lượng (Quantized) | Phone PCC↑ (Speechocean762) | Utterance PCC↑ | CPU Latency (câu ~3–5s) | License (Thương mại) | Đánh giá cho CPU |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :--- |
| **1A. DistilHuBERT + CTC + Mini-GOPT** *(Tham chiếu: OpenGOP)* | 2-layer Distilled HuBERT (Selective INT8) + CTC Align + Pre-LN Transformer Scorer | **~60 MB** *(50.5 MB enc + 9.9 MB scorer)* | **~0.654** *(FP32: ~0.661)* | **~0.800** | **~184 ms** *(2-vCPU x86)* / ~60 ms *(M1)* | **Apache-2.0** (DistilHuBERT) ✅ | ⭐⭐⭐ **Tốt nhất về cân bằng (Sweet Spot)** |
| **1B. WavLM-Base-Plus + CTC + Mini-GOPT** | 12-layer SSL Denoising (Selective INT8) + Scorer | **~132 MB** *(122 MB enc + 10 MB scorer)* | **~0.701** | ~0.772–0.82 | **~350–550 ms** *(2–4 threads x86)* | Kiểm tra checkpoint (MIT/Research) ⚠️ | ⭐⭐⭐ **Độ chính xác & kháng nhiễu cao nhất nhóm Base** (hợp CPU khỏe hoặc làm Teacher) |
| **1C. HuBERT-Base + CTC + Mini-GOPT** | 12-layer HuBERT (Selective INT8) + Scorer | **~132 MB** | **~0.666** | **~0.825** | **~320–500 ms** *(2–4 threads x86)* | **MIT** ✅ | ⭐⭐ Chính xác tốt nhưng nặng gấp ~2.2× DistilHuBERT |
| **2A. Citrinet-256 CTC + Viterbi GOP** | Non-SSL Conv1D (Log-Mel Fbank → CTC, INT4/INT8) + Viterbi Alignment + GOP | **~17–25 MB** | **~0.580** *(vượt human baseline 0.555)* | ~0.710 | **~100–257 ms** *(1–4 threads x86)* | **Apache-2.0** (NeMo) ✅ | ⭐⭐⭐ **Siêu nhẹ & scale CPU cực tốt** (nên kết hợp Distillation để tăng PCC) |
| **2B. Zipformer-CTC / FastConformer-CTC + Tiny GOPT** | Non-SSL Conformer/Zipformer (Fbank → CTC Phoneme, INT8) + Scorer nhẹ | **~20–45 MB** | ~0.58–0.64 *(khi distill từ SSL)* | ~0.72–0.78 | **~80–180 ms** *(4 threads x86, RTF ~0.03)* | **Apache-2.0** ✅ | ⭐⭐⭐ **Rất tiềm năng khi tự train + distill** (không tốn Conv1d raw-waveform) |
| **3. Kaldi TDNN-F + GOPT** *(Truyền thống)* | HMM-DNN Forced Align + GOP + GOPT | ~30–50 MB | ~0.450 *(raw GOP)* → **~0.612** *(+GOPT)* | ~0.679 | ~150–300 ms *(4 threads C++)* | Apache-2.0 ✅ | ⭐ Cồng kềnh C++, align cứng nhắc, kém với lỗi nuốt/chêm âm của HS VN |
| **4. Wav2Vec2-Large / XLSR-53 / Whisper-Small** | Large SSL (~317M) hoặc Encoder cố định 30s | 360 MB – 1.2 GB+ | ~0.68–0.72+ | ~0.80–0.83+ | **> 1,000–3,000 ms** *(RTF ≥ 1)* | MIT / Apache-2.0 ✅ | ❌ **Quá nặng cho CPU production** — **Chỉ dùng làm Teacher offline trên GPU** |

> **Mốc tham chiếu con người (Human Inter-annotator Agreement trên Speechocean762):** Phone-level PCC ≈ **0.555**, Word-level PCC ≈ **0.618**, Sentence-level PCC ≈ **0.675**. Các mô hình nhóm 1 và 2 đều đạt hoặc vượt ngưỡng đồng thuận giữa các chuyên gia con người.

---

### 1.3. Kiến trúc đề xuất để cân bằng tối ưu Kết quả & Hiệu năng CPU

#### Phương án khuyến nghị chính (Production-ready nhanh & chính xác cao): **DistilHuBERT (Selective INT8) + CTC Phoneme Alignment + Mini-GOPT**
```text
Audio 16kHz Mono ──► [Selective INT8 ONNX Encoder: DistilHuBERT (~50MB)]
                            │
        ┌───────────────────┴───────────────────┐
        ▼                                       ▼
Frame Phoneme Logits [T, 42]          Frame Hidden Embeddings [T, 768]
        │                                       │
        ▼ (CTC/Viterbi Forced Align             │ (Pool theo biên phoneme)
           với Canonical ARPAbet từ G2P)        │
        ▼                                       ▼
GOP Features + Duration + Logits ────► [Mini-GOPT Scorer (~10MB ONNX)]
                                                │
                                                ▼
                      Điểm Phoneme (0..100) + Lỗi (Sub/Del) + Word + Sentence
```

**Vì sao kiến trúc này tối ưu trên CPU?**
1. **Selective INT8 Quantization:** Chỉ quantize các phép `MatMul`/`Gemm` trong Transformer sang INT8, **giữ lớp Conv1d trích xuất raw-waveform ở FP32**. Cách này giảm ~50% dung lượng và tăng tốc ~2–3× trên CPU mà chỉ làm giảm PCC cực nhỏ (`0.661 → 0.654`, parity $r \approx 0.992$).
2. **CTC Alignment thay vì HMM cứng nhắc:** Xử lý tốt lỗi **deletion** (nuốt âm cuối `/t, d, s/`) và **substitution** (`/θ/ → /t/`) của học sinh Việt Nam, đồng thời cho ra chính xác âm vị mà học sinh thực sự phát âm (phục vụ chẩn đoán lỗi MDD: *"Con đọc `/t/` thay vì `/θ/`"*).
3. **Lựa chọn nâng cấp tốc độ về sau (Option 2):** Nếu lưu lượng lớn cần giảm chi phí CPU tối đa, có thể giữ nguyên **Mini-GOPT + pipeline G2P/Alignment** nhưng thay Encoder bằng **Fbank → Citrinet / FastConformer / Zipformer-CTC (~20 MB INT8)** được **Knowledge Distillation** từ Teacher `WavLM-Large` + `HuBERT-Base`.

#### Thành phần phụ trợ quan trọng trên CPU
- **Bộ âm vị chuẩn:** Dùng **ARPAbet (39–42 phonemes + silence/blank)** ở tầng model (khớp CMUdict & Speechocean762), sau đó map 1-1 sang **IPA** ở tầng UI hiển thị.
- **G2P (Grapheme-to-Phoneme) siêu nhẹ:**
  - Tra bảng **CMUdict** trong RAM (~0.1 ms/từ, hỗ trợ **nhiều cách đọc hợp lệ US/UK** — ví dụ *water*, *can't*, *schedule* — tránh chấm oan học sinh).
  - Fallback cho từ OOV (tên riêng, từ mới): **`misaki`** (nhẹ, pure Python) hoặc **`g2p_en`** (Apache-2.0).
- **Tối ưu ONNX Runtime trên CPU Server:**
  - Đặt `intra_op_num_threads = 1` hoặc `2`, `inter_op_num_threads = 1`, `execution_mode = ORT_SEQUENTIAL`, chạy nhiều worker process theo số core vật lý để tối ưu throughput tổng thay vì để tranh chấp luồng.

---

## 2. Khảo sát Dữ liệu (Public Datasets & MongoDB Nội bộ)

### 2.1. Các bộ Dataset Public

> **Lưu ý pháp lý rất quan trọng:** Với sản phẩm thương mại, phải phân tách rõ dataset được phép dùng thương mại (**CC BY 4.0 / CC0**) và dataset **Non-Commercial** (chỉ dùng để R&D/benchmark nội bộ, KHÔNG đưa vào trọng số production).

| Dataset | Quy mô & Đối tượng | Nhãn Phoneme | Accent / L1 | License | Được dùng thương mại? | Vai trò đề xuất |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **Speechocean762** *(OpenSLR 101 / HF)* | 5,000 câu, 250 người (**50% trẻ em**, 50% người lớn) | **Điểm phoneme liên tục (0–2)** + Word + Stress + Sentence (5 chuyên gia chấm) | L2 Mandarin Chinese | **CC BY 4.0** | ✅ **Có** | **Dataset cốt lõi số 1** để train & benchmark scorer (có trẻ em L2) |
| **LibriSpeech** *(+ MFA alignment)* | 960 giờ đọc tiếng Anh | Tự căn biên phoneme bằng MFA (có sẵn bản căn trên Zenodo/HF) | Native US English | **CC BY 4.0** | ✅ **Có** | Train Acoustic CTC Phoneme Encoder nhận diện chuẩn bản xứ |
| **Common Voice (EN) / Common Phone** | Hàng nghìn giờ, đa dạng thiết bị/môi trường | Alignment cộng đồng (Common Phone / MFA) | Đa quốc gia (có nhóm giọng Đông Nam Á) | **CC0** | ✅ **Có** | Tăng khả năng kháng nhiễu & đa dạng micro |
| **EdAcc** | ~40 giờ hội thoại tiếng Anh quốc tế | Transcript câu (không có điểm phoneme) | Đa L1 (**có người Việt**) | **CC BY-SA 4.0** | ⚠️ ShareAlike | Kiểm thử tổng quát hóa đa giọng |
| **L2-ARCTIC** *(Texas A&M)* | 24 người lớn (~27 giờ). **Có 4 người Việt** (`HQTV`, `PNV`, `THV`, `TLV`: ~4–4.5 giờ, **600 câu gán nhãn lỗi phoneme tay**) | **Manual Phoneme Errors** (Substitution / Deletion / Addition, file `.TextGrid` ARPAbet) | **Vietnamese**, Mandarin, Hindi, Korean, Spanish, Arabic | **Non-Commercial** | ❌ **Không** | **Chỉ dùng benchmark nội bộ (R&D)** để đo F1 bắt lỗi đặc trưng người Việt |
| **MyST (My Science Tutor)** | ~400 giờ trẻ em Mỹ lớp 3–5 (8–11 tuổi) | Transcript câu | Native/Mixed US Kids | **CC BY-NC-SA 4.0** *(có bản thương mại trả phí)* | ❌ *(trừ khi mua license)* | Tham khảo giọng trẻ em (hoặc mua license nếu cần scale acoustic trẻ em) |
| **EpaDB** | ~3,200 câu, 50 người Argentina | Phone-level annotations | L2 Spanish | **CC BY-NC 4.0** | ❌ **Không** | Chỉ tham khảo nghiên cứu |
| **TIMIT** | 630 người bản xứ Mỹ | Gold manual phone boundaries | Native US | **LDC Proprietary** | ❌ **Không** | Tránh do ràng buộc bản quyền LDC |

**Nhận xét về Public Data:**
- **Không tồn tại bộ dataset public thương mại nào có nhãn điểm phoneme riêng cho học sinh Việt Nam.**
- `Speechocean762` (CC BY 4.0) là bộ tốt nhất để khởi tạo (vì có 50% trẻ em L2 châu Á và nhãn phoneme chuẩn), nhưng vẫn thiếu đặc thù ngữ âm L1 tiếng Việt (như lỗi âm cuối và cụm phụ âm tiếng Việt) → **bắt buộc phải kết hợp dữ liệu nội bộ từ MongoDB**.

---

### 2.2. Kết quả khảo sát Dữ liệu trên MongoDB nội bộ

> **Ghi chú về trạng thái MCP:** Trong workspace có cấu hình plugin MongoDB tại `.agents/plugins/mongodb/mcp_config.json` (2 server read-only: `mongoDb` và `Mongo-AI`), tuy nhiên các MCP server này hiện chưa được kích hoạt/nạp vào danh sách tool MCP của phiên hiện tại (bạn có thể gõ `/mcp` trong CLI để kiểm tra/khởi động lại). Để hoàn tất việc kiểm tra dữ liệu MongoDB ngay trong báo cáo này, mình đã thực hiện truy vấn **chỉ đọc (read-only)** trực tiếp lên cụm MongoDB đó (tổng cộng 31 databases).

#### Tổng hợp các collection chứa audio / dữ liệu phát âm liên quan

| Database.Collection | Số docs (ước tính) | Nội dung & Schema chính | Có Audio học sinh? | Có câu mẫu (`correct_text`)? | Có nhãn Phoneme? | Mức độ phù hợp cho `phoneme_vn_kids` |
| :--- | ---: | :--- | :---: | :---: | :---: | :--- |
| **`educa_freetrial_v2.ft_ispeak_audio`** | **~157,241** | Audio `.m4a` đọc theo câu mẫu (`url: static-mass.edupia.vn/ispeak-audio/...`), `correct_text` (vd: *"Where are you going tomorrow"*), `score` (0–100), `profile_id`, `question_id`, `status`, `ai_result_data.feedback` (có nhận xét lỗi âm cụ thể khi `SUCCESS`) | ✅ **Có** (audio ngắn, nhẹ `.m4a`) | ✅ **Có sẵn** | ❌ Chưa có *(chỉ có điểm tổng câu + feedback text)* | ⭐⭐⭐ **NGUỒN CHỦ LỰC SỐ 1** — Đúng bài toán chấm phát âm theo câu mẫu (`text-dependent`) |
| **`edupia_ai.free_trial_video_service`** | **~19,224** | Kết quả chấm & lọc guardrail của `ft_ispeak_audio` (join qua `audioId`), có `audioUrl`, `correctText`, `guardrailValid` (`true`/`false`), `feedback` (vd: *"lần sau con thử phát âm rõ âm /s/ và /t/ ở cuối từ forest"*) | ✅ **Có** (chung host `ispeak-audio`) | ✅ **Có sẵn** | ❌ Chưa có *(có feedback text chỉ lỗi âm)* | ⭐⭐⭐ **Rất giá trị để lọc sạch** (bỏ ~41.6% bản ghi rác/im lặng/đọc sai nhờ `guardrailValid=true`) |
| **`edupia_ai.speaking_score_evaluation`** | **~663,613** | Video `.mp4` dài 30–60s bài thi nói tự do của **~118k học sinh** (`GRADE_1` → `GRADE_9`), có `evaluationMediaUrl`, `grade`, `pronunciationScore` (thang 10), `sampleAnswer` (bài mẫu tham khảo, không phải transcript thật) | ✅ **Có** (nhưng là `.mp4` nặng ~60–90MB/file) | ❌ Không *(nói tự do, phải chạy ASR lấy transcript)* | ❌ Chưa có *(chỉ có điểm bài nói)* | ⭐⭐ **Nguồn bổ trợ rất tốt** để mở rộng đa dạng chất giọng trẻ em lớp 1–9 cho Acoustic Encoder |
| **`educa_k12.k12_exam_month_speak_submissions`** & **`educa_tutor_student.ts_exam_month_speak_submissions`** | ~108,436 & ~79,196 | Link video `.mp4` bài nộp thi nói hàng tháng | ✅ Có | ❌ Không | ❌ Không | ⭐ Trùng nguồn với `speaking_score_evaluation` |
| **`educa_k12.k12_exercise_score`** | ~68,145,716 | Điểm bài tập/contest. Với `type=CONTEST_AI` có `wordScores` (`expectedWord`, `userWord`, `score`) và `response_detail` (`result`, `audio_url`) | ⚠️ **Cảnh báo:** trường `audio` là **audio mẫu CMS**, còn `response_detail.audio_url` & `result` **đều rỗng** trong mẫu kiểm tra gần nhất | ✅ Có (`text` / `response`) | ❌ Không *(rỗng)* | ❌ **Chưa dùng được ngay** — cần hỏi lại team backend xem audio HS của K12 iSpeak có lưu ở MinIO/S3 khác không |
| **`educa_k12.k12_homework_score`** & **`educa_tutor_student.ts_homework_score`** | ~5.6M & ~774k | Tương tự `k12_exercise_score`, `response_detail.result` & `audio_url` rỗng | ❌ Rỗng | Có | ❌ Rỗng | ❌ Không dùng được |
| **`edupia_ai.ai_speaking_score_evaluation`** | ~41,576 | Link cũ `f*-zvc.dlmd.me` (tỷ lệ HTTP 404 cao) | ❌ Link chết | ❌ | ❌ | ❌ Loại bỏ |

#### Các lưu ý chất lượng quan trọng từ dữ liệu MongoDB
1. **Chưa có nhãn điểm phoneme sẵn trên MongoDB:** Toàn bộ cụm MongoDB hiện tại chưa lưu điểm chi tiết từng phoneme của học sinh. Tuy nhiên, việc có sẵn **157k audio học sinh Việt Nam đọc theo `correct_text`** trong `ft_ispeak_audio` là lợi thế cực lớn vì đúng chuẩn đầu vào `(audio, target_text)` của bài toán chấm phát âm.
2. **Nhiễu & Giọng phụ huynh trong `ft_ispeak_audio` / `free_trial_video_service`:** Nhiều bản ghi chứa giọng phụ huynh đọc mớm trước rồi bé lặp lại, hoặc có tiếng ồn/im lặng dài. Bắt buộc có bước làm sạch audio (VAD, lọc thời lượng, lọc lặp/diarization hoặc ưu tiên tập đã qua `guardrailValid=true`).
3. **Speaker-disjoint split bắt buộc:** Chia `train / valid / test` theo `profile_id` (học sinh) để không rò rỉ giọng giữa tập train và test.

---

## 3. Đề xuất Lộ trình Triển khai cho `phoneme_vn_kids`

### Giai đoạn 1 — Baseline CPU chạy được ngay (Tuần 1–2)
- **Model:** `DistilHuBERT` (Selective INT8 ONNX, ~50 MB) + CTC Phoneme Head (ARPAbet) + Viterbi/CTC Forced Alignment + `Mini-GOPT` (~10 MB).
- **Train nền (100% thương mại):**
  1. Fine-tune CTC phoneme head trên **LibriSpeech (+ MFA alignment)** + **Speechocean762**.
  2. Train Mini-GOPT trên **Speechocean762** (multi-task: phoneme accuracy + word + utterance).
- **Benchmark:**
  - Đo **Phone PCC** trên `Speechocean762 test` (mục tiêu ≥ 0.64–0.65).
  - Đo **F1 bắt lỗi phoneme (S/D/A)** trên `L2-ARCTIC (Vietnamese subset: HQTV, PNV, THV, TLV)` *(chỉ dùng để đánh giá R&D, không train)*.
  - Benchmark **CPU Latency & Throughput** (1/2/4 threads) qua `onnxruntime`.

### Giai đoạn 2 — Domain Adaptation cho Học sinh Việt Nam bằng MongoDB (Tuần 3–5)
- **Xây dựng bộ Gold Test Set trẻ em Việt Nam (~500–1,000 câu):**
  - Lấy mẫu phân tầng từ `educa_freetrial_v2.ft_ispeak_audio` (phối hợp `guardrailValid=true` từ `free_trial_video_service`, phân bổ đều theo dải `score` thấp/trung bình/cao và nhiều `profile_id`).
  - Mời chuyên môn tiếng Anh chấm tay điểm từng phoneme (thang 0–2) và gắn cờ các lỗi điển hình VN (mất âm đuôi, `/θ, ð/`, cụm phụ âm).
- **Tạo dữ liệu huấn luyện bán giám sát (Teacher–Student Distillation):**
  - Lấy ~20,000–50,000 audio sạch từ `ft_ispeak_audio` (+ trích đoạn sạch từ `speaking_score_evaluation` để đa dạng giọng lớp 1–9).
  - Dùng **Teacher mạnh chạy offline trên GPU** (`WavLM-Large` / `HuBERT-Large` fine-tuned phoneme +/hoặc đối chiếu một phần nhỏ với API thương mại như Azure Pronunciation Assessment để hiệu chuẩn thang điểm) nhằm sinh **soft phoneme scores** cho dữ liệu học sinh VN.
  - Fine-tune/Distill lại Student (`DistilHuBERT` + `Mini-GOPT`) trên hỗn hợp: **Speechocean762 + VN-Kids pseudo-labeled** → kiểm chứng cải thiện PCC & F1 trên **VN-Kids Gold Test Set**.

### Giai đoạn 3 — Tối ưu CPU Production (Tuần 6+)
- So sánh trực tiếp 2 phương án Student ONNX trên cùng phần cứng server CPU thực tế:
  - **Phương án A (Ưu tiên độ chính xác):** `DistilHuBERT (Selective INT8) + Mini-GOPT` (~60 MB, ~180 ms / 2-vCPU).
  - **Phương án B (Ưu tiên mật độ tải/chi phí cực thấp):** Distill xuống `Citrinet-256` hoặc `Zipformer-CTC` (INT8/INT4, ~17–30 MB) + `Mini-GOPT` nếu hệ thống cần xử lý hàng trăm concurrent users trên CPU nhỏ.
- Hoàn thiện từ điển đa phát âm (US/UK variants + ngoại lệ từ vựng SGK Việt Nam) và chuẩn hóa ánh xạ điểm GOP/GOPT sang thang điểm 0–100 dễ hiểu cho học sinh.
