# Đặc tả Quy trình Làm sạch & Chuẩn bị Dữ liệu Huấn luyện (`phoneme_vn_kids`)

> Tài liệu này được xây dựng dựa trên **audit thực tế** 3,000 bản ghi gần nhất của `educa_freetrial_v2.ft_ispeak_audio` và phân tích âm học 60 audio thực tế của học sinh Việt Nam.

---

## 1. Các vấn đề "bẩn" thực tế phát hiện trong dữ liệu MongoDB

### 1.1. Audit metadata (`educa_freetrial_v2.ft_ispeak_audio`, ~157k docs)
Từ 3,000 bản ghi gần nhất (`711` học sinh, TB `4.22` clip/HS):
- **Tỷ lệ chưa qua guardrail lớn:** `PENDING = 2,025 (67.5%)`, `SKIPPED = 605 (20.2%)`, `SUCCESS = 334 (11.1%)`, `REJECTED = 30 (1.0%)`, `ERROR = 6`.
- **Các lỗi bị guardrail từ chối:** học sinh đọc sai hẳn câu mẫu, im lặng/không có tiếng, chỉ có tiếng ồn đều, tiếng người lớn nói bậy trong nền, học sinh nói chuyện tiếng Việt thay vì đọc tiếng Anh.
- **Lệch câu mẫu (Prompt Concentration):** Trong 3,000 docs chỉ có **36 câu mẫu `correct_text` duy nhất** (*"No thanks"*, *"What can you do"*, *"I can play the flute"*... lặp >100 lần mỗi câu). Nếu chỉ train trên `ft_ispeak_audio` sẽ bị **overfit từ vựng**.
- **Lệch phân bố điểm:** Nhóm điểm `85–100` chiếm **38.7%** (`1,162/3,000`), trong khi nhóm yếu `1–39` chỉ chiếm `12.0%`.

### 1.2. Audit âm học thực tế trên 60 clip đã qua `status=SUCCESS + guardrail.valid=True`
- **27% clip (16/60) vẫn bị đọc lặp / lẫn giọng phụ huynh** dù đã qua guardrail!
  - Ví dụ thực tế đo được:
    - `"That's a rock"` (8 phonemes, bình thường đọc ~1.2s) → **dài 12.4 giây** (`0.65 phones/sec`).
    - `"There is a cupboard"` (11 phonemes) → **dài 13.8 giây, 17 đoạn VAD** (`0.90 phones/sec`).
    - `"It was rainy"` (9 phonemes) → **dài 14.2 giây, 9 đoạn VAD** (`0.77 phones/sec`).
  - **Hậu quả nếu không lọc:** Forced Alignment (CTC Viterbi) ép căn 8–11 phoneme lên 13 giây audio nhiều lượt nói/giọng phụ huynh → **alignment vỡ hoàn toàn, tạo nhãn rác phá hỏng model**.

---

## 2. Quy trình Làm sạch Dữ liệu 5 Tầng (Cleaning Pipeline)

```text
MongoDB (ft_ispeak_audio + speaking_score_evaluation)
   │
   ▼ [Tầng 1: Lọc Metadata & Phân tầng]
   │  • Bỏ REJECTED / ERROR / score <= 0 / câu < 2 từ
   │  • Chia train/valid/test bất biến theo SHA-256(profile_id) (90/5/5)
   │  • Rải đều 4 rổ điểm (1-39, 40-64, 65-84, 85-100) + chặn trần lặp câu mẫu
   ▼ [Tầng 2: Chuẩn hóa Audio & Lọc lỗi kỹ thuật]
   │  • FFmpeg -> 16kHz mono 16-bit FLAC (nhẹ, không mất chất lượng)
   │  • Bỏ HTTP != 200, file lỗi decode, mean_db < -35 dB, clipping > 2%, SNR < 8 dB
   ▼ [Tầng 3: Hybrid Silero VAD & Xử lý Đọc lặp / Giọng phụ huynh]
   │  • Cắt khoảng lặng đầu/cuối bằng Hybrid Silero VAD (pad 200ms bảo vệ âm cuối)
   │  • Lọc tốc độ đọc: chỉ giữ clip 1 lượt gọn (2.2 <= phones/sec <= 16.0, dur <= 10s)
   │  • (Tùy chọn cứu clip dài > 10s): tách theo khoảng nghỉ > 0.6s, chọn 1 đoạn khớp nhất
   ▼ [Tầng 4: Xác thực nội dung — Khác với ASR!]
   │  • Kiểm tra Language ID = tiếng Anh (bỏ đoạn nói chuyện tiếng Việt)
   │  • Kiểm tra CTC Alignment / ASR overlap mức mềm (word_overlap >= 0.45 hoặc CER <= 0.50)
   │    ⚠️ QUAN TRỌNG: KHÔNG lọc chặt WER <= 0.1 như ASR vì PHẢI GIỮ các câu đọc sai âm!
   ▼ [Tầng 5: Tạo nhãn & Trộn đa nguồn]
      • Khai thác weak-label từ `ai_result_data.feedback` (từ yếu / từ tốt / gợi ý IPA)
      • Chạy Teacher offline GPU sinh soft phoneme labels
      • Trộn với Speechocean762 (gold 5 chuyên gia) + câu sạch Lớp 1–9 (speaking_score_evaluation)
```

---

## 3. Bộ Ngưỡng Lọc Đề xuất (Data Quality Gate)

| Tiêu chí lọc | Ngưỡng giữ (`KEEP`) | Mục đích |
| :--- | :--- | :--- |
| `status` & `guardrail` | Ưu tiên `SUCCESS` & `guardrail.valid=true`; mở rộng sang `PENDING` có `score > 0` nếu cần >10k câu | Loại bỏ rác rõ ràng ngay từ tầng query |
| Độ dài sau `vad_edges` | **`0.7s <= trimmed_sec <= 10.0s`** | Bỏ file cụt và file đa lượt quá dài |
| Tốc độ âm vị (`phones/sec`) | **`2.2 <= num_phones / trimmed_sec <= 16.0`** | **Chốt chặn chính** loại bỏ 27% clip đọc lặp 2–3 lần / phụ huynh đọc mớm |
| Tỷ lệ tiếng nói (`speech_ratio`) | **`speech_sec / trimmed_sec >= 0.40`** | Bỏ clip có khoảng trống chết chiếm >60% |
| Số đoạn VAD (`n_vad_segs`) | **`1 <= n_vad_segs <= 5`** *(với khoảng nghỉ > 0.35s)* | Bỏ clip rời rạc / nhiễu cắt vụn |
| Âm lượng & Clipping | **`mean_db >= -35 dB`**, **`peak_db >= -20 dB`**, **`clip_ratio <= 2%`** | Bỏ file thì thầm, im lặng, vỡ mic |
| Ước lượng SNR | **`snr_db >= 8.0 dB`** | Bỏ tạp âm nền quá át giọng học sinh |
| Trần lặp câu mẫu (`prompt_cap`) | Tối đa **`200–300` clip / `correct_text`** | Chống overfit vào 36 câu Free Trial |
| Trần mỗi học sinh (`speaker_cap`) | Tối đa **`3–5` clip / `profile_id`** (trong 1 đợt) | Ưu tiên đa dạng giọng trẻ em Bắc–Trung–Nam |
| Split chống rò rỉ | `SHA-256("phoneme_vn_kids_v1:" + profile_id) % 100` → `0..4 test`, `5..9 valid`, `10..99 train` | Tuyệt đối không rò rỉ giọng giữa train và test |

---

## 4. Chiến lược Phối trộn Dữ liệu Huấn luyện (Data Mixing)

Vì `ft_ispeak_audio` chỉ xoay quanh ~36 câu mẫu Free Trial, để model chấm tốt **mọi câu tiếng Anh Lớp 1–9** mà vẫn sát đặc trưng học sinh Việt Nam, tập train nên phối trộn **3 nguồn**:

| Nguồn dữ liệu | Quy mô đợt 1 (PoC) | Loại nhãn | Vai trò trong training |
| :--- | ---: | :--- | :--- |
| **1. `Speechocean762` (train split, CC BY 4.0)** | 2,500 câu *(~47k phonemes, 50% trẻ em)* | **Gold 5 chuyên gia** ở mức Phoneme (0–2) + Word + Utterance | Giữ chuẩn thang điểm phoneme quốc tế, không bị trôi |
| **2. Educa `ft_ispeak_audio` (đã clean 5 tầng)** | 5,000 – 8,000 câu *(rải đều 4 rổ điểm, cap prompt)* | **Real `score` câu (0–100)** + **Teacher soft phoneme** + **`feedback` weak-margin** | Học giọng thật trẻ em VN, mic thực tế và tiêu chí điểm Educa |
| **3. Educa `speaking_score_evaluation` (tùy chọn đợt 2)** | 5,000 – 10,000 câu cắt VAD *(Lớp 1–9, qua 2-Teacher ASR)* | **Teacher soft phoneme** + `pronunciationScore` | Mở rộng vốn từ vựng & phủ đủ ngữ cảnh âm vị Lớp 1–9 |

### Bộ Test Vàng (VN-Kids Gold Test Set — Khuyến nghị làm song song)
- Trích **300–500 câu sạch** từ split `test` (`bucket 0..4`, speaker-disjoint, phủ đủ các lỗi đặc trưng VN: mất âm cuối `/t, d, k, s, z/`, `/θ/→/t/`, `/ð/→/d/`, cụm phụ âm).
- Xuất sẵn file CSV mẫu theo đúng **41 ký hiệu IPA chuẩn** (`0 = sai/nuốt`, `1 = chưa rõ`, `2 = chuẩn`) để giáo viên tiếng Anh Educa chấm tay (~2–3 giờ công) → dùng làm **thước đo chuẩn duy nhất** để quyết định bản model nào được đưa lên production.
