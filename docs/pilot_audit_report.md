# Báo cáo Pilot Audit & So sánh Kiến trúc Lưu trữ (`phoneme_vn_kids` vs `asr_vn_kids`)

Tài liệu tổng hợp kết quả chạy **Pilot local (`pilot_v1`, 160 mẫu phân tầng đều 4 dải điểm, chưa push lên Hugging Face)** và các điều chỉnh đã áp dụng sau khi tham khảo kiến trúc chống trùng & lưu trữ của `asr_vn_kids`.

---

## 1. Kiến trúc Lưu trữ & Chống trùng tham khảo từ `asr_vn_kids` (tái thiết kế độc lập)

| Thành phần | Thiết kế từ `asr_vn_kids` | Áp dụng & nâng cấp trong `phoneme_vn_kids` |
| :--- | :--- | :--- |
| **Chống trùng tầng 1 — `doc_id` PK** | Bảng `documents` lưu mọi MongoDB `_id` đã duyệt (gồm cả bài fail/reject) trong `registry.sqlite` (WAL + `threading.Lock`). | Giữ nguyên + dùng **lazy MongoDB cursor** có filter server-side `{"status": "SUCCESS", "score": {"$gt": 0}}` để các wave sau lướt thẳng qua bài cũ. |
| **Chống trùng tầng 2 — `url_hash`** | — | **Bổ sung mới:** băm SHA-256 URL (bỏ query signature) để chặn trùng link CDN trước khi tải. |
| **Chống trùng tầng 3 — `audio_sha256`** | — | **Bổ sung mới:** băm SHA-256 nội dung PCM 16kHz sau giải mã để chặn học sinh gửi lặp cùng 1 file ghi âm dưới 2 `_id`/URL khác nhau. |
| **Chống trùng tầng 4 — Speaker-disjoint split** | `SHA-256(salt + speaker_id) % 100` cố định vĩnh viễn theo học sinh across `v1/v2/v3`. | `SHA-256("phoneme_vn_kids_v1:split:" + profile_id) % 100`: `0..4 -> test (5%)`, `5..9 -> valid (5%)`, `10..99 -> train (90%)`. |
| **Lưu trữ HF tăng dần (Incremental Shards)** | Bảng `batches` lưu `shard_start_idx..shard_end_idx`; chỉ đóng gói & upload shard mới (`000000`, `000001`...), không ghi đè shard cũ; xóa FLAC local sau mỗi wave. | Đóng gói cặp file `{split}/meta.<XXXXXX>.jsonl.gz` + `{split}/audio.<XXXXXX>.tar` tăng dần, bắt buộc **`private=True`** (tự hủy nếu repo không private), hỗ trợ `--hf-tag`, xóa FLAC local sau upload để ổ đĩa luôn nhẹ `< 1 GB`. |

---

## 2. Kết quả Pilot Audit (`pilot_v1` — 160 mẫu thực tế `ft_ispeak_audio`)

- **Phạm vi Pilot:** `160` clip `status=SUCCESS` lấy mẫu cân bằng đều 4 dải điểm (`40` clip mỗi dải: `1–39`, `40–64`, `65–84`, `85–100`), chạy đủ 5 tầng lọc trên CPU (`Silero VAD ONNX` + `hubert_base_l2_arpabet_int8`).
- **Tỷ lệ giữ sạch (`keep_rate`):** **`107 / 160` (66.87%)**, **0% lỗi HTTP/decode**, **`96` học sinh duy nhất**, **`31` câu prompt khác nhau**.
- **Chia tập bất biến theo học sinh:** `train = 90` (`81` HS), `valid = 8` (`8` HS), `test = 9` (`7` HS).
- **Thời lượng trước -> sau VAD:** `497.58s -> 353.71s` (cắt bỏ **28.9%** khoảng lặng chết đầu/cuối).

### 2.1. Phân bố Giữ / Loại theo 4 dải điểm (`educa_score`)

| Dải điểm `educa_score` | Quét | Giữ sạch (`clean_kept`) | Tỷ lệ giữ | `too_long_multi_turn` (>10s) | `low_phones_per_sec` (<2.2/s) | `low_speech_ratio` (<0.40) | `too_quiet` / `low_snr` / `too_short` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `low_1_39` | 40 | **26** | 65.0% | 2 | 8 | 0 | 4 |
| `mid_40_64` | 40 | **26** | 65.0% | 7 | 5 | 1 | 1 |
| `good_65_84` | 40 | **29** | 72.5% | 7 | 2 | 2 | 0 |
| `high_85_100` | 40 | **26** | 65.0% | 10 | 4 | 0 | 0 |
| **Tổng** | **160** | **107** | **66.9%** | **26 (16.3%)** | **19 (11.9%)** | **3 (1.9%)** | **5 (3.1%)** |

### 2.2. Thống kê phân vị (p10 / p50 / p90) của `107` clip giữ sạch

| Chỉ số | Min | p10 | p50 (Median) | p90 | Max | Nhận xét |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `trimmed_sec` (s) | 0.94 | 1.50 | 2.63 | 5.91 | 9.64 | Rất gọn, đúng 1 lượt đọc câu ngắn |
| `phones_per_sec` | 2.32 | 3.04 | 4.73 | 7.09 | 12.23 | Tự nhiên với trẻ em L2 |
| `speech_ratio` | 0.41 | 0.51 | 0.72 | 0.84 | 0.91 | Ít khoảng chết |
| `snr_db` (dB) | 10.05 | 16.79 | 25.86 | 32.82 | 48.83 | Âm thanh sạch |
| `mean_db` (dB) | -34.91 | -27.16 | -18.98 | -13.09 | -8.66 | Không bị clip (`clip_ratio <= 0.003`) |
| `ctc_match_ratio` | 0.43 | 0.76 | 0.91 | 1.00 | 1.00 | Không giết nhầm mẫu đọc sai điểm thấp |
| `ctc_mean_gop` | -4.02 | -2.58 | -1.43 | -0.38 | 0.00 | Căn chỉnh khớp tốt với `correct_text` |

---

## 3. Đánh giá từng phương pháp Preprocess & Các lỗi thực tế Pilot đã phát hiện

1. **Tầng 2 & 3 (Audio + Hybrid Silero VAD + `phones/sec` + `<= 10s`) — ĐẠT CHUẨN, KHÔNG CẦN NỚI:**
   - Kiểm tra toàn bộ `10/10` mẫu điểm cao (`85–100`) bị loại do `too_long_multi_turn` đều là các câu cực ngắn (*"No thanks"*, *"This is a cup"*, *"That's a rock"*, *"It was rainy"*) nhưng kéo dài **11.2–13.6s** với **4–11 đoạn VAD** và `phones/sec = 0.52–1.78` (học sinh/phụ huynh đọc lặp nhiều lượt). Loại bỏ nhóm này là **bắt buộc** để tránh làm hỏng căn chỉnh phoneme.
   - Tỷ lệ giữ ở dải điểm thấp `low_1_39` (**65%**) ngang bằng dải điểm cao `high_85_100` (**65%**) → **không bị thiên lệch loại mất mẫu phát âm sai**.
2. **Tầng 4 (Soft CTC Alignment Gate `match >= 0.35`, `mean_gop >= -6.5`) — ĐẠT CHUẨN AN TOÀN:**
   - Trên tập `status=SUCCESS` (đã qua guardrail Educa), `0` mẫu bị loại oan; mẫu biên thấp nhất (`"No thanks"`, `educa_score=15`, `ctc_match=0.43`, `ctc_gop=-4.02`) vẫn được giữ đúng để model học lỗi thiếu âm cuối `/s/`.
   - Giữ nguyên tầng này như lưới an toàn chống tiếng Việt lạc đề / đọc nhầm câu khi chạy hàng loạt quy mô lớn (đặc biệt nếu bật thêm `PENDING`).
3. **Tầng 5 (`feedback_miner.py`) — PHÁT HIỆN LỖI NGHIÊM TRỌNG TRONG PILOT & ĐÃ FIX XONG:**
   - Bản trước Pilot bị gán nhầm từ sai thành `good_words` khi câu nhận xét dùng cấu trúc điều kiện/mục tiêu tiếng Việt (*"tuy nhiên con lưu ý không thêm âm s vào từ walk để câu nói chính xác hơn"*, *"nếu con không đọc nhầm sand thành second thì câu sẽ chính xác"*, *"chỉ cần tránh đọc từ decorate... sẽ rất tốt"*, *"bù lại..."*, *"bên cạnh đó..."*).
   - **Đã sửa & kiểm chứng lại trên toàn bộ `107` mẫu Pilot:** tách thêm mệnh đề theo `nếu / chỉ cần / bù lại / bên cạnh đó / còn`, cắt bỏ vế mục tiêu tương lai (`để ... / thì ... sẽ ... / cô tin con sẽ ...`) trước khi chấm cực tính tích cực, bổ sung trích xuất âm không có dấu gạch chéo (`âm đuôi k trong từ like`). Kết quả: `15/15` mẫu kiểm tra tay đúng **100%**, tỷ lệ trích được `weak_words` tăng từ **65.4% -> 85.0% (`91/107`)**, `good_words` tăng `63 -> 72`, `flagged_ipa` tăng `21 -> 24`, pass `13/13` unit tests.
4. **Tối ưu tốc độ cho chạy hàng loạt (đã áp dụng):**
   - Đẩy filter `{"status": "SUCCESS", "score": {"$gt": 0}}` lên phía server MongoDB thay vì kéo toàn bộ `PENDING`/`SKIPPED` qua mạng (trong Pilot mất 1m48s để quét 18,317 docs → sẽ nhanh hơn nhiều lần khi lọc server-side và dùng `--success-only`).
   - Chuyển xử lý tải + giải mã + VAD/CTC sang dạng **streaming (`as_completed`)**, ghi FLAC và giải phóng RAM ngay từng clip + log tiến độ mỗi 25 clip.
