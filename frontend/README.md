# Frontend – Vi PDF Summarizer

Giao diện web tĩnh (HTML/CSS/JS thuần, không cần build) cho Backend API trong `api/server.py`.

## Chạy

```bash
cd frontend
python3 -m http.server 5173
```

Mở `http://localhost:5173`, dán link API (ngrok / trycloudflare từ Colab) vào ô **API Base URL** ở header. Link được lưu trong trình duyệt.

## Tính năng

- **Đầu vào:** 2 tab *Tải PDF / ảnh chụp* (`.pdf`, `.png`, `.jpg`, `.webp`, kéo thả được) và *Dán văn bản* (tối thiểu 30 ký tự).
- **Tuỳ chọn:** `style` (`structured` 3–5 câu / `news_short` 1–2 câu), `auto_crop` (chỉ áp dụng cho tệp), `use_reranking`.
- **Kết quả:** bản tóm tắt + nút Copy; thẻ Guardrail (`faithfulness_score`, `verified_numbers`, `verified_entities`, `copy_4gram_ratio`); danh sách `unverified_numbers` / `unverified_entities` khi có; thông tin chạy (`mode`, `num_pages`, `routes` từng trang, `elapsed_sec`, số ứng viên xếp hạng, số lần sinh lại).
- **Kỹ thuật:** timeout 180 giây, màn hình chờ có đồng hồ và nút Huỷ, thông báo lỗi tiếng Việt cho 400 / 422 / 503 / tunnel hết hạn / hết thời gian chờ.

## Cấu hình (đầu `app.js`)

| Hằng số | Ý nghĩa |
|---|---|
| `DEFAULT_API_URL` | Base URL mặc định khi trình duyệt chưa lưu link nào |
| `API_PATHS` | Path của 2 endpoint tóm tắt |
| `REQUEST_TIMEOUT_MS` | Thời gian chờ tối đa (mặc định 180 000 ms) |
| `FAITH_WARN_THRESHOLD` | Dưới ngưỡng này thẻ độ trung thực chuyển màu cam (mặc định 0.95) |

Mọi request gửi kèm header `ngrok-skip-browser-warning` để ngrok bản miễn phí không trả về trang cảnh báo HTML.
