# Vietnamese PDF Summarizer

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-BF16%20%7C%204--bit-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Weights-FFD21E)](https://huggingface.co/KietNguyen-92/vi-pdf-summarizer-qwen25-7b-grpo)
[![Base Model](https://img.shields.io/badge/LLM-Qwen2.5--7B--Instruct-6C3CE9)](https://huggingface.co/unsloth/Qwen2.5-7B-Instruct)
[![OCR Model](https://img.shields.io/badge/OCR-Qwen2.5--VL--3B-0284C7)](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Trọng số LoRA chính thức trên Hugging Face Hub:** [`KietNguyen-92/vi-pdf-summarizer-qwen25-7b-grpo`](https://huggingface.co/KietNguyen-92/vi-pdf-summarizer-qwen25-7b-grpo) *(Public, tự động tải khi khởi chạy Backend hoặc CLI — không cần tải thủ công).*

Hệ thống tóm tắt tài liệu **PDF & ảnh chụp trang tài liệu tiếng Việt** đầu-cuối hướng tới độ trung thực số liệu cao (`99.11% Factuality`, `99.50%` không bịa số liệu), kết hợp **Smart PDF Router**, **tự động cắt nắn ảnh chụp (`Auto-Crop/Deskew`)**, **OCR đa phương thức (`Qwen2.5-VL-3B-Instruct`)**, mô hình ngôn ngữ lớn **`Qwen2.5-7B-Instruct` tinh chỉnh BF16 LoRA SFT + Online GRPO 4 cổng thưởng**, và **hàng rào hậu kiểm Guardrail 3 lớp**.

---

## 1. Kiến trúc hệ thống

Hệ thống tách biệt rõ **Phân hệ huấn luyện ngoại tuyến (GĐ 0 $\to$ GĐ 4)** và **Phân hệ suy luận đầu-cuối (GĐ 5)** để dễ dàng triển khai dưới dạng dịch vụ Backend API:

<p align="center">
  <img src="assets/architecture_pipeline.jpg" alt="System Architecture Pipeline" width="96%"/>
</p>

### Quy trình suy luận thông minh (Giai đoạn 5)
- **Smart PDF Router:** Tự động phân loại từng trang PDF — trang có lớp văn bản số sạch đi thẳng qua `PyMuPDF` (~0,01s/trang, 0 VRAM); trang scan, bảng biểu phức tạp, bố cục nhiều cột, lỗi font cũ (`TCVN3`/`VNI`) hoặc ảnh chụp điện thoại (`.png`, `.jpg`, `.webp`) đi qua nhánh thị giác.
- **Auto-Crop/Deskew & Blank-Page Guard:** Tự động nắn phối cảnh 4 góc nền bàn tối hoặc cắt lề trắng an toàn bằng OpenCV; phát hiện và bỏ qua trang trắng (`ink_ratio < 0.002 & std < 5.0`) để ngăn VLM OCR bịa chữ trên trang trống.
- **Hai chế độ tóm tắt có điều kiện:**
  - `structured` *(mặc định)*: 3–5 câu giàu thông tin, bảo toàn tuyệt đối số liệu, đơn vị đo lường và thực thể từ bảng biểu/báo cáo PDF.
  - `news_short`: 1–2 câu cô đọng dạng Sapo đọc nhanh.
- **Map–Reduce & Guardrail 3 lớp:** Tự động chuyển sang Map–Reduce cho PDF nhiều trang vượt 2.200 token; áp dụng chặn logit ký tự `_`/`<think>`, xếp hạng Best-of-4 theo độ trung thực (`0.65 * Rank + 0.35 * Factuality`), và tự sinh lại tất định (`T = 0.0`, tối đa 2 lần) nếu phát hiện số liệu chưa kiểm chứng.

<p align="center">
  <img src="assets/router_guardrail.jpg" alt="Smart PDF Router and 3-Layer Guardrail" width="96%"/>
</p>

---

## 2. Kết quả đánh giá định lượng

Đánh giá trên **200 trang PDF tiếng Việt độc lập** (trích từ `FinePDFs-Edu`, 0% trùng URL với tập huấn luyện, chạy BF16 trên NVIDIA A100 40GB):

| Giai đoạn | Vi-R1 | Vi-R2 | Vi-RL | R155-R1 | R155-RL | EViSE-F ↑ | EViSE-C ↑ | EViSE-R ↑ | Factuality ↑ | Num OK ↑ | Ent OK ↑ | Copy 4g ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B-Instruct` (Base) | 56.82 | 37.94 | 43.97 | 73.95 | 50.62 | 0.7558 | 0.8443 | 0.4794 | 95.78% | 94.00% | 88.00% | **26.09%** |
| Phase 1: **BF16 LoRA SFT** (20k gold) | **62.69** | **44.79** | **51.25** | 78.12 | **57.03** | 0.7575 | 0.8729 | 0.5942 | 98.99% | **99.50%** | 90.00% | 26.88% |
| Phase 2: **SFT + Online GRPO** (600 steps) | 62.07 | 43.59 | 50.27 | **78.13** | 56.20 | **0.7745** | **0.8779** | **0.5975** | **99.11%** | **99.50%** | **93.00%** | 27.52% |

- **Giảm 12× lỗi bịa số liệu:** từ `6.0%` (12/200 trang ở Base) xuống chỉ còn **`0.5%`** (1/200 trang ở SFT+GRPO).
- **Kiểm thử ngoài miền (Zero-Shot OOD trên 50 bài báo `VietNews`, 4-bit T4):** đạt **`100.0%` Factuality**, **`100.0%` Num OK**, **`100.0%` Ent OK**, `EViSE-C = 0.9068`, `EViSE-R = 0.7356`.

<p align="center">
  <img src="assets/benchmark_comparison.jpg" alt="3-Stage Benchmark Comparison" width="96%"/>
</p>

---

## 3. Cấu trúc thư mục dự án

```text
vi-pdf-summarizer/
├── api/
│   └── server.py                   # FastAPI Backend sẵn dùng (Swagger UI /docs, GPU Lock, CORS, Singleton lifespan)
├── frontend/
│   ├── index.html                  # Giao diện Web demo tĩnh (HTML/CSS/JS thuần, không cần Node/build)
│   ├── styles.css                  # Kiểu dáng giao diện 2 cột & thẻ chỉ số Guardrail
│   ├── app.js                      # Logic gọi API, timeout 180s, đồng hồ chờ & hiển thị routes từng trang
│   └── README.md                   # Ghi chú cấu hình nhanh cho Frontend
├── src/
│   ├── config.py                   # Cấu hình trung tâm (prompts, OCR, LoRA, GRPO, Guardrail)
│   ├── text_utils.py               # Chuẩn hóa tiếng Việt NFC/dấu thanh, kiểm chứng số liệu & thực thể
│   ├── pdf_router_ocr.py           # Smart PDF Router, Auto-Crop/Deskew, Blank-Page Guard, Qwen2.5-VL-3B OCR
│   ├── summarizer_guardrail.py     # Bộ máy suy luận Map-Reduce, Best-of-4 Reranking & Guardrail 3 lớp
│   └── pipeline/                   # Pipeline tái lập huấn luyện (FinePDFs -> Teacher 32B -> EViSE -> SFT -> GRPO)
├── tests/
│   └── test_core.py                # Unit test chạy nhanh trên CPU
├── notebooks/
│   ├── demo_api_server.ipynb       # Notebook Colab bật nhanh FastAPI Backend + Ngrok cho Demo Web
│   └── colab_training_pipeline.ipynb # Notebook Colab tái lập toàn bộ huấn luyện trên A100 40GB
├── assets/                         # Sơ đồ kiến trúc & biểu đồ đánh giá
├── results/                        # Số liệu đánh giá JSON/CSV chính thức & mẫu đầu ra Demo World Bank
├── cli.py                          # Giao diện dòng lệnh (`selftest`, `infer`, `sft`, `grpo`, `eval`)
├── requirements.txt                # Thư viện gọn nhẹ cho suy luận & Backend API
├── requirements-train.txt          # Thư viện đầy đủ cho huấn luyện & đánh giá
├── .env.example                    # Mẫu biến môi trường cho Backend
└── .gitignore
```

---

## 4. Hướng dẫn chạy Demo Web đầu-cuối (Colab GPU + Frontend Local)

Đây là cách nhanh nhất để demo đầy đủ giao diện Web (kéo thả PDF/ảnh chụp, dán văn bản, xem bản tóm tắt & các chỉ số Guardrail) mà **máy cá nhân không cần GPU**:

### Bước 1: Khởi chạy Backend AI trên Google Colab
1. Tải notebook [notebooks/demo_api_server.ipynb](notebooks/demo_api_server.ipynb) lên Google Colab.
2. Vào **Runtime → Change runtime type** → chọn **GPU** (`L4` ưu tiên, hoặc `T4` / `A100`) và bật **High-RAM** (nếu dùng Colab Pro).
3. Lấy `Authtoken` miễn phí tại [dashboard.ngrok.com/get-started/your-authtoken](https://dashboard.ngrok.com/get-started/your-authtoken), lưu vào **Colab Secrets** với tên `NGROK_AUTHTOKEN` *(hoặc dán trực tiếp vào biến `NGROK_AUTHTOKEN` ở Cell 2)*.
4. Chạy lần lượt **Cell 1** *(clone repo & cài thư viện, ~2–3 phút)* → **Cell 2** *(tải model & mở tunnel, ~2–3 phút)*.
5. Khi thấy `SERVER READY`, copy đường dẫn Ngrok được in ra (dạng `https://xxxx.ngrok-free.dev`).

### Bước 2: Mở giao diện Web trên máy cá nhân (không cần cài Node)
```bash
git clone https://github.com/kietnguyen-0902/vi-pdf-summarizer.git
cd vi-pdf-summarizer
python3 -m http.server 5173 -d frontend
```
Mở trình duyệt tại **`http://localhost:5173`**, dán đường dẫn Ngrok vừa copy vào ô **API Base URL** ở thanh tiêu đề *(URL được tự động lưu trên trình duyệt)*.

### Bước 3: Chạy thử & lưu ý khi trình diễn
- **Warmup trước 1 lượt:** Nên chạy thử trước 1 ảnh (ví dụ `assets/benchmark_comparison.jpg`) để model OCR `Qwen2.5-VL-3B` được nạp sẵn vào bộ nhớ GPU trước khi demo.
- **Tối ưu tốc độ:** Tắt công tắc **Xếp hạng Best-of-4 (`use_reranking`)** khi cần phản hồi nhanh gấp ~3× (~10–25 giây) mà vẫn giữ nguyên Guardrail kiểm chứng số liệu.
- **Gợi ý tài liệu demo:** PDF văn bản số chạy nhanh nhiều trang nhờ `PyMuPDF` (`digital_fast`); với PDF 100% ảnh chụp/scan nên dùng 1–4 trang mỗi lần để đảm bảo nằm gọn trong ngưỡng timeout 180 giây của trình duyệt.
- **Sau khi demo xong:** Ngắt kết nối runtime trên Colab (**Runtime → Disconnect and delete runtime**) và nhấn `Ctrl + C` ở Terminal máy cá nhân.

---

## 5. Hướng dẫn cài đặt & tích hợp cho Backend Developer (Local GPU)

### Yêu cầu phần cứng
- **GPU NVIDIA tối thiểu 16 GB VRAM** (Tesla T4, RTX 4060 Ti 16GB, L4, hoặc A100).
  - Dưới 24 GB VRAM, hệ thống tự động nạp LLM ở chế độ **4-bit** (~6 GB VRAM) và tự động giải phóng VRAM của `Qwen2.5-VL-3B` sau bước OCR để tránh OOM.
  - Trên GPU $\ge 24\text{GB}$ (A100/L40/RTX 3090/4090), cả hai mô hình chạy mượt ở BF16 với tốc độ phản hồi nhanh hơn.

### Bước 1: Clone repo & cài đặt thư viện suy luận
```bash
git clone https://github.com/kietnguyen-0902/vi-pdf-summarizer.git
cd vi-pdf-summarizer

python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Chạy Unit Test xác nhận môi trường (CPU, < 2 giây)
```bash
python tests/test_core.py
```

### Bước 3: Cấu hình trọng số LoRA đã huấn luyện (`qwen2.5_7b_grpo_lora`)
Trọng số LoRA (`adapter_model.safetensors`, ~308 MB) đã được phát hành công khai trên Hugging Face Hub tại **[`KietNguyen-92/vi-pdf-summarizer-qwen25-7b-grpo`](https://huggingface.co/KietNguyen-92/vi-pdf-summarizer-qwen25-7b-grpo)** và **cấu hình sẵn mặc định** trong `.env.example` cũng như `src/config.py`:

```bash
cp .env.example .env
```
Tệp `.env` đã trỏ sẵn tới repo công khai (không cần `HF_TOKEN`):
```env
ADAPTER_PATH=KietNguyen-92/vi-pdf-summarizer-qwen25-7b-grpo
```
*(Nếu muốn dùng trọng số tải sẵn offline, chỉ cần đổi `ADAPTER_PATH=./checkpoints/qwen2.5_7b_grpo_lora`.)*

### Bước 4: Khởi chạy FastAPI Demo Server
```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000
```
Mở tài liệu Swagger tương tác tại `http://localhost:8000/docs`.

#### Các Endpoint API có sẵn
| Method | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/health` | Kiểm tra trạng thái server, GPU, VRAM và đường dẫn mô hình đang nạp |
| `POST` | `/api/v1/summarize` | Tóm tắt tệp tải lên (`.pdf`, `.png`, `.jpg`, `.webp`) qua `multipart/form-data` |
| `POST` | `/api/v1/summarize-text` | Tóm tắt trực tiếp văn bản/Markdown tiếng Việt qua JSON |

#### Ví dụ gọi API bằng `curl`
```bash
# 1. Tóm tắt tệp PDF hoặc ảnh chụp trang tài liệu
curl -X POST "http://localhost:8000/api/v1/summarize" \
  -F "file=@sample_document.pdf" \
  -F "style=structured" \
  -F "auto_crop=true" \
  -F "use_reranking=true"

# 2. Tóm tắt nhanh văn bản thuần
curl -X POST "http://localhost:8000/api/v1/summarize-text" \
  -H "Content-Type: application/json" \
  -d '{"text": "Nội dung văn bản tiếng Việt...", "style": "news_short", "use_reranking": true}'
```

#### Ví dụ JSON phản hồi
```json
{
  "summary": "Báo cáo \"Việt Nam 2045\" tập trung vào việc xây dựng thể chế cho tương lai thu nhập cao...",
  "style": "structured",
  "mode": "single_pass",
  "num_pages": 5,
  "routes": ["vlm_ocr", "blank_skipped", "vlm_ocr", "digital_fast", "vlm_ocr"],
  "faithfulness_score": 1.0,
  "verified_numbers": true,
  "verified_entities": true,
  "unverified_numbers": [],
  "unverified_entities": [],
  "copy_4gram_ratio": 0.288,
  "rerank_candidates_checked": 4,
  "retries_used": 0,
  "elapsed_sec": 12.4
}
```

> **Mẹo tăng tốc cho Demo trên GPU 16 GB (T4):** Truyền `use_reranking=false` để giảm từ 4 ứng viên xuống 1 ứng viên (nhanh hơn ~3×) mà vẫn giữ nguyên Guardrail kiểm chứng số liệu & tự động sinh lại khi có lỗi.

---

## 6. Sử dụng qua dòng lệnh (CLI) & Tái lập huấn luyện

### Chạy suy luận trực tiếp bằng CLI
```bash
# Tóm tắt PDF nhiều trang (tự động nạp KietNguyen-92/vi-pdf-summarizer-qwen25-7b-grpo từ Hugging Face)
python cli.py --mode infer --pdf path/to/report.pdf --style structured

# Tóm tắt ảnh chụp điện thoại (tự động cắt nền & nắn thẳng trang giấy)
python cli.py --mode infer --pdf path/to/photo.png --style structured
```

### Tái lập toàn bộ quá trình huấn luyện (A100 40GB)
Cài đặt thêm thư viện huấn luyện (`pip install -r requirements-train.txt`) hoặc chạy trực tiếp notebook [notebooks/colab_training_pipeline.ipynb](notebooks/colab_training_pipeline.ipynb) trên Google Colab A100:

```bash
python cli.py --mode selftest     # Kiểm tra đơn vị trên CPU
python cli.py --mode prep_raw     # GĐ 0: Tách 30.000 trang PDF đơn lẻ từ FinePDFs-Edu (0% rò rỉ URL)
python cli.py --mode distill      # GĐ 1: Chưng cất 25.000 mẫu bằng Teacher Qwen2.5-32B-Instruct-AWQ (vLLM)
python cli.py --mode filter       # GĐ 2: Lọc cứng 2 lớp + EViSE chọn Top 20.000 mẫu vàng
python cli.py --mode sft          # GĐ 3: BF16 LoRA SFT (r=32, alpha=64, 80.74M tham số, 2 epoch)
python cli.py --mode grpo         # GĐ 4: Online GRPO 4 cổng thưởng (600 bước, G=4, beta_KL=0.04)
python cli.py --mode eval         # Đánh giá 3 giai đoạn trên 200 trang PDF kiểm thử độc lập
```

---

## 7. Nhóm thực hiện, Ghi nhận & Giấy phép

### Thành viên nhóm (ĐHBK Hà Nội — SOICT)
| Họ và tên | MSSV |
|---|---|
| Nguyễn Trần Tuấn Kiệt | `202416257` |
| Nguyễn Trung Kiên | `202416250` |
| Nguyễn Văn Long | `20235144` |

### Ghi nhận & Giấy phép
- **Mô hình nền & OCR:** `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-32B-Instruct-AWQ`, `Qwen/Qwen2.5-VL-3B-Instruct` (Qwen Team).
- **Nguồn ngữ liệu PDF:** `HuggingFaceFW/finepdfs-edu` (`vie_Latn`).
- **Bộ chấm ngữ nghĩa đa tiêu chí:** `phuongntc/Multi_EvalSumViet2` (EViSE, IEEE Access 2026).
- **Giấy phép mã nguồn:** Phát hành theo giấy phép [MIT License](LICENSE).
