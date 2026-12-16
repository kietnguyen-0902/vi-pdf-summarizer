from collections import Counter
from dataclasses import dataclass, field
import gc
import io
import re
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import numpy as np
from PIL import Image
import torch

try:
    import cv2
except ImportError:
    cv2 = None

from src.config import PipelineConfigV2, get_default_config
from src.text_utils import normalize_vietnamese_text, normalize_whitespace, sanitize_and_hybridize_tables

_PAGE_NUM_LINE_RE = re.compile(r"^\s*(?:trang|page)?\s*\d+(?:\s*/\s*\d+)?\s*$", re.IGNORECASE)
_TERMINAL_PUNCT = (".", "!", "?", ":", ";", "|", ">", "”", '"', ")")


def is_blank_page(pil_img: Image.Image) -> bool:
    """Detect blank or near-blank separator pages so VLM OCR never hallucinates fake text
    (e.g. blank separator pages in reports).
    """
    gray = np.array(pil_img.convert("L"))
    if gray.size == 0:
        return True
    ink_ratio = float((gray < 215).mean())
    std_val = float(gray.std())
    return ink_ratio < 0.002 and std_val < 5.0


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _perspective_crop_document_cv2(pil_img: Image.Image) -> Optional[Image.Image]:
    """CamScanner-style automatic paper detection & perspective deskew for phone photos on a desk.
    Returns None if no confident document quadrilateral is found (safe fallback to margin trim).
    """
    if cv2 is None:
        return None

    rgb = np.array(pil_img.convert("RGB"))
    orig_h, orig_w = rgb.shape[:2]
    if min(orig_h, orig_w) < 250:
        return None

    # Downscale for fast, stable contour detection
    scale = min(1.0, 1000.0 / float(max(orig_h, orig_w)))
    small_w = max(1, int(orig_w * scale))
    small_h = max(1, int(orig_h * scale))
    small = cv2.resize(rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    # Check whether outer border is noticeably darker/different than center (phone photo on desk)
    bw = max(6, int(min(small_h, small_w) * 0.03))
    border_pixels = np.concatenate(
        [
            gray[:bw, :].ravel(),
            gray[-bw:, :].ravel(),
            gray[:, :bw].ravel(),
            gray[:, -bw:].ravel(),
        ]
    )
    center_crop = gray[small_h // 4 : (3 * small_h) // 4, small_w // 4 : (3 * small_w) // 4]
    border_med = float(np.median(border_pixels))
    border_std = float(np.std(border_pixels))
    center_med = float(np.median(center_crop))

    # Safety guard: if outer border is already clean uniform white (screenshot / digital PDF),
    # do NOT run perspective quad warp (prevents accidentally cropping onto an inner bordered table/box).
    if border_med >= 220.0 and border_std < 20.0:
        return None

    candidate_masks = []
    # Mask 1: Bright paper sheet against darker desk background
    if center_med - border_med >= 18.0:
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)
        candidate_masks.append(otsu)

    # Mask 2: Canny edges + morphological close (works even on colored/patterned desks)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    kernel_e = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_e)
    candidate_masks.append(edges_closed)

    img_area = float(small_h * small_w)
    best_quad = None
    best_area = 0.0

    for mask in candidate_masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            area_ratio = area / img_area
            if area_ratio < 0.20 or area_ratio > 0.96:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                if area > best_area:
                    best_area = area
                    best_quad = approx.reshape(4, 2).astype("float32") / scale

    if best_quad is None:
        return None

    rect = _order_quad_points(best_quad)
    tl, tr, br, bl = rect
    width_a = float(np.linalg.norm(br - bl))
    width_b = float(np.linalg.norm(tr - tl))
    max_w = int(round(max(width_a, width_b)))

    height_a = float(np.linalg.norm(tr - br))
    height_b = float(np.linalg.norm(tl - bl))
    max_h = int(round(max(height_a, height_b)))

    if max_w < 250 or max_h < 250:
        return None
    aspect = max_w / float(max_h)
    if aspect < 0.35 or aspect > 2.8:
        return None

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype="float32",
    )
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(rgb, M, (max_w, max_h), flags=cv2.INTER_CUBIC)
    return Image.fromarray(warped)


def _trim_uniform_margins(pil_img: Image.Image, pad_px: int = 24) -> Optional[Image.Image]:
    """Safely trim excess white or uniform-color margins around document content (pure NumPy/PIL)."""
    gray = np.array(pil_img.convert("L"))
    h, w = gray.shape
    if min(h, w) < 120:
        return None

    bw = max(4, min(12, min(h, w) // 25))
    border_pixels = np.concatenate(
        [gray[:bw, :].ravel(), gray[-bw:, :].ravel(), gray[:, :bw].ravel(), gray[:, -bw:].ravel()]
    )
    border_med = float(np.median(border_pixels))
    border_std = float(np.std(border_pixels))

    if border_med >= 225.0 and border_std < 30.0:
        # Bright/white margins (screenshots, scans)
        fg_mask = gray < 230
    elif border_med <= 185.0 and border_std < 35.0:
        # Uniform dark/colored background (desk fallback when cv2 unavailable or irregular edge)
        fg_mask = gray > (border_med + 25.0)
    else:
        return None

    row_counts = fg_mask.sum(axis=1)
    col_counts = fg_mask.sum(axis=0)
    min_row_px = max(3, int(w * 0.005))
    min_col_px = max(3, int(h * 0.005))

    rows = np.where(row_counts >= min_row_px)[0]
    cols = np.where(col_counts >= min_col_px)[0]
    if len(rows) < 20 or len(cols) < 20:
        return None

    y0 = max(0, int(rows[0]) - pad_px)
    y1 = min(h, int(rows[-1]) + 1 + pad_px)
    x0 = max(0, int(cols[0]) - pad_px)
    x1 = min(w, int(cols[-1]) + 1 + pad_px)

    kept_ratio = ((y1 - y0) * (x1 - x0)) / float(h * w)
    if kept_ratio < 0.25 or kept_ratio > 0.95:
        return None
    return pil_img.crop((x0, y0, x1, y1))


def auto_crop_document_page(pil_img: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
    """Automatically remove excess desk background / tilt (via perspective warp)
    or excess white margins before VLM OCR. Never over-crops or destroys content.
    """
    orig_size = pil_img.size  # (W, H)
    method = "none"
    work = pil_img.convert("RGB")

    # Stage 1: Perspective quadrilateral crop for phone photos on dark/colored desk
    warped = _perspective_crop_document_cv2(work)
    if warped is not None:
        work = warped
        method = "perspective_deskew"

    # Stage 2: Trim remaining wide white/uniform margins around text
    trimmed = _trim_uniform_margins(work, pad_px=24)
    if trimmed is not None:
        work = trimmed
        method = f"{method}+margin_trim" if method != "none" else "margin_trim"

    info = {
        "method": method,
        "original_size": list(orig_size),
        "cropped_size": list(work.size),
    }
    return work, info


@dataclass
class PageResult:
    page_number: int
    route: str  # "digital_fast" | "vlm_ocr" | "digital_table_fallback"
    markdown: str
    has_tables: bool = False
    has_images: bool = False
    blocks_metadata: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ParsedDocument:
    pdf_path: str
    num_pages: int
    hybrid_markdown: str
    pages: List[PageResult]


def crop_paragraph_blocks(pil_img: Image.Image) -> List[Image.Image]:
    """Split a high-DPI (250 DPI) page image into horizontal paragraph crops using
    whitespace projection. Essential for element-level OCR models like VietAlphaLabs/SenOCR-Vi.
    """
    gray = np.array(pil_img.convert("L"))
    h, w = gray.shape
    ink_mask = gray < 220
    row_ink_ratio = ink_mask.mean(axis=1)
    is_text_row = (row_ink_ratio > 0.004) & (row_ink_ratio < 0.55)

    blocks = []
    in_seg, start, gap = False, 0, 0
    for y in range(h):
        if is_text_row[y]:
            if not in_seg:
                start = y
                in_seg = True
            gap = 0
        elif in_seg:
            gap += 1
            if gap > 22:
                end = y - gap
                if end - start >= 18:
                    blocks.append((start, end))
                in_seg = False
    if in_seg and (h - start >= 18):
        blocks.append((start, h - 1))

    crops: List[Image.Image] = []
    for y0, y1 in blocks:
        sub_mask = ink_mask[y0 : y1 + 1, :]
        if sub_mask.mean() > 0.45:
            continue
        cols = np.where(sub_mask.any(axis=0))[0]
        if len(cols) < 20:
            continue
        x0 = max(0, int(cols[0]) - 24)
        x1 = min(w, int(cols[-1]) + 24)
        py0 = max(0, y0 - 12)
        py1 = min(h, y1 + 12)
        crops.append(pil_img.crop((x0, py0, x1, py1)))
    return crops or [pil_img]


class VLMDocumentParser:
    """Off-the-shelf VLM OCR wrapper supporting:
    - Qwen/Qwen2.5-VL-3B-Instruct (primary: 98.62% accuracy, 37.5s/page, full-page BF16/FP16)
    - VietAlphaLabs/SenOCR-Vi & PaddlePaddle/PaddleOCR-VL-1.6 (native Transformers 5.x loader
      with rope_parameters patch + automatic paragraph cropping: 98.12% accuracy)
    """

    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = 2048,
        fallback_models: Optional[List[str]] = None,
    ):
        self.model_name = model_name
        self.fallback_models = fallback_models or []
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.processor = None
        self.active_model_name: Optional[str] = None
        self.is_paddle_senocr_family: bool = False
        self.load_failed = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _is_senocr_or_paddle(name: str) -> bool:
        low = (name or "").lower()
        return "senocr" in low or "paddleocr-vl" in low

    def _lazy_load(self) -> bool:
        if self.model is not None:
            return True
        if self.load_failed:
            return False

        from transformers import AutoConfig, AutoModel, AutoProcessor

        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        loader_cls = AutoModel
        try:
            from transformers import AutoModelForImageTextToText

            loader_cls = AutoModelForImageTextToText
        except ImportError:
            try:
                from transformers import AutoModelForVision2Seq

                loader_cls = AutoModelForVision2Seq
            except ImportError:
                loader_cls = AutoModel

        candidates = [self.model_name] + [m for m in self.fallback_models if m != self.model_name]
        for cand in candidates:
            try:
                print(f"[OCR] Lazy-loading VLM parser: {cand}...")
                if self._is_senocr_or_paddle(cand):
                    cfg = AutoConfig.from_pretrained(cand)
                    cfg.tie_word_embeddings = False
                    cfg.use_cache = True
                    if getattr(cfg, "text_config", None) is not None:
                        cfg.text_config.use_cache = True
                    if (
                        getattr(cfg, "vision_config", None) is not None
                        and getattr(cfg.vision_config, "rope_parameters", None) is None
                    ):
                        cfg.vision_config.rope_parameters = {"rope_type": "axial", "rope_theta": 10000.0}
                    self.processor = AutoProcessor.from_pretrained(cand)
                    self.model = (
                        loader_cls.from_pretrained(
                            cand,
                            config=cfg,
                            dtype=torch.float32,
                            attn_implementation="sdpa",
                        )
                        .to(self.device)
                        .eval()
                    )
                    self.is_paddle_senocr_family = True
                else:
                    self.processor = AutoProcessor.from_pretrained(cand)
                    if self.device == "cuda":
                        self.model = loader_cls.from_pretrained(
                            cand,
                            dtype=dtype,
                            low_cpu_mem_usage=True,
                            device_map={"": 0},
                        ).eval()
                    else:
                        self.model = loader_cls.from_pretrained(
                            cand,
                            dtype=dtype,
                            low_cpu_mem_usage=True,
                        ).to(self.device).eval()
                    self.is_paddle_senocr_family = False

                self.active_model_name = cand
                print(f"[OCR] VLM parser loaded successfully: {cand}")
                return True
            except Exception as e:
                print(f"[WARN][OCR] Failed loading {cand}: {e}")
                self.model = None
                self.processor = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        self.load_failed = True
        print("[WARN][OCR] All VLM OCR models failed to load. Falling back to PyMuPDF extraction.")
        return False

    @torch.inference_mode()
    def _parse_single_crop_senocr(self, crop_img: Image.Image) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": crop_img},
                    {"type": "text", "text": "OCR:"},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=min(1024, self.max_new_tokens),
            do_sample=False,
        )
        return self.processor.decode(
            out_ids[0][inputs["input_ids"].shape[-1] :],
            skip_special_tokens=True,
        ).strip()

    @torch.inference_mode()
    def parse_image(self, pil_image: Image.Image) -> Optional[str]:
        if not self._lazy_load():
            return None

        if self.is_paddle_senocr_family:
            crops = crop_paragraph_blocks(pil_image)
            parts = [self._parse_single_crop_senocr(c) for c in crops]
            return normalize_vietnamese_text(
                "\n\n".join(p for p in parts if p), preserve_newlines=True
            )

        work_img = pil_image.copy()
        work_img.thumbnail((1500, 1500), Image.Resampling.LANCZOS)
        prompt = (
            "Chuyển đổi chính xác toàn bộ trang tài liệu tiếng Việt này sang Markdown. "
            "Giữ nguyên dấu thanh tiếng Việt và mọi con số. Biểu diễn bảng phức tạp có gộp ô bằng thẻ HTML <table>."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": work_img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        if hasattr(self.processor, "apply_chat_template"):
            text_prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[text_prompt], images=[work_img], return_tensors="pt"
            ).to(self.device)
        else:
            inputs = self.processor(text=prompt, images=work_img, return_tensors="pt").to(self.device)

        input_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        gen_ids = out_ids[:, input_len:] if input_len > 0 else out_ids
        decoded = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return normalize_vietnamese_text(decoded, preserve_newlines=True)

    def unload(self):
        if self.model is not None:
            del self.model
            del self.processor
            self.model = None
            self.processor = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class SmartPDFProcessor:
    """Smart PDF Router -> Off-the-shelf VLM OCR -> Hybrid Markdown+HTML Normalizer."""

    def __init__(self, cfg: Optional[PipelineConfigV2] = None, ocr_parser: Optional[VLMDocumentParser] = None):
        self.cfg = cfg or get_default_config()
        self.ocr_parser = ocr_parser or VLMDocumentParser(
            model_name=self.cfg.ocr_model_name,
            max_new_tokens=self.cfg.ocr_max_new_tokens,
            fallback_models=self.cfg.ocr_fallback_models,
        )

    @staticmethod
    def _is_multi_column(page: fitz.Page) -> bool:
        width = page.rect.width
        height = page.rect.height
        if width <= 0:
            return False
        left_blocks, right_blocks = [], []
        for b in page.get_text("blocks"):
            x0, y0, x1, y1, txt, _, btype = b
            if btype != 0 or len(txt.strip()) < 25:
                continue
            if y1 < height * 0.08 or y0 > height * 0.92:
                continue
            if x1 < width * 0.50:
                left_blocks.append((y0, y1))
            elif x0 > width * 0.50:
                right_blocks.append((y0, y1))
        overlaps = 0
        for ly0, ly1 in left_blocks:
            for ry0, ry1 in right_blocks:
                if min(ly1, ry1) - max(ly0, ry0) > 10:
                    overlaps += 1
                    break
        return overlaps >= 2

    @staticmethod
    def _extract_digital_with_tables(page: fitz.Page) -> str:
        parts = [normalize_whitespace(page.get_text("text"))]
        try:
            tabs = page.find_tables()
            if tabs and tabs.tables:
                for tab in tabs.tables:
                    md_t = tab.to_markdown()
                    if md_t and md_t.strip():
                        parts.append(md_t.strip())
        except Exception:
            pass
        return "\n\n".join(p for p in parts if p)

    def _should_use_vlm_ocr(self, page: fitz.Page) -> tuple:
        raw_text = page.get_text("text").strip()
        has_images = len(page.get_images(full=True)) > 0
        has_tables = False
        try:
            tabs = page.find_tables()
            has_tables = bool(tabs and len(tabs.tables) > 0)
        except Exception:
            has_tables = False
        is_scanned = len(raw_text) < self.cfg.min_digital_chars_per_page
        is_multi_col = self._is_multi_column(page)
        needs_vlm = is_scanned or is_multi_col or has_tables or has_images
        return needs_vlm, has_tables, has_images

    @staticmethod
    def _strip_repeated_headers_footers(page_texts: List[str]) -> List[str]:
        if len(page_texts) < 3:
            cleaned = []
            for txt in page_texts:
                lines = [ln for ln in txt.splitlines() if not _PAGE_NUM_LINE_RE.match(ln)]
                cleaned.append("\n".join(lines).strip())
            return cleaned

        first_lines, last_lines = Counter(), Counter()
        split_pages = [t.splitlines() for t in page_texts]
        for lines in split_pages:
            non_empty = [ln.strip() for ln in lines if ln.strip()]
            if non_empty:
                first_lines[re.sub(r"\d+", "#", non_empty[0])] += 1
                last_lines[re.sub(r"\d+", "#", non_empty[-1])] += 1

        threshold = max(2, int(len(page_texts) * 0.6))
        rep_headers = {k for k, v in first_lines.items() if v >= threshold}
        rep_footers = {k for k, v in last_lines.items() if v >= threshold}

        out = []
        for lines in split_pages:
            filtered = []
            non_empty_indices = [i for i, ln in enumerate(lines) if ln.strip()]
            first_idx = non_empty_indices[0] if non_empty_indices else -1
            last_idx = non_empty_indices[-1] if non_empty_indices else -1
            for i, ln in enumerate(lines):
                if _PAGE_NUM_LINE_RE.match(ln):
                    continue
                norm = re.sub(r"\d+", "#", ln.strip())
                if i == first_idx and norm in rep_headers:
                    continue
                if i == last_idx and norm in rep_footers:
                    continue
                filtered.append(ln)
            out.append("\n".join(filtered).strip())
        return out

    @staticmethod
    def _merge_pages_with_sentence_healing(page_texts: List[str]) -> str:
        if not page_texts:
            return ""
        merged = page_texts[0].strip()
        for nxt in page_texts[1:]:
            nxt = nxt.strip()
            if not nxt:
                continue
            if not merged:
                merged = nxt
                continue
            ends_open = not merged.endswith(_TERMINAL_PUNCT)
            starts_lower = nxt[0].islower()
            sep = " " if (ends_open and starts_lower) else "\n\n"
            merged = merged + sep + nxt
        return merged

    def parse_pdf(
        self,
        pdf_path: str,
        force_digital_only: bool = False,
        force_vlm_all: bool = False,
        auto_crop: bool = True,
    ) -> ParsedDocument:
        doc = fitz.open(pdf_path)
        page_results: List[PageResult] = []
        try:
            for idx, page in enumerate(doc):
                needs_vlm, has_tables, has_images = self._should_use_vlm_ocr(page)
                if force_digital_only:
                    needs_vlm = False
                elif force_vlm_all:
                    needs_vlm = True

                blocks_meta = [
                    {"bbox": [round(b[0], 1), round(b[1], 1), round(b[2], 1), round(b[3], 1)], "type": b[6]}
                    for b in page.get_text("blocks")
                ]

                if not needs_vlm:
                    md = normalize_vietnamese_text(page.get_text("text"), preserve_newlines=True)
                    route = "digital_fast"
                else:
                    pix = page.get_pixmap(dpi=self.cfg.pdf_render_dpi)
                    pil_img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                    if is_blank_page(pil_img):
                        print(f"[OCR] Page {idx + 1} detected as blank -> skipping VLM OCR.")
                        md = ""
                        route = "blank_skipped"
                    else:
                        if auto_crop:
                            pil_img, crop_info = auto_crop_document_page(pil_img)
                            if crop_info["method"] != "none":
                                print(
                                    f"[OCR][AUTO-CROP] Page {idx + 1}: {crop_info['method']} "
                                    f"{crop_info['original_size']} -> {crop_info['cropped_size']}"
                                )
                        try:
                            ocr_md = self.ocr_parser.parse_image(pil_img)
                        except Exception as e:
                            print(f"[WARN][OCR] Page {idx + 1} VLM parse failed ({e}); using PyMuPDF fallback.")
                            ocr_md = None
                        if ocr_md:
                            md = ocr_md
                            route = "vlm_ocr"
                        else:
                            md = self._extract_digital_with_tables(page)
                            route = "digital_table_fallback"

                page_results.append(
                    PageResult(
                        page_number=idx + 1,
                        route=route,
                        markdown=sanitize_and_hybridize_tables(md),
                        has_tables=has_tables,
                        has_images=has_images,
                        blocks_metadata=blocks_meta,
                    )
                )
        finally:
            num_pages = len(doc)
            doc.close()

        cleaned_pages = self._strip_repeated_headers_footers([p.markdown for p in page_results])
        merged_md = self._merge_pages_with_sentence_healing(cleaned_pages)
        hybrid_md = sanitize_and_hybridize_tables(merged_md)
        return ParsedDocument(
            pdf_path=pdf_path,
            num_pages=num_pages,
            hybrid_markdown=hybrid_md,
            pages=page_results,
        )

    def parse_image_file(
        self,
        image_path: str,
        auto_crop: bool = True,
        save_cropped_path: Optional[str] = None,
    ) -> str:
        """Directly OCR a single page screenshot or phone photo into clean Markdown,
        with automatic desk/margin cropping & perspective deskew enabled by default.
        """
        pil_img = Image.open(image_path).convert("RGB")
        if is_blank_page(pil_img):
            print(f"[OCR] Image '{image_path}' detected as blank -> skipping VLM OCR.")
            return ""
        if auto_crop:
            pil_img, crop_info = auto_crop_document_page(pil_img)
            print(
                f"[OCR][AUTO-CROP] method={crop_info['method']} | "
                f"{crop_info['original_size']} -> {crop_info['cropped_size']}"
            )
            if save_cropped_path:
                pil_img.save(save_cropped_path)
                print(f"[OCR][AUTO-CROP] Saved cropped preview -> {save_cropped_path}")
        md = self.ocr_parser.parse_image(pil_img) or ""
        return sanitize_and_hybridize_tables(md)

    def unload_ocr(self):
        self.ocr_parser.unload()
