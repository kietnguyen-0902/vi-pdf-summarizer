"""Production-ready FastAPI Backend for Vietnamese PDF & Document Image Summarizer.

Usage:
    1. Copy `.env.example` to `.env` and set `ADAPTER_PATH` (Hugging Face repo ID or local folder).
    2. Start server:
           uvicorn api.server:app --host 0.0.0.0 --port 8000
    3. Open interactive Swagger UI:
           http://localhost:8000/docs
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import gc
import os
from pathlib import Path
import tempfile
import time
from typing import List, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

load_dotenv()

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


class SummarizeResponse(BaseModel):
    summary: str = Field(..., description="Verified Vietnamese summary output.")
    style: Literal["structured", "news_short"] = Field(..., description="Requested summarization style.")
    mode: str = Field(..., description="'single_pass' or 'map_reduce'.")
    num_pages: int = Field(..., description="Number of input pages processed.")
    routes: List[str] = Field(
        default_factory=list,
        description="Per-page extraction routes ('digital_fast', 'vlm_ocr', 'blank_skipped', 'image_vlm_ocr').",
    )
    faithfulness_score: float = Field(..., description="Deterministic numeric & entity faithfulness score in [0, 1].")
    verified_numbers: bool = Field(..., description="True if 100% of numbers in summary appear in source.")
    verified_entities: bool = Field(..., description="True if proper nouns in summary match source.")
    unverified_numbers: List[str] = Field(default_factory=list)
    unverified_entities: List[str] = Field(default_factory=list)
    copy_4gram_ratio: float = Field(..., description="4-gram extractive overlap ratio in [0, 1].")
    rerank_candidates_checked: int = Field(..., description="Number of rerank candidates evaluated.")
    retries_used: int = Field(..., description="Guardrail deterministic retries triggered.")
    elapsed_sec: float = Field(..., description="Total end-to-end processing latency in seconds.")


class TextSummarizeRequest(BaseModel):
    text: str = Field(..., min_length=30, description="Raw Vietnamese text or Markdown to summarize.")
    style: Literal["structured", "news_short"] = Field(
        default="structured",
        description="'structured' (3-5 sentences) or 'news_short' (1-2 concise sentences).",
    )
    use_reranking: bool = Field(
        default=True,
        description="Enable Factuality-Guided Best-of-4 Reranking (set False for lower latency).",
    )


class HealthResponse(BaseModel):
    status: str
    gpu_available: bool
    gpu_name: str
    vram_total_gb: float
    model_path: str


class _EngineHolder:
    """Singleton container initialized once during FastAPI lifespan."""

    def __init__(self) -> None:
        self.summarizer = None
        self.router = None
        self.cfg = None
        self.gpu_lock = asyncio.Lock()
        self.vram_gb: float = 0.0

    def startup(self) -> None:
        import torch

        from src.config import get_default_config
        from src.pdf_router_ocr import SmartPDFProcessor
        from src.summarizer_guardrail import VietnamesePDFSummarizerV2

        self.cfg = get_default_config()
        ocr_env = os.getenv("OCR_MODEL_NAME", "").strip()
        if ocr_env:
            self.cfg.ocr_model_name = ocr_env

        if torch.cuda.is_available():
            self.vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)

        adapter_path = os.getenv("ADAPTER_PATH", "").strip() or None
        self.router = SmartPDFProcessor(cfg=self.cfg)
        self.summarizer = VietnamesePDFSummarizerV2(cfg=self.cfg, adapter_path=adapter_path)

    def shutdown(self) -> None:
        if self.router is not None:
            self.router.unload_ocr()
        self.summarizer = None
        self.router = None


engine = _EngineHolder()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.startup()
    try:
        yield
    finally:
        engine.shutdown()


app = FastAPI(
    title="Vietnamese PDF Summarizer API",
    description=(
        "End-to-end Vietnamese PDF & Document Image Summarization API powered by "
        "Smart PDF Router, Auto-Crop/Deskew, Qwen2.5-VL-3B OCR, and "
        "Qwen2.5-7B-Instruct (BF16 LoRA SFT + Online GRPO) with 3-Layer Factuality Guardrail."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=("*" not in cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    import torch

    gpu_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_ok else "CPU"
    model_path = engine.summarizer.model_path if engine.summarizer else "not_loaded"
    return HealthResponse(
        status="ok" if engine.summarizer is not None else "initializing",
        gpu_available=gpu_ok,
        gpu_name=gpu_name,
        vram_total_gb=engine.vram_gb,
        model_path=model_path,
    )


@app.post("/api/v1/summarize", response_model=SummarizeResponse, tags=["Summarization"])
async def summarize_document(
    file: UploadFile = File(..., description="Upload a .pdf file or page photo (.png, .jpg, .webp)."),
    style: Literal["structured", "news_short"] = Form(
        default="structured",
        description="'structured' (3-5 sentences) or 'news_short' (1-2 concise sentences).",
    ),
    auto_crop: bool = Form(
        default=True,
        description="Auto-crop dark desk background / white margins and perspective deskew.",
    ),
    use_reranking: bool = Form(
        default=True,
        description="Enable Factuality-Guided Best-of-4 Reranking (disable for faster response).",
    ),
    force_vlm_all: bool = Form(
        default=False,
        description="Force Qwen2.5-VL-3B OCR on every PDF page instead of Smart Router.",
    ),
) -> SummarizeResponse:
    if engine.summarizer is None or engine.router is None:
        raise HTTPException(status_code=503, detail="Model engine is not initialized.")

    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    t0 = time.time()
    tmp_path: Optional[str] = None
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        def _run_doc_pipeline():
            import torch

            try:
                if ext in IMAGE_EXTENSIONS:
                    extracted_md = engine.router.parse_image_file(tmp_path, auto_crop=auto_crop)
                    num_pages = 1
                    routes = ["image_vlm_ocr" if extracted_md.strip() else "blank_skipped"]
                else:
                    parsed = engine.router.parse_pdf(
                        tmp_path,
                        force_vlm_all=force_vlm_all,
                        auto_crop=auto_crop,
                    )
                    extracted_md = parsed.hybrid_markdown
                    num_pages = parsed.num_pages
                    routes = [p.route for p in parsed.pages]
            finally:
                # Free VLM OCR VRAM on <= 24GB GPUs (T4 16GB, L4 22GB) before LLM generation
                if engine.vram_gb < 26.0:
                    engine.router.unload_ocr()

            if not extracted_md.strip():
                raise HTTPException(
                    status_code=422,
                    detail="No readable Vietnamese text found (document appears blank or unreadable).",
                )

            try:
                res = engine.summarizer.summarize(
                    extracted_md,
                    style=style,
                    use_reranking=use_reranking,
                )
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return res, num_pages, routes

        async with engine.gpu_lock:
            res, num_pages, routes = await run_in_threadpool(_run_doc_pipeline)

        return SummarizeResponse(
            summary=res.summary,
            style=style,
            mode=res.mode,
            num_pages=num_pages,
            routes=routes,
            faithfulness_score=round(res.faithfulness_score, 4),
            verified_numbers=res.verified_numbers,
            verified_entities=res.verified_entities,
            unverified_numbers=res.unverified_numbers,
            unverified_entities=res.unverified_entities,
            copy_4gram_ratio=round(res.copy_4gram_ratio, 4),
            rerank_candidates_checked=res.rerank_candidates_checked,
            retries_used=res.retries_used,
            elapsed_sec=round(time.time() - t0, 2),
        )
    finally:
        if tmp_path and os.path.isfile(tmp_path):
            os.remove(tmp_path)


@app.post("/api/v1/summarize-text", response_model=SummarizeResponse, tags=["Summarization"])
async def summarize_raw_text(payload: TextSummarizeRequest) -> SummarizeResponse:
    if engine.summarizer is None:
        raise HTTPException(status_code=503, detail="Model engine is not initialized.")

    t0 = time.time()
    async with engine.gpu_lock:
        res = await run_in_threadpool(
            engine.summarizer.summarize,
            payload.text,
            style=payload.style,
            use_reranking=payload.use_reranking,
        )

    return SummarizeResponse(
        summary=res.summary,
        style=payload.style,
        mode=res.mode,
        num_pages=1,
        routes=["raw_text"],
        faithfulness_score=round(res.faithfulness_score, 4),
        verified_numbers=res.verified_numbers,
        verified_entities=res.verified_entities,
        unverified_numbers=res.unverified_numbers,
        unverified_entities=res.unverified_entities,
        copy_4gram_ratio=round(res.copy_4gram_ratio, 4),
        rerank_candidates_checked=res.rerank_candidates_checked,
        retries_used=res.retries_used,
        elapsed_sec=round(time.time() - t0, 2),
    )
