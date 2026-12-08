from dataclasses import dataclass, field
import os
from typing import List, Tuple


@dataclass
class PipelineConfigV2:
    """Centralized configuration for vi_pdf_summarizer_v2:
    FinePDFs-Edu (vie_Latn single OCR pages) -> Teacher Qwen3-32B-AWQ (25k raw -> 20k gold)
    -> Qwen3-8B BF16 LoRA SFT (2 epochs, label_smoothing=0.10)
    -> GRPO Online RL (Unsloth + vLLM, 4-gate reward: EViSE + Num + ProperNoun + AntiCopy/Len)
    -> Smart PDF Router + Qwen2.5-VL-3B OCR + Factuality-Guided Reranking.
    """

    # 1. Persistent Google Drive & Local Colab Paths (isolated from v1)
    project_dir: str = "/content/vi_pdf_summarizer_v2"
    drive_root: str = "/content/drive/MyDrive/vi_pdf_summarizer_v2_project"
    use_drive_storage: bool = True

    data_dir: str = "data"
    checkpoints_dir: str = "checkpoints"
    metrics_dir: str = "metrics"
    charts_dir: str = "charts"
    demo_dir: str = "inference_demo"

    # Sub-paths resolved under drive_root (if mounted) or project_dir
    raw_sft_pages_file: str = "data/raw_sft_pages.jsonl"
    raw_grpo_pages_file: str = "data/raw_grpo_pages.jsonl"
    raw_test_pages_file: str = "data/raw_test_pages.jsonl"
    teacher_labeled_file: str = "data/teacher_labeled_raw.jsonl"
    test_labeled_file: str = "data/pdf_test_labeled.jsonl"
    filter_audit_file: str = "data/filter_scored_all.jsonl"

    sft_dataset_dir: str = "data/sft_dataset_20k"
    grpo_dataset_dir: str = "data/grpo_dataset"
    sft_output_dir: str = "checkpoints/qwen2.5_7b_sft_lora"
    grpo_output_dir: str = "checkpoints/qwen2.5_7b_grpo_lora"

    # 2. Core Models
    teacher_model_name: str = "Qwen/Qwen2.5-32B-Instruct-AWQ"
    teacher_alt_fast_model: str = "Qwen/Qwen3-30B-A3B-GPTQ-Int4"
    base_model_name: str = "unsloth/Qwen2.5-7B-Instruct"
    hf_adapter_repo: str = "KietNguyen-92/vi-pdf-summarizer-qwen25-7b-grpo"
    verifier_model_name: str = "phuongntc/Multi_EvalSumViet2"

    # OCR Models (benchmarked on World Bank VN 2045 at 250 DPI)
    ocr_model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    ocr_fallback_models: List[str] = field(
        default_factory=lambda: [
            "VietAlphaLabs/SenOCR-Vi",
            "PaddlePaddle/PaddleOCR-VL-1.6",
        ]
    )

    # 3. Stage 0: Raw Single OCR PDF Pages (HuggingFaceFW/finepdfs-edu vie_Latn)
    finepdfs_repo: str = "HuggingFaceFW/finepdfs-edu"
    finepdfs_fallback_repo: str = "HuggingFaceFW/finepdfs"
    finepdfs_lang: str = "vie_Latn"
    preferred_extractors: Tuple[str, ...] = ("rolmOCR", "docling")
    raw_sft_pages: int = 25_000
    raw_grpo_pages: int = 3_000
    raw_test_pages: int = 2_000
    test_teacher_ref_samples: int = 300  # Teacher gold refs on 300 independent PDF test pages for ROUGE
    min_page_words: int = 180
    max_page_words: int = 1100
    max_pages_per_pdf_url: int = 3  # Diversity cap: avoid over-sampling one single book/PDF
    min_vi_diacritic_ratio: float = 0.08  # Ensures real Vietnamese prose (filters English/garbage OCR)
    min_alpha_ratio: float = 0.55  # Rejects pure numeric dumps / broken OCR tables
    structured_style_ratio: float = 0.75  # 75% structured PDF analysis, 25% concise news_short

    # 4. Stage 1: Teacher vLLM Distillation (A100 40GB)
    teacher_max_model_len: int = 3072
    teacher_gpu_mem_util: float = 0.90
    teacher_max_new_tokens: int = 320
    teacher_temperature: float = 0.25
    teacher_top_p: float = 0.90
    teacher_chunk_size: int = 250  # Flush checkpoint to Drive every 250 samples for safe resume

    # 5. Stage 2: 2-Layer Hard Filtering (25k raw -> 20k gold)
    gold_total_samples: int = 20_000
    gold_val_samples: int = 1_000
    filter_evise_batch_size: int = 64
    filter_min_faithfulness_score: float = 0.90
    filter_max_copy_4gram: float = 0.45
    filter_min_words_structured: int = 35
    filter_max_words_structured: int = 260
    filter_min_words_short: int = 15
    filter_max_words_short: int = 110

    # 6. Stage 3: SFT (Qwen3-8B BF16 LoRA on A100 40GB, 2 epochs + Early Stopping)
    max_seq_length: int = 2560
    load_in_4bit: bool = False  # BF16 on A100 40GB; auto-switches to 4-bit below 24GB VRAM
    auto_4bit_below_vram_gb: float = 24.0
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    sft_batch_size: int = 8
    sft_grad_accum: int = 4  # Effective batch size = 32
    sft_epochs: float = 2.0
    sft_max_steps: int = -1
    sft_learning_rate: float = 1e-4
    sft_label_smoothing: float = 0.10  # Ported from user's BARTpho notebook (anti-overconfidence)
    sft_warmup_ratio: float = 0.05
    sft_weight_decay: float = 0.01
    sft_max_grad_norm: float = 1.0
    sft_optim: str = "adamw_torch_fused"
    sft_logging_steps: int = 25
    sft_eval_steps: int = 150  # ~0.25 epoch on 19k train (BS=32 -> ~593 steps/epoch)
    sft_save_steps: int = 150
    sft_early_stop_patience: int = 3
    sft_probe_steps: int = 300

    # 7. Stage 4: GRPO Online RL (Unsloth on A100 40GB)
    # IMPORTANT (Unsloth #4149 fix): Keep grpo_batch_size == grpo_num_generations AND grpo_grad_accum == 1
    # so _unsloth_grpo_score_micro_batches & masked_batch_mean never mix mismatched sequence lengths.
    grpo_num_generations: int = 4  # Group size G=4 (1 PDF page x 4 completions per step)
    grpo_batch_size: int = 4  # Must equal num_generations to prevent Unsloth micro-batch shape mismatch
    grpo_grad_accum: int = 1  # Keep 1 (Unsloth #4149); use lower LR 3e-6 + max_steps=600 (~1.8h on A100)
    grpo_epochs: int = 1
    grpo_max_steps: int = 600  # 600 prompts x 4 = 2,400 online completions (~1.5-2h native, ~30m vLLM)
    grpo_learning_rate: float = 3e-6  # Low LR for smooth 1-prompt/step GRPO updates
    grpo_warmup_ratio: float = 0.08
    grpo_beta: float = 0.04  # KL penalty anchored to SFT reference policy
    grpo_max_prompt_length: int = 1600
    grpo_max_completion_length: int = 320
    grpo_vllm_gpu_util: float = 0.40  # Leaves room for training grads + EViSE (~1.2GB) on A100 40GB
    grpo_temperature: float = 0.80
    grpo_top_p: float = 0.92
    grpo_logging_steps: int = 10
    grpo_save_steps: int = 100

    # 4-Component GRPO Reward Weights (anti-hallucination + anti-copy + relevance balance)
    rew_evise_w_f: float = 0.50
    rew_evise_w_r: float = 0.30
    rew_evise_w_c: float = 0.20
    rew_weight_evise: float = 0.55
    rew_weight_num: float = 0.20
    rew_weight_entity: float = 0.15
    rew_weight_style_copy: float = 0.10
    rew_unverified_num_penalty: float = 0.45
    rew_unverified_ent_penalty: float = 0.25
    rew_copy_threshold: float = 0.40
    rew_copy_penalty: float = 0.30

    # 8. Stage 5: PDF Router, OCR & Factuality-Guided Reranking Inference
    min_digital_chars_per_page: int = 80
    pdf_render_dpi: int = 250
    ocr_max_new_tokens: int = 2048
    infer_max_context_tokens: int = 2200
    infer_max_new_tokens: int = 320
    infer_temperature: float = 0.15
    infer_repetition_penalty: float = 1.05
    enable_factuality_reranking: bool = True  # Ported from user's BARTpho notebook
    rerank_num_candidates: int = 4
    rerank_rank_weight: float = 0.65
    rerank_faith_weight: float = 0.35
    guardrail_max_retries: int = 2
    guardrail_retry_temperature: float = 0.0
    guardrail_max_copy_4gram: float = 0.45
    block_underscore_tokens: bool = True
    structured_lora_scale: float = 1.0
    news_short_lora_scale: float = 1.0

    # 9. Prompts (purpose-built for single OCR PDF pages in Vietnamese)
    system_prompt_structured: str = (
        "Bạn là chuyên gia tóm tắt tài liệu PDF tiếng Việt đã qua OCR. "
        "Hãy tóm tắt đầy đủ, mạch lạc nội dung trang tài liệu sau trong 3 đến 5 câu (hoặc gạch đầu dòng ngắn gọn). "
        "QUY TẮC BẮT BUỘC: "
        "(1) Bỏ qua các nhiễu OCR nhỏ (số trang, tiêu đề đầu/cuối trang, ngắt dòng lỗi); "
        "(2) Giữ chính xác tuyệt đối 100% mọi con số, đơn vị, mốc thời gian, tỷ lệ % và tên riêng/tổ chức xuất hiện trong trang gốc; "
        "(3) TUYỆT ĐỐI KHÔNG suy diễn hay bịa thêm bất kỳ số liệu, tên người, địa danh hay tổ chức nào không có trong trang gốc; "
        "(4) Diễn đạt tự nhiên, tránh sao chép nguyên văn câu dài."
    )
    system_prompt_news_short: str = (
        "Bạn là biên tập viên tóm tắt văn bản tiếng Việt chuyên nghiệp. "
        "Hãy tóm tắt cô đọng ý chính quan trọng nhất của trang tài liệu sau trong đúng 1 đến 2 câu ngắn gọn. "
        "QUY TẮC BẮT BUỘC: Giữ chính xác tuyệt đối mọi số liệu và tên riêng từ bản gốc; "
        "tuyệt đối không thêm thông tin ngoài văn bản; không sao chép nguyên văn."
    )

    seed: int = 42

    @property
    def storage_root(self) -> str:
        if self.use_drive_storage and os.path.isdir("/content/drive/MyDrive"):
            os.makedirs(self.drive_root, exist_ok=True)
            return self.drive_root
        os.makedirs(self.project_dir, exist_ok=True)
        return self.project_dir

    def resolve_output_dir(self, relative_or_abs: str) -> str:
        path = (
            relative_or_abs
            if os.path.isabs(relative_or_abs)
            else os.path.join(self.storage_root, relative_or_abs)
        )
        os.makedirs(path, exist_ok=True)
        return path

    def resolve_file(self, relative_or_abs: str) -> str:
        path = (
            relative_or_abs
            if os.path.isabs(relative_or_abs)
            else os.path.join(self.storage_root, relative_or_abs)
        )
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return path

    def ensure_dirs(self) -> None:
        for sub in (
            self.data_dir,
            self.checkpoints_dir,
            self.metrics_dir,
            self.charts_dir,
            self.demo_dir,
        ):
            self.resolve_output_dir(sub)


def get_default_config() -> PipelineConfigV2:
    return PipelineConfigV2()
