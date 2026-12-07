import argparse
import json
import os
import sys

from src.config import PipelineConfigV2, get_default_config
from src.text_utils import (
    PerlRouge155AsciiTokenizer,
    VietnameseSyllableTokenizer,
    clean_vi_output,
    compute_faithfulness_score,
    compute_ngram_copy_ratio,
    find_unverified_entities,
    find_unverified_numbers,
    normalize_vietnamese_text,
    sanitize_and_hybridize_tables,
)


def run_selftest() -> None:
    """Fast CPU-only unit test verifying Vietnamese normalization, numeric/proper-noun faithfulness,
    triple ROUGE tokenizers, hybrid table sanitization, and config integrity (~1 second).
    """
    print("[SELFTEST] Running v2 core unit tests...")

    # 1. Normalization & underscore cleanup
    raw = "<think>nháp</think>   Chính_phủ ban hành Nghị_định 123/2025 , tỷ lệ hòa bình đạt 12,5% ."
    cleaned = clean_vi_output(raw)
    assert "<think>" not in cleaned and "_" not in cleaned, f"Clean failed: {cleaned}"
    assert "hoà" in cleaned, f"TONE_NORM_MAP failed: {cleaned}"

    # 2. Numeric & Proper-Noun faithfulness (catching VietNews-style hallucinations!)
    src = (
        "Năm 2025, Tập đoàn FPT đạt doanh thu 62.800 tỷ đồng, tăng 18,5% so với năm 2024. "
        "Tổng giám đốc Nguyễn Văn Khoa cho biết mảng AI tại Hà Nội tăng trưởng mạnh."
    )
    good_sum = "Tập đoàn FPT đạt doanh thu 62.800 tỷ đồng trong năm 2025, tăng 18,5% so với 2024 với mảng AI tại Hà Nội tăng trưởng mạnh."
    bad_num_sum = "Tập đoàn FPT đạt doanh thu 99.000 tỷ đồng trong năm 2025, tăng 42%."
    bad_ent_sum = "Ngày 28/11, Tổng giám đốc Trần Minh Tuấn tại Bình Định báo cáo doanh thu 62.800 tỷ đồng."

    assert find_unverified_numbers(src, good_sum) == []
    assert find_unverified_entities(src, good_sum) == []
    assert compute_faithfulness_score(good_sum, src) >= 0.99

    assert len(find_unverified_numbers(src, bad_num_sum)) == 2
    assert compute_faithfulness_score(bad_num_sum, src) < 0.50

    unver_ents = find_unverified_entities(src, bad_ent_sum)
    assert len(unver_ents) >= 2, f"Expected proper-noun hallucinations caught, got: {unver_ents}"
    assert compute_faithfulness_score(bad_ent_sum, src) < 0.50

    # 3. Hybrid HTML/Markdown table sanitization
    simple_tbl = '<table><tr><th>Năm</th><th>GDP</th></tr><tr><td>2025</td><td>7,2%</td></tr></table>'
    merged_tbl = '<table class="cls"><tr><th colspan="2">Báo cáo</th></tr><tr><td>A</td><td>10</td></tr></table>'
    assert "| Năm | GDP |" in sanitize_and_hybridize_tables(simple_tbl)
    assert 'colspan="2"' in sanitize_and_hybridize_tables(merged_tbl)
    assert "class=" not in sanitize_and_hybridize_tables(merged_tbl)

    # 4. Dual/Triple ROUGE Tokenizers
    vi_toks = VietnameseSyllableTokenizer().tokenize("Tăng trưởng GDP đạt 7,2%.")
    r155_toks = PerlRouge155AsciiTokenizer().tokenize("Tăng trưởng GDP đạt 7,2%.")
    assert "tăng" in vi_toks and "trưởng" in vi_toks
    assert "gdp" in r155_toks

    # 5. Anti-copy detector
    assert compute_ngram_copy_ratio(src, src, n=4) == 1.0
    assert compute_ngram_copy_ratio(src, "Tóm tắt hoàn toàn diễn đạt lại.", n=4) == 0.0

    # 6. Config sanity
    cfg = get_default_config()
    assert cfg.raw_sft_pages == 25_000 and cfg.gold_total_samples == 20_000
    assert cfg.sft_epochs == 2.0 and cfg.sft_label_smoothing == 0.10
    print("[OK][SELFTEST] All v2 unit tests passed cleanly!")


def run_smoke_e2e(cfg: PipelineConfigV2, teacher_model: str = None) -> None:
    """Fast ~5-minute end-to-end verification on 30 raw pages across ALL stages:
    Stage 0 (prep 30 SFT + 16 GRPO + 10 Test) -> Stage 1 (Teacher 32B) -> Stage 2 (EViSE filter -> 24 gold)
    -> Stage 3 (SFT 10 steps) -> Stage 4 (GRPO 4 steps) -> Stage 6 (Eval 6 samples).
    Uses isolated `/smoke_test` paths so it NEVER pollutes full-run checkpoints/datasets!
    """
    from src.pipeline.data_finepdfs import prepare_raw_pdf_pages
    from src.pipeline.evaluate import run_evaluation
    from src.pipeline.teacher_distill import run_teacher_distillation
    from src.pipeline.train_grpo import run_grpo_training
    from src.pipeline.train_sft import run_sft_training
    from src.pipeline.verifier_filter import filter_and_build_gold_datasets

    smoke_cfg = get_default_config()
    smoke_cfg.drive_root = os.path.join(cfg.drive_root, "smoke_test")
    smoke_cfg.project_dir = os.path.join(cfg.project_dir, "smoke_test")
    if teacher_model:
        smoke_cfg.teacher_model_name = teacher_model
    smoke_cfg.teacher_chunk_size = 16
    smoke_cfg.sft_batch_size = 4
    smoke_cfg.sft_grad_accum = 2
    smoke_cfg.sft_max_steps = 10
    smoke_cfg.grpo_max_steps = 4
    smoke_cfg.ensure_dirs()

    print("\n================ [SMOKE TEST E2E — VERIFYING ALL 6 STAGES] ================")
    prepare_raw_pdf_pages(smoke_cfg, raw_sft_pages=30, raw_grpo_pages=16, raw_test_pages=10, force=True)
    run_teacher_distillation(smoke_cfg, max_sft_samples=30, max_test_ref_samples=10)
    filter_and_build_gold_datasets(smoke_cfg, gold_total=24, gold_val=4, force=True)
    run_sft_training(smoke_cfg, max_steps=10, force=True)
    run_grpo_training(smoke_cfg, max_steps=4, force=True)
    run_evaluation(
        smoke_cfg,
        adapter_path=smoke_cfg.resolve_output_dir(smoke_cfg.grpo_output_dir),
        max_samples=6,
        tag="smoke_grpo",
        use_reranking=True,
        force=True,
    )
    print("\n[OK][SMOKE TEST] ALL STAGES PASSED END-TO-END WITH ZERO ERRORS! Safe to run full 25k->20k pipeline.")


def run_pdf_inference(
    cfg: PipelineConfigV2,
    pdf_path: str,
    style: str = "structured",
    adapter_path: str = None,
    force_vlm_all: bool = False,
    use_reranking: bool = True,
    auto_crop: bool = True,
) -> None:
    from src.pdf_router_ocr import SmartPDFProcessor
    from src.summarizer_guardrail import VietnamesePDFSummarizerV2

    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"Input file not found: {pdf_path}")

    demo_dir = cfg.resolve_output_dir(cfg.demo_dir)
    processor = SmartPDFProcessor(cfg=cfg)
    low = pdf_path.lower()
    if low.endswith((".png", ".jpg", ".jpeg", ".webp")):
        print(f"[INFER] Running Auto-Crop ({auto_crop}) + VLM OCR on page image: {pdf_path}")
        cropped_preview = os.path.join(demo_dir, "cropped_input_preview.png")
        hybrid_md = processor.parse_image_file(
            pdf_path,
            auto_crop=auto_crop,
            save_cropped_path=cropped_preview if auto_crop else None,
        )
        num_pages = 1
        routes = ["vlm_ocr"]
    else:
        print(f"[INFER] Running Smart PDF Router + VLM OCR (auto_crop={auto_crop}) on: {pdf_path}")
        parsed = processor.parse_pdf(pdf_path, force_vlm_all=force_vlm_all, auto_crop=auto_crop)
        hybrid_md = parsed.hybrid_markdown
        num_pages = parsed.num_pages
        routes = [p.route for p in parsed.pages]
    processor.unload_ocr()

    summarizer = VietnamesePDFSummarizerV2(cfg=cfg, adapter_path=adapter_path)
    res = summarizer.summarize(hybrid_md, style=style, use_reranking=use_reranking)

    md_out = os.path.join(demo_dir, "parsed_ocr_output.md")
    json_out = os.path.join(demo_dir, "infer_result_v2.json")
    with open(md_out, "w", encoding="utf-8") as f:
        f.write(hybrid_md)

    payload = {
        "input_path": pdf_path,
        "num_pages": num_pages,
        "routes": routes,
        "style": style,
        "model_path": summarizer.model_path,
        "mode": res.mode,
        "summary": res.summary,
        "faithfulness_score": res.faithfulness_score,
        "verified_numbers": res.verified_numbers,
        "verified_entities": res.verified_entities,
        "unverified_numbers": res.unverified_numbers,
        "unverified_entities": res.unverified_entities,
        "copy_4gram_ratio": round(res.copy_4gram_ratio, 4),
        "rerank_candidates_checked": res.rerank_candidates_checked,
        "retries_used": res.retries_used,
    }
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n================ [INFERENCE RESULT V2] ================")
    print(f"File       : {pdf_path} ({num_pages} page(s), routes={routes})")
    print(f"Model      : {summarizer.model_path} | Rerank cands={res.rerank_candidates_checked} | Retries={res.retries_used}")
    print(
        f"Faithful   : {res.faithfulness_score*100:.1f}% | Nums OK={res.verified_numbers} {res.unverified_numbers} "
        f"| Ents OK={res.verified_entities} {res.unverified_entities[:5]} | Copy4={res.copy_4gram_ratio*100:.1f}%"
    )
    print("\n--- SUMMARY ---")
    print(res.summary)
    print(f"\n[SAVED] Parsed OCR -> {md_out} | Result JSON -> {json_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Vietnamese PDF Summarizer v2 (FinePDFs + Qwen3-32B + SFT 2ep + GRPO)")
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "selftest",
            "preview",
            "smoke",
            "prep_raw",
            "distill",
            "filter",
            "sft",
            "grpo",
            "eval",
            "rescore",
            "infer",
            "report",
            "full",
        ],
    )
    parser.add_argument("--teacher", type=str, default=None, help="Override Teacher model (e.g. Qwen/Qwen3-30B-A3B-GPTQ-Int4)")
    parser.add_argument("--raw_sft", type=int, default=None, help="Raw SFT pages count (default 25000)")
    parser.add_argument("--gold_total", type=int, default=None, help="Filtered gold samples count (default 20000)")
    parser.add_argument("--raw_grpo", type=int, default=None, help="Separate GRPO pages count (default 3000)")
    parser.add_argument("--max_steps", type=int, default=None, help="Optional max_steps override for SFT or GRPO")
    parser.add_argument("--max_eval_samples", type=int, default=200, help="Number of test samples to evaluate")
    parser.add_argument("--vietnews_bench", action="store_true", help="Also evaluate on nam194/vietnews test split (ROUGE-1.5.5)")
    parser.add_argument("--no_vllm_grpo", action="store_true", help="Disable vLLM colocate in GRPO (native fallback)")
    parser.add_argument("--no_rerank", action="store_true", help="Disable Factuality-Guided Best-of-N Reranking")
    parser.add_argument("--pdf", type=str, default=None, help="Path to PDF or page image for --mode infer")
    parser.add_argument("--style", type=str, default="structured", choices=["structured", "news_short"])
    parser.add_argument("--adapter", type=str, default=None, help="Adapter path or 'base' for infer/eval")
    parser.add_argument("--tag", type=str, default="grpo", help="Tag for eval/rescore")
    parser.add_argument("--force_vlm_all", action="store_true", help="Force VLM OCR on every PDF page")
    parser.add_argument("--no_autocrop", action="store_true", help="Disable automatic background cropping & deskew")
    parser.add_argument("--force", action="store_true", help="Force re-running cached stages")
    args = parser.parse_args()

    cfg = get_default_config()
    if args.teacher:
        cfg.teacher_model_name = args.teacher
    if args.raw_sft is not None:
        cfg.raw_sft_pages = args.raw_sft
    if args.gold_total is not None:
        cfg.gold_total_samples = args.gold_total
    if args.raw_grpo is not None:
        cfg.raw_grpo_pages = args.raw_grpo

    if args.mode == "selftest":
        run_selftest()
    elif args.mode == "preview":
        from src.pipeline.data_finepdfs import preview_finepdfs_pages

        preview_finepdfs_pages(cfg, num_pages=5)
    elif args.mode == "smoke":
        run_selftest()
        run_smoke_e2e(cfg, teacher_model=args.teacher)
    elif args.mode == "prep_raw":
        from src.pipeline.data_finepdfs import prepare_raw_pdf_pages

        prepare_raw_pdf_pages(cfg, force=args.force)
    elif args.mode == "distill":
        from src.pipeline.teacher_distill import run_teacher_distillation

        run_teacher_distillation(cfg, teacher_model=args.teacher)
    elif args.mode == "filter":
        from src.pipeline.verifier_filter import filter_and_build_gold_datasets

        filter_and_build_gold_datasets(cfg, force=args.force)
    elif args.mode == "sft":
        from src.pipeline.train_sft import run_sft_training

        run_sft_training(cfg, max_steps=args.max_steps, force=args.force)
    elif args.mode == "grpo":
        from src.pipeline.train_grpo import run_grpo_training

        run_grpo_training(
            cfg,
            max_steps=args.max_steps,
            force=args.force,
            enable_vllm=(not args.no_vllm_grpo),
        )
    elif args.mode == "eval":
        from src.pipeline.evaluate import run_evaluation

        use_rr = not args.no_rerank
        if args.adapter:
            run_evaluation(
                cfg,
                adapter_path=args.adapter,
                max_samples=args.max_eval_samples,
                tag=args.tag,
                benchmark="vietnews" if args.vietnews_bench else "pdf_test",
                use_reranking=use_rr,
                force=args.force,
            )
        else:
            # Evaluate all 3 stages: Base -> SFT -> SFT+GRPO on independent PDF Test set
            run_evaluation(cfg, adapter_path="base", max_samples=args.max_eval_samples, tag="baseline", use_reranking=use_rr, force=args.force)
            run_evaluation(cfg, adapter_path=cfg.resolve_output_dir(cfg.sft_output_dir), max_samples=args.max_eval_samples, tag="sft", use_reranking=use_rr, force=args.force)
            run_evaluation(cfg, adapter_path=cfg.resolve_output_dir(cfg.grpo_output_dir), max_samples=args.max_eval_samples, tag="grpo", use_reranking=use_rr, force=args.force)
            if args.vietnews_bench:
                run_evaluation(
                    cfg,
                    adapter_path=cfg.resolve_output_dir(cfg.grpo_output_dir),
                    max_samples=args.max_eval_samples,
                    tag="grpo",
                    benchmark="vietnews",
                    use_reranking=use_rr,
                    force=args.force,
                )
    elif args.mode == "rescore":
        from src.pipeline.evaluate import rescore_saved_predictions

        rescore_saved_predictions(cfg, tag=args.tag, use_evise=False)
    elif args.mode == "infer":
        if not args.pdf:
            print("[ERROR] Please pass --pdf /path/to/file.pdf (or page image .png/.jpg)")
            sys.exit(1)
        run_pdf_inference(
            cfg,
            pdf_path=args.pdf,
            style=args.style,
            adapter_path=args.adapter,
            force_vlm_all=args.force_vlm_all,
            use_reranking=(not args.no_rerank),
            auto_crop=(not args.no_autocrop),
        )
    elif args.mode == "report":
        from src.pipeline.visualize_and_report import generate_all_charts_and_report

        generate_all_charts_and_report(cfg)
    elif args.mode == "full":
        from src.pipeline.data_finepdfs import prepare_raw_pdf_pages
        from src.pipeline.evaluate import run_evaluation
        from src.pipeline.teacher_distill import run_teacher_distillation
        from src.pipeline.train_grpo import run_grpo_training
        from src.pipeline.train_sft import run_sft_training
        from src.pipeline.verifier_filter import filter_and_build_gold_datasets
        from src.pipeline.visualize_and_report import generate_all_charts_and_report

        run_selftest()
        prepare_raw_pdf_pages(cfg, force=args.force)
        run_teacher_distillation(cfg, teacher_model=args.teacher)
        filter_and_build_gold_datasets(cfg, force=args.force)
        run_sft_training(cfg, force=args.force)
        run_grpo_training(cfg, force=args.force, enable_vllm=(not args.no_vllm_grpo))
        run_evaluation(cfg, adapter_path="base", max_samples=args.max_eval_samples, tag="baseline", force=args.force)
        run_evaluation(cfg, adapter_path=cfg.resolve_output_dir(cfg.sft_output_dir), max_samples=args.max_eval_samples, tag="sft", force=args.force)
        run_evaluation(cfg, adapter_path=cfg.resolve_output_dir(cfg.grpo_output_dir), max_samples=args.max_eval_samples, tag="grpo", force=args.force)
        generate_all_charts_and_report(cfg)


if __name__ == "__main__":
    main()
