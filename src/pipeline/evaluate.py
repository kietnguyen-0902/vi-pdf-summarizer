import gc
import json
import os
import time
from typing import Dict, List, Optional

from datasets import load_dataset, load_from_disk
from rouge_score import rouge_scorer
import torch
from tqdm.auto import tqdm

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
)


def evaluate_predictions(
    documents: List[str],
    references: List[str],
    predictions: List[str],
    cfg: Optional[PipelineConfigV2] = None,
    use_evise: bool = True,
) -> Dict[str, float]:
    """Compute TRIPLE ROUGE metrics + Factuality + EViSE:
    1. Vi-ROUGE (Vietnamese Unicode Syllable Tokenizer - strict accented match)
    2. ROUGE-1.5.5 (PerlRouge155AsciiTokenizer - apples-to-apples with BARTpho/ViT5 leaderboard)
    3. Default ASCII ROUGE (google-research rouge_score default with Porter stemmer)
    4. Factuality Score % (ported from user's BARTpho notebook), Num Verified %, Entity Verified %
    5. Copy 4-gram % & Official EViSE (Faithfulness, Coherence, Relevance)
    """
    cfg = cfg or get_default_config()

    vi_scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=False,
        tokenizer=VietnameseSyllableTokenizer(),
    )
    r155_scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=False,
        tokenizer=PerlRouge155AsciiTokenizer(),
    )
    default_scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True,
    )

    vi_r1, vi_r2, vi_rl = [], [], []
    r155_r1, r155_r2, r155_rl = [], [], []
    def_r1, def_r2, def_rl = [], [], []
    fact_list, copy_list, num_ok_list, ent_ok_list = [], [], [], []

    for doc, ref, pred in zip(documents, references, predictions):
        ref_clean = clean_vi_output(ref)
        pred_clean = clean_vi_output(pred)
        doc_clean = clean_vi_output(doc)

        sc_vi = vi_scorer.score(ref_clean, pred_clean)
        vi_r1.append(sc_vi["rouge1"].fmeasure)
        vi_r2.append(sc_vi["rouge2"].fmeasure)
        vi_rl.append(sc_vi["rougeL"].fmeasure)

        sc_155 = r155_scorer.score(ref_clean, pred_clean)
        r155_r1.append(sc_155["rouge1"].fmeasure)
        r155_r2.append(sc_155["rouge2"].fmeasure)
        r155_rl.append(sc_155["rougeL"].fmeasure)

        sc_def = default_scorer.score(ref_clean, pred_clean)
        def_r1.append(sc_def["rouge1"].fmeasure)
        def_r2.append(sc_def["rouge2"].fmeasure)
        def_rl.append(sc_def["rougeL"].fmeasure)

        fact_list.append(compute_faithfulness_score(pred_clean, doc_clean))
        copy_list.append(compute_ngram_copy_ratio(doc_clean, pred_clean, n=4))
        num_ok_list.append(1.0 if len(find_unverified_numbers(doc_clean, pred_clean)) == 0 else 0.0)
        ent_ok_list.append(1.0 if len(find_unverified_entities(doc_clean, pred_clean)) == 0 else 0.0)

    n = max(1, len(predictions))
    metrics = {
        "num_samples": float(len(predictions)),
        "rouge1_f1": round(100.0 * sum(vi_r1) / n, 2),
        "rouge2_f1": round(100.0 * sum(vi_r2) / n, 2),
        "rougeL_f1": round(100.0 * sum(vi_rl) / n, 2),
        "r155_rouge1_f1": round(100.0 * sum(r155_r1) / n, 2),
        "r155_rouge2_f1": round(100.0 * sum(r155_r2) / n, 2),
        "r155_rougeL_f1": round(100.0 * sum(r155_rl) / n, 2),
        "default_rouge1_f1": round(100.0 * sum(def_r1) / n, 2),
        "default_rouge2_f1": round(100.0 * sum(def_r2) / n, 2),
        "default_rougeL_f1": round(100.0 * sum(def_rl) / n, 2),
        "factuality_score_pct": round(100.0 * sum(fact_list) / n, 2),
        "number_verified_pct": round(100.0 * sum(num_ok_list) / n, 2),
        "entity_verified_pct": round(100.0 * sum(ent_ok_list) / n, 2),
        "copy_4gram_pct": round(100.0 * sum(copy_list) / n, 2),
    }

    if use_evise:
        from src.pipeline.verifier_filter import EViSEScorer

        evise = EViSEScorer(cfg.verifier_model_name)
        pairs = list(zip(documents, predictions))
        scores_ev = evise.score_batch(pairs, batch_size=cfg.filter_evise_batch_size)
        evise.unload()
        metrics["evise_faithfulness"] = round(sum(s["F"] for s in scores_ev) / n, 4)
        metrics["evise_coherence"] = round(sum(s["C"] for s in scores_ev) / n, 4)
        metrics["evise_relevance"] = round(sum(s["R"] for s in scores_ev) / n, 4)

    return metrics


def rescore_saved_predictions(
    cfg: Optional[PipelineConfigV2] = None,
    tag: str = "grpo",
    use_evise: bool = False,
) -> Dict[str, float]:
    """CPU-only (0 Compute Units) Triple-ROUGE & Factuality rescoring from saved predictions JSONL."""
    cfg = cfg or get_default_config()
    preds_jsonl = cfg.resolve_file(os.path.join(cfg.metrics_dir, f"{tag}_predictions.jsonl"))
    if not os.path.isfile(preds_jsonl):
        raise FileNotFoundError(f"Saved predictions not found at {preds_jsonl}")

    with open(preds_jsonl, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    docs = [r.get("document", "") for r in rows]
    refs = [r["reference"] for r in rows]
    preds = [r["prediction"] for r in rows]

    metrics = evaluate_predictions(docs, refs, preds, cfg=cfg, use_evise=use_evise)
    metrics["tag"] = tag
    out_path = cfg.resolve_file(os.path.join(cfg.metrics_dir, f"{tag}_rescore.json"))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n[CPU RESCORE — {tag.upper()}] -> {out_path}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def run_evaluation(
    cfg: Optional[PipelineConfigV2] = None,
    adapter_path: Optional[str] = None,
    max_samples: int = 200,
    tag: str = "grpo",
    benchmark: str = "pdf_test",  # "pdf_test" | "vietnews"
    use_reranking: bool = True,
    force: bool = False,
) -> Dict[str, float]:
    from src.summarizer_guardrail import VietnamesePDFSummarizerV2

    cfg = cfg or get_default_config()
    cfg.ensure_dirs()
    suffix = "" if benchmark == "pdf_test" else f"_{benchmark}"
    file_tag = f"{tag}{suffix}"
    out_path = cfg.resolve_file(os.path.join(cfg.metrics_dir, f"{file_tag}_eval.json"))
    preds_jsonl = cfg.resolve_file(os.path.join(cfg.metrics_dir, f"{file_tag}_predictions.jsonl"))
    samples_path = cfg.resolve_file(os.path.join(cfg.metrics_dir, f"{file_tag}_eval_samples.json"))

    if not force and os.path.isfile(out_path):
        print(f"[EVAL] Reusing existing evaluation at {out_path}.")
        with open(out_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return metrics

    t0 = time.time()
    eval_rows: List[Dict[str, str]] = []

    if benchmark == "vietnews":
        print("[EVAL] Loading nam194/vietnews test split for BARTpho/ViT5 leaderboard comparison...")
        vn = load_dataset("nam194/vietnews", split="test")
        for i in range(min(max_samples, len(vn))):
            art = normalize_vietnamese_text(vn[i]["article"], keep_underscores=False, strip_dateline=True)
            abs_t = normalize_vietnamese_text(vn[i]["abstract"], keep_underscores=False, strip_dateline=False)
            eval_rows.append(
                {"document": art, "summary": abs_t, "style": "news_short", "source": "nam194/vietnews"}
            )
    else:
        sft_data_dir = cfg.resolve_output_dir(cfg.sft_dataset_dir)
        ds_dict = load_from_disk(sft_data_dir)
        test_ds = ds_dict["test"].select(range(min(max_samples, len(ds_dict["test"]))))
        for row in test_ds:
            eval_rows.append(
                {
                    "document": row["document"],
                    "summary": row["summary"],
                    "style": row.get("style", "structured"),
                    "source": row.get("source", cfg.finepdfs_repo),
                }
            )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    summarizer = VietnamesePDFSummarizerV2(cfg=cfg, adapter_path=adapter_path)
    model_used = summarizer.model_path
    docs, refs, preds, all_records = [], [], [], []

    for i, row in enumerate(tqdm(eval_rows, desc=f"Evaluating {file_tag}")):
        res = summarizer.summarize(
            row["document"], style=row["style"], use_reranking=use_reranking
        )
        docs.append(row["document"])
        refs.append(row["summary"])
        preds.append(res.summary)
        all_records.append(
            {
                "idx": i,
                "style": row["style"],
                "source": row["source"],
                "document": row["document"],
                "reference": row["summary"],
                "prediction": res.summary,
                "faithfulness_score": res.faithfulness_score,
                "verified_numbers": res.verified_numbers,
                "verified_entities": res.verified_entities,
                "copy_4gram_ratio": round(res.copy_4gram_ratio, 4),
            }
        )

    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )
    del summarizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    with open(preds_jsonl, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(samples_path, "w", encoding="utf-8") as f:
        json.dump(all_records[:20], f, ensure_ascii=False, indent=2)

    metrics = evaluate_predictions(docs, refs, preds, cfg=cfg, use_evise=True)
    metrics["tag"] = file_tag
    metrics["benchmark"] = benchmark
    metrics["model_path"] = model_used
    metrics["reranking_enabled"] = use_reranking
    metrics["peak_vram_gb"] = round(peak_vram, 2)
    metrics["elapsed_sec"] = round(time.time() - t0, 1)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"\n[EVALUATION RESULTS — {file_tag.upper()}] -> {out_path}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


if __name__ == "__main__":
    run_evaluation()
