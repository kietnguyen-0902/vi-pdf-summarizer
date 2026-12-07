import gc
import json
import os
import time
from typing import Any, Dict, List, Optional, Set

import torch
from tqdm.auto import tqdm

from src.config import PipelineConfigV2, get_default_config
from src.text_utils import clean_vi_output, format_chat_messages


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.isfile(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_done_ids(path: str) -> Set[str]:
    done: Set[str] = set()
    if not os.path.isfile(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("id") and rec.get("summary"):
                    done.add(rec["id"])
            except json.JSONDecodeError:
                continue
    return done


def _detect_quantization(model_name: str) -> Optional[str]:
    low = (model_name or "").lower()
    if "awq" in low:
        return "awq_marlin"
    if "gptq" in low:
        return "gptq_marlin"
    return None


def _build_teacher_llm(model_name: str, cfg: PipelineConfigV2):
    """Initialize vLLM engine optimized for A100 40GB (AWQ/GPTQ Marlin 4-bit kernels)."""
    from vllm import LLM

    quant = _detect_quantization(model_name)
    base_kwargs = {
        "model": model_name,
        "dtype": "float16",  # Marlin AWQ/GPTQ kernels require float16 on Ampere A100
        "max_model_len": cfg.teacher_max_model_len,
        "gpu_memory_utilization": cfg.teacher_gpu_mem_util,
        "trust_remote_code": True,
        "enforce_eager": False,
    }
    if quant:
        base_kwargs["quantization"] = quant

    try:
        print(f"[TEACHER] Launching vLLM with {model_name} (quant={quant}, max_len={cfg.teacher_max_model_len})...")
        return LLM(**base_kwargs)
    except Exception as e:
        if quant and "marlin" in quant:
            fallback_quant = "awq" if "awq" in quant else "gptq"
            print(f"[WARN][TEACHER] {quant} unavailable ({e}); retrying with quantization='{fallback_quant}'...")
            base_kwargs["quantization"] = fallback_quant
            return LLM(**base_kwargs)
        # Fallback to auto quantization detection
        print(f"[WARN][TEACHER] Retrying vLLM with auto quantization ({e})...")
        base_kwargs.pop("quantization", None)
        return LLM(**base_kwargs)


def _format_teacher_prompts(tokenizer, records: List[Dict[str, Any]]) -> List[str]:
    prompts: List[str] = []
    for rec in records:
        doc = rec["document"]
        messages = [
            {"role": "system", "content": rec["system"]},
            {
                "role": "user",
                "content": (
                    "Hãy tóm tắt chính xác trang tài liệu PDF sau (chỉ sử dụng thông tin có mặt trong trang, "
                    "bảo toàn tuyệt đối mọi số liệu và tên riêng):\n\n"
                    f"{doc}"
                ),
            },
        ]
        prompts.append(
            format_chat_messages(
                tokenizer,
                messages,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    return prompts


def _distill_split(
    llm,
    tokenizer,
    sampling_params,
    raw_records: List[Dict[str, Any]],
    out_path: str,
    cfg: PipelineConfigV2,
    tag: str,
) -> Dict[str, Any]:
    done_ids = _load_done_ids(out_path)
    pending = [r for r in raw_records if r["id"] not in done_ids]

    print(
        f"[TEACHER][{tag}] Total={len(raw_records):,} | Already labeled={len(done_ids):,} "
        f"| Pending={len(pending):,} -> {out_path}"
    )
    if not pending:
        return {"tag": tag, "total": len(raw_records), "newly_labeled": 0, "elapsed_sec": 0.0}

    t0 = time.time()
    newly_labeled = 0
    chunk_sz = max(16, cfg.teacher_chunk_size)

    pbar = tqdm(total=len(pending), desc=f"Teacher labeling ({tag})")
    for start in range(0, len(pending), chunk_sz):
        chunk = pending[start : start + chunk_sz]
        prompts = _format_teacher_prompts(tokenizer, chunk)

        outputs = llm.generate(prompts, sampling_params, use_tqdm=False)

        with open(out_path, "a", encoding="utf-8") as f:
            for rec, out in zip(chunk, outputs):
                raw_gen = out.outputs[0].text if out.outputs else ""
                summary = clean_vi_output(raw_gen)
                if not summary:
                    continue
                labeled = dict(rec)
                labeled["summary"] = summary
                labeled["teacher_model"] = cfg.teacher_model_name
                f.write(json.dumps(labeled, ensure_ascii=False) + "\n")
                newly_labeled += 1

                if newly_labeled <= 3 and start == 0:
                    print(f"\n[TEACHER PREVIEW #{newly_labeled}] ({rec['style']} | {rec['extractor']})")
                    print(f"  DOC : {rec['document'][:220].replace(chr(10), ' ')}...")
                    print(f"  SUM : {summary[:350]}")

        pbar.update(len(chunk))
        elapsed = time.time() - t0
        rate = newly_labeled / max(elapsed, 1e-6)
        eta_min = (len(pending) - (start + len(chunk))) / max(rate, 1e-6) / 60.0
        pbar.set_postfix({"rate": f"{rate:.2f}/s", "ETA": f"{eta_min:.1f}m"})
    pbar.close()

    total_sec = time.time() - t0
    return {
        "tag": tag,
        "total": len(raw_records),
        "newly_labeled": newly_labeled,
        "samples_per_sec": round(newly_labeled / max(total_sec, 1e-6), 2),
        "elapsed_sec": round(total_sec, 1),
    }


def run_teacher_distillation(
    cfg: Optional[PipelineConfigV2] = None,
    teacher_model: Optional[str] = None,
    max_sft_samples: Optional[int] = None,
    max_test_ref_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Stage 1: Label raw single OCR PDF pages using Teacher Qwen3-32B-AWQ (or 30B-A3B) via vLLM.
    Auto-checkpoints every 250 samples to Google Drive so interrupted Colab runs resume seamlessly.
    Also labels `test_teacher_ref_samples` (default 300) independent PDF test pages for ROUGE evaluation.
    """
    from vllm import SamplingParams

    cfg = cfg or get_default_config()
    cfg.ensure_dirs()
    model_name = teacher_model or cfg.teacher_model_name
    cfg.teacher_model_name = model_name

    sft_raw_path = cfg.resolve_file(cfg.raw_sft_pages_file)
    test_raw_path = cfg.resolve_file(cfg.raw_test_pages_file)
    sft_out_path = cfg.resolve_file(cfg.teacher_labeled_file)
    test_out_path = cfg.resolve_file(cfg.test_labeled_file)

    sft_raw = _load_jsonl(sft_raw_path)
    test_raw = _load_jsonl(test_raw_path)
    if not sft_raw:
        raise FileNotFoundError(f"Raw SFT pages not found at {sft_raw_path}. Run Stage 0 (prep_raw) first.")

    if max_sft_samples is not None:
        sft_raw = sft_raw[:max_sft_samples]
    n_test_ref = cfg.test_teacher_ref_samples if max_test_ref_samples is None else max_test_ref_samples
    test_subset = test_raw[: min(n_test_ref, len(test_raw))]

    # Skip loading heavy 32B vLLM if everything is already completed
    sft_pending = len([r for r in sft_raw if r["id"] not in _load_done_ids(sft_out_path)])
    test_pending = len([r for r in test_subset if r["id"] not in _load_done_ids(test_out_path)])
    if sft_pending == 0 and test_pending == 0:
        print("[TEACHER] All SFT & Test reference samples are already labeled on Drive. Skipping vLLM load.")
        return {"skipped": True, "sft_total": len(sft_raw), "test_ref_total": len(test_subset)}

    llm = _build_teacher_llm(model_name, cfg)
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=cfg.teacher_temperature,
        top_p=cfg.teacher_top_p,
        max_tokens=cfg.teacher_max_new_tokens,
        repetition_penalty=1.05,
    )

    try:
        sft_stats = _distill_split(llm, tokenizer, sampling_params, sft_raw, sft_out_path, cfg, tag="sft_raw")
        test_stats = (
            _distill_split(llm, tokenizer, sampling_params, test_subset, test_out_path, cfg, tag="pdf_test_ref")
            if test_subset
            else {"tag": "pdf_test_ref", "total": 0, "newly_labeled": 0, "elapsed_sec": 0.0}
        )
    finally:
        # Cleanly free GPU VRAM before Stage 2 (EViSE) / Stage 3 (SFT)
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_stats = {
        "teacher_model": model_name,
        "sft": sft_stats,
        "test_ref": test_stats,
    }
    stats_file = cfg.resolve_file(os.path.join(cfg.metrics_dir, "teacher_distill_stats.json"))
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, ensure_ascii=False, indent=2)

    print(f"\n[OK][TEACHER] Distillation complete -> {stats_file}")
    print(json.dumps(summary_stats, ensure_ascii=False, indent=2))
    return summary_stats


if __name__ == "__main__":
    run_teacher_distillation()
