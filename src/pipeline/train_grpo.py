# CRITICAL: Import unsloth BEFORE transformers, trl, peft
from unsloth import FastLanguageModel, is_bfloat16_supported

import copy
import gc
import inspect
import json
import os
import time
from typing import Any, Dict, List, Optional

from datasets import load_from_disk
import torch
from trl import GRPOConfig, GRPOTrainer

from src.config import PipelineConfigV2, get_default_config
from src.text_utils import (
    clean_vi_output,
    compute_faithfulness_score,
    compute_ngram_copy_ratio,
    find_unverified_entities,
    find_unverified_numbers,
    format_chat_messages,
    word_count,
)
from src.pipeline.verifier_filter import EViSEScorer


def _extract_completion_texts(completions: List[Any]) -> List[str]:
    """Handle both standard string completions and conversational list-of-dict completions in TRL."""
    texts: List[str] = []
    for c in completions:
        if isinstance(c, str):
            texts.append(c)
        elif isinstance(c, list) and len(c) > 0 and isinstance(c[0], dict):
            texts.append(str(c[0].get("content", "")))
        elif isinstance(c, dict):
            texts.append(str(c.get("content", "")))
        else:
            texts.append(str(c))
    return texts


def _load_sft_weights_into_peft(model, sft_dir: str) -> int:
    """Load trained SFT LoRA weights directly into a fresh PEFT model attached to base Qwen3-8B.
    This lets GRPO start from pi_SFT with Unsloth vLLM `fast_inference=True` while saving a
    compact (~350MB) standalone LoRA adapter pointing cleanly to `unsloth/Qwen3-8B`.
    """
    from peft import set_peft_model_state_dict

    safetensors_path = os.path.join(sft_dir, "adapter_model.safetensors")
    bin_path = os.path.join(sft_dir, "adapter_model.bin")
    if os.path.isfile(safetensors_path):
        from safetensors.torch import load_file

        state_dict = load_file(safetensors_path, device="cpu")
    elif os.path.isfile(bin_path):
        state_dict = torch.load(bin_path, map_location="cpu")
    else:
        raise FileNotFoundError(
            f"No adapter_model.safetensors or adapter_model.bin found in '{sft_dir}'."
        )

    res = set_peft_model_state_dict(model, state_dict)
    unexpected = getattr(res, "unexpected_keys", [])
    print(
        f"[GRPO] Loaded {len(state_dict):,} SFT LoRA tensors into GRPO policy "
        f"(unexpected_keys={len(unexpected)})."
    )
    return len(state_dict)


def build_grpo_reward_functions(evise_scorer: EViSEScorer, cfg: PipelineConfigV2):
    """4-Component Modular Reward Suite for Online GRPO:
    1. `reward_evise_fcr`          : Official 3-head EViSE (0.50*F + 0.30*R + 0.20*C)
    2. `reward_numeric_faith`      : Strict Vietnamese numeric consistency (+0.35 clean, -0.45/err)
    3. `reward_entity_faith`       : Proper-noun + acronym faithfulness from user's BARTpho notebook
    4. `reward_anti_copy_style`    : Anti-4-gram copy, no underscores/<think>, and style-aware length
    """

    def reward_evise_fcr(prompts, completions, document=None, **kwargs) -> List[float]:
        raw_texts = _extract_completion_texts(completions)
        docs = document if document is not None else [""] * len(raw_texts)
        cleaned = [clean_vi_output(t) for t in raw_texts]
        pairs = list(zip(docs, cleaned))
        scores = evise_scorer.score_batch(pairs, batch_size=32, show_progress=False)
        out: List[float] = []
        for s, txt in zip(scores, cleaned):
            if word_count(txt) < 8:
                out.append(0.0)
                continue
            comp = (
                cfg.rew_evise_w_f * s["F"]
                + cfg.rew_evise_w_r * s["R"]
                + cfg.rew_evise_w_c * s["C"]
            )
            out.append(round(float(comp), 4))
        return out

    def reward_numeric_faith(prompts, completions, document=None, **kwargs) -> List[float]:
        raw_texts = _extract_completion_texts(completions)
        docs = document if document is not None else [""] * len(raw_texts)
        out: List[float] = []
        for doc, raw in zip(docs, raw_texts):
            txt = clean_vi_output(raw)
            if word_count(txt) < 8:
                out.append(-0.5)
                continue
            unver = find_unverified_numbers(doc, txt)
            if len(unver) == 0:
                out.append(1.0)
            else:
                pen = cfg.rew_unverified_num_penalty * min(len(unver), 3)
                out.append(round(max(-1.0, 0.25 - pen), 4))
        return out

    def reward_entity_faith(prompts, completions, document=None, **kwargs) -> List[float]:
        raw_texts = _extract_completion_texts(completions)
        docs = document if document is not None else [""] * len(raw_texts)
        out: List[float] = []
        for doc, raw in zip(docs, raw_texts):
            txt = clean_vi_output(raw)
            if word_count(txt) < 8:
                out.append(-0.5)
                continue
            faith = compute_faithfulness_score(txt, doc)
            unver_ents = find_unverified_entities(doc, txt)
            pen = cfg.rew_unverified_ent_penalty * min(len(unver_ents), 3)
            out.append(round(max(-1.0, faith - pen), 4))
        return out

    def reward_anti_copy_style(prompts, completions, document=None, style=None, **kwargs) -> List[float]:
        raw_texts = _extract_completion_texts(completions)
        docs = document if document is not None else [""] * len(raw_texts)
        styles = style if style is not None else ["structured"] * len(raw_texts)
        out: List[float] = []
        for doc, raw, st in zip(docs, raw_texts, styles):
            score = 1.0
            if "<think>" in raw.lower():
                score -= 0.40
            if "_" in raw:
                score -= 0.25

            txt = clean_vi_output(raw)
            wc = word_count(txt)
            c4 = compute_ngram_copy_ratio(doc, txt, n=4)
            if c4 > cfg.rew_copy_threshold:
                score -= cfg.rew_copy_penalty * min(2.0, (c4 - cfg.rew_copy_threshold) / 0.25 + 1.0)

            min_w = cfg.filter_min_words_structured if st == "structured" else cfg.filter_min_words_short
            max_w = cfg.filter_max_words_structured if st == "structured" else cfg.filter_max_words_short
            if wc < min_w:
                score -= 0.45
            elif wc > max_w:
                score -= 0.25

            out.append(round(max(-1.0, min(1.0, score)), 4))
        return out

    funcs = [
        reward_evise_fcr,
        reward_numeric_faith,
        reward_entity_faith,
        reward_anti_copy_style,
    ]
    weights = [
        cfg.rew_weight_evise,
        cfg.rew_weight_num,
        cfg.rew_weight_entity,
        cfg.rew_weight_style_copy,
    ]
    return funcs, weights


def _patch_unsloth_grpo_merge_bug() -> None:
    """Workaround for Unsloth 2026.11 compiled-cache bug in `_unsloth_grpo_score_micro_batches._merge`:
    When micro-batches have different trimmed sequence lengths (e.g. [4, 736] vs [4, 962]),
    Unsloth allocates `merged` using `parts[0].shape` instead of max sequence length across parts.
    This patches the cached file in-place (preserving exact indentation) and reloads the module.
    """
    import importlib
    import re
    import sys

    cache_file = os.path.join(os.getcwd(), "unsloth_compiled_cache", "UnslothGRPOTrainer.py")
    if not os.path.isfile(cache_file):
        return
    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            src = f.read()
        if "UNSLOTH_MERGE_LEN_PATCHED" in src:
            return
        pat = re.compile(r"^(?P<ws>[ \t]+)merged\[rows\] = part\s*$", flags=re.MULTILINE)
        if not pat.search(src):
            return

        def _repl(m: re.Match) -> str:
            ws = m.group("ws")
            return (
                f"{ws}# UNSLOTH_MERGE_LEN_PATCHED\n"
                f"{ws}if part.ndim >= 2 and part.shape[1] != merged.shape[1]:\n"
                f"{ws}    if part.shape[1] > merged.shape[1]:\n"
                f"{ws}        merged = torch.nn.functional.pad(merged, (0, part.shape[1] - merged.shape[1]))\n"
                f"{ws}    else:\n"
                f"{ws}        part = torch.nn.functional.pad(part, (0, merged.shape[1] - part.shape[1]))\n"
                f"{ws}merged[rows] = part"
            )

        patched, count = pat.subn(_repl, src)
        if count > 0:
            with open(cache_file, "w", encoding="utf-8") as f:
                f.write(patched)
            for mod_name in list(sys.modules.keys()):
                if "UnslothGRPOTrainer" in mod_name:
                    importlib.reload(sys.modules[mod_name])
            print(f"[GRPO] Applied runtime patch ({count} site) for UnslothGRPOTrainer `_merge` bug.")
    except Exception as e:
        print(f"[WARN][GRPO] Optional Unsloth cache patch skipped ({e}).")


def _build_grpo_config(
    cfg: PipelineConfigV2,
    output_dir: str,
    use_vllm: bool,
    reward_weights: List[float],
    is_smoke: bool = False,
) -> GRPOConfig:
    sig = inspect.signature(GRPOConfig.__init__).parameters
    use_bf16 = is_bfloat16_supported()

    # Enforce Unsloth-safe single-prompt generation batch (batch_size == num_generations, grad_accum == 1)
    safe_bs = cfg.grpo_num_generations
    safe_ga = 1

    kwargs = {
        "output_dir": output_dir,
        "per_device_train_batch_size": safe_bs,
        "gradient_accumulation_steps": safe_ga,
        "num_generations": cfg.grpo_num_generations,
        "num_train_epochs": cfg.grpo_epochs,
        "learning_rate": cfg.grpo_learning_rate,
        "warmup_ratio": cfg.grpo_warmup_ratio,
        "lr_scheduler_type": "cosine",
        "optim": "adamw_8bit",
        "weight_decay": 0.01,
        "max_grad_norm": 0.5,
        "beta": cfg.grpo_beta,
        "temperature": cfg.grpo_temperature,
        "top_p": cfg.grpo_top_p,
        "max_prompt_length": cfg.grpo_max_prompt_length,
        "max_completion_length": cfg.grpo_max_completion_length,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "logging_steps": 2 if is_smoke else cfg.grpo_logging_steps,
        "save_steps": 10 if is_smoke else cfg.grpo_save_steps,
        "save_total_limit": 2,
        "reward_weights": reward_weights,
        "seed": cfg.seed,
        "report_to": "none",
    }

    if "steps_per_generation" in sig:
        kwargs["steps_per_generation"] = 1
    if "generation_batch_size" in sig:
        kwargs["generation_batch_size"] = safe_bs
    if cfg.grpo_max_steps > 0:
        kwargs["max_steps"] = cfg.grpo_max_steps
    if "use_vllm" in sig:
        kwargs["use_vllm"] = use_vllm
    if use_vllm and "vllm_mode" in sig:
        kwargs["vllm_mode"] = "colocate"

    valid_kwargs = {k: v for k, v in kwargs.items() if k in sig}
    return GRPOConfig(**valid_kwargs)


def run_grpo_training(
    cfg: Optional[PipelineConfigV2] = None,
    max_steps: Optional[int] = None,
    force: bool = False,
    enable_vllm: bool = True,
) -> str:
    """Stage 4: Online GRPO RL starting directly from SFT LoRA checkpoint on separate PDF pages.
    Automatically tries Unsloth `fast_inference=True` (vLLM colocate) and falls back cleanly
    to native generation if vLLM colocate has a version conflict.
    """
    cfg = copy.deepcopy(cfg or get_default_config())
    cfg.ensure_dirs()
    if max_steps is not None:
        cfg.grpo_max_steps = max_steps

    is_smoke = cfg.grpo_max_steps > 0 and cfg.grpo_max_steps <= 25
    sft_dir = cfg.resolve_output_dir(cfg.sft_output_dir)
    grpo_out = cfg.resolve_output_dir(cfg.grpo_output_dir)
    grpo_data_dir = cfg.resolve_output_dir(cfg.grpo_dataset_dir)

    if not force and not is_smoke and os.path.isfile(os.path.join(grpo_out, "adapter_config.json")):
        print(f"[GRPO] Found completed GRPO adapter at {grpo_out}. Skipping re-training (pass force=True to redo).")
        return grpo_out

    if not os.path.isfile(os.path.join(sft_dir, "adapter_config.json")):
        raise FileNotFoundError(f"SFT adapter not found at '{sft_dir}'. Run Stage 3 (sft) first.")
    if not os.path.isdir(grpo_data_dir):
        raise FileNotFoundError(f"GRPO dataset not found at '{grpo_data_dir}'. Run Stage 2 (filter) first.")

    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    use_4bit = cfg.load_in_4bit or (torch.cuda.is_available() and vram_gb < cfg.auto_4bit_below_vram_gb)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    use_vllm_actual = enable_vllm

    # Load base model + attach PEFT + restore exact SFT LoRA weights
    model = None
    tokenizer = None
    if use_vllm_actual:
        try:
            print(
                f"[GRPO] Loading {cfg.base_model_name} with Unsloth fast_inference=True "
                f"(vLLM gpu_util={cfg.grpo_vllm_gpu_util}, 4bit={use_4bit})..."
            )
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=cfg.base_model_name,
                max_seq_length=cfg.max_seq_length,
                dtype=None,
                load_in_4bit=use_4bit,
                fast_inference=True,
                max_lora_rank=cfg.lora_r,
                gpu_memory_utilization=cfg.grpo_vllm_gpu_util,
            )
        except Exception as e:
            print(f"[WARN][GRPO] vLLM fast_inference init failed ({e}); falling back to native Unsloth generation.")
            use_vllm_actual = False
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if model is None:
        print(f"[GRPO] Loading {cfg.base_model_name} (fast_inference=False, 4bit={use_4bit})...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg.base_model_name,
            max_seq_length=cfg.max_seq_length,
            dtype=None,
            load_in_4bit=use_4bit,
        )

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        target_modules=cfg.lora_target_modules,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=cfg.seed,
    )
    _load_sft_weights_into_peft(model, sft_dir)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Format GRPO prompts while preserving `document` & `style` columns for reward functions
    raw_grpo_ds = load_from_disk(grpo_data_dir)
    if is_smoke:
        raw_grpo_ds = raw_grpo_ds.select(range(min(16, len(raw_grpo_ds))))

    def _build_prompt(row: Dict[str, Any]) -> Dict[str, Any]:
        msgs = [
            {"role": "system", "content": row["system"]},
            {
                "role": "user",
                "content": (
                    "Hãy tóm tắt chính xác trang tài liệu PDF sau "
                    "(chỉ sử dụng thông tin có mặt trong trang, bảo toàn tuyệt đối mọi số liệu và tên riêng):\n\n"
                    f"{row['document']}"
                ),
            },
        ]
        prompt_str = format_chat_messages(
            tokenizer, msgs, add_generation_prompt=True, enable_thinking=False
        )
        return {"prompt": prompt_str}

    grpo_ds = raw_grpo_ds.map(_build_prompt)

    # Load EViSE evaluator (~1.2 GB VRAM) for real-time online GRPO rewards
    evise_scorer = EViSEScorer(cfg.verifier_model_name)
    reward_funcs, reward_weights = build_grpo_reward_functions(evise_scorer, cfg)
    grpo_args = _build_grpo_config(
        cfg,
        output_dir=grpo_out,
        use_vllm=use_vllm_actual,
        reward_weights=reward_weights,
        is_smoke=is_smoke,
    )

    trainer_sig = inspect.signature(GRPOTrainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "reward_funcs": reward_funcs,
        "args": grpo_args,
        "train_dataset": grpo_ds,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    _patch_unsloth_grpo_merge_bug()
    trainer = GRPOTrainer(**trainer_kwargs)
    _patch_unsloth_grpo_merge_bug()

    # Auto-resume from latest GRPO checkpoint if interrupted mid-run
    resume_ckpt = None
    if not is_smoke and not force and os.path.isdir(grpo_out):
        ckpts = sorted(
            [d for d in os.listdir(grpo_out) if d.startswith("checkpoint-")],
            key=lambda x: int(x.split("-")[-1]) if x.split("-")[-1].isdigit() else -1,
        )
        if ckpts:
            resume_ckpt = os.path.join(grpo_out, ckpts[-1])
            print(f"[GRPO] Resuming from checkpoint: {resume_ckpt}")

    print(
        f"[GRPO] Starting Online GRPO on {len(grpo_ds):,} separate PDF pages "
        f"(G={cfg.grpo_num_generations}, bs={cfg.grpo_num_generations}, ga=1, "
        f"max_steps={cfg.grpo_max_steps}, vllm={use_vllm_actual}, lr={cfg.grpo_learning_rate}, beta={cfg.grpo_beta})..."
    )

    try:
        train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    finally:
        evise_scorer.unload()

    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )
    elapsed_sec = time.time() - t0

    print(f"[GRPO] Saving aligned GRPO LoRA adapter to {grpo_out}...")
    model.save_pretrained(grpo_out)
    tokenizer.save_pretrained(grpo_out)

    log_payload = {
        "status": "OK",
        "used_vllm": use_vllm_actual,
        "num_prompts": len(grpo_ds),
        "global_step": int(trainer.state.global_step),
        "train_loss": float(getattr(train_result, "training_loss", 0.0)),
        "peak_vram_gb": round(peak_vram, 2),
        "elapsed_sec": round(elapsed_sec, 1),
        "hyperparams": {
            "num_generations": cfg.grpo_num_generations,
            "learning_rate": cfg.grpo_learning_rate,
            "beta": cfg.grpo_beta,
            "batch_size": cfg.grpo_batch_size,
            "grad_accum": cfg.grpo_grad_accum,
            "reward_weights": reward_weights,
        },
        "log_history": list(trainer.state.log_history),
    }
    log_path = cfg.resolve_file(os.path.join(cfg.metrics_dir, "grpo_trainer_log.json"))
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_payload, f, ensure_ascii=False, indent=2)

    del trainer, model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[OK] Phase 2 GRPO Online RL complete in {elapsed_sec/60:.1f} min | "
        f"Peak VRAM={peak_vram:.2f} GB -> {grpo_out}"
    )
    return grpo_out


if __name__ == "__main__":
    run_grpo_training()
