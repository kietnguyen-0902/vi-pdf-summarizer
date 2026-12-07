# CRITICAL: Import unsloth BEFORE transformers, trl, peft
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only

import copy
import gc
import inspect
import json
import math
import os
import shutil
import time
from typing import Any, Dict, List, Optional

from datasets import load_from_disk
import torch
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

from src.config import PipelineConfigV2, get_default_config
from src.text_utils import (
    clean_vi_output,
    compute_faithfulness_score,
    compute_ngram_copy_ratio,
    find_unverified_entities,
    find_unverified_numbers,
    format_chat_messages,
)


def _append_tuning_history(cfg: PipelineConfigV2, entry: Dict[str, Any]) -> None:
    path = cfg.resolve_file(os.path.join(cfg.metrics_dir, "tuning_history.json"))
    history = []
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = []
    history.append(entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


class SFTHealthCallback(TrainerCallback):
    """Real-time SFT monitor:
    - Halts immediately on NaN/Inf loss or repeated grad_norm explosion (>10.0)
    - Early stops when eval_loss stops improving for `patience` consecutive evaluations
    - Periodically probes validation PDF pages for numeric + proper-noun faithfulness & copy ratio
    """

    def __init__(
        self,
        patience: int = 3,
        probe_steps: int = 300,
        probe_samples: Optional[List[Dict[str, str]]] = None,
        tokenizer=None,
    ):
        self.patience = patience
        self.probe_steps = probe_steps
        self.probe_samples = probe_samples or []
        self.tokenizer = tokenizer

        self.stop_reason: Optional[str] = None
        self.high_grad_streak: int = 0
        self.best_eval_loss: float = float("inf")
        self.initial_eval_loss: Optional[float] = None
        self.no_improve_evals: int = 0
        self.probe_logs: List[Dict[str, Any]] = []
        self.last_probe_copy_avg: float = 0.0
        self.last_probe_faith_avg: float = 1.0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        loss = logs.get("loss")
        grad_norm = logs.get("grad_norm")

        if loss is not None and (math.isnan(loss) or math.isinf(loss) or loss > 20.0):
            self.stop_reason = f"DIVERGED: abnormal train loss={loss} at step {state.global_step}"
            print(f"\n[AUTO-STOP][SFT] {self.stop_reason}")
            control.should_training_stop = True
            return

        if grad_norm is not None:
            if math.isnan(grad_norm) or math.isinf(grad_norm):
                self.stop_reason = f"DIVERGED: NaN/Inf grad_norm at step {state.global_step}"
                print(f"\n[AUTO-STOP][SFT] {self.stop_reason}")
                control.should_training_stop = True
                return
            if grad_norm > 10.0:
                self.high_grad_streak += 1
                if self.high_grad_streak >= 3:
                    self.stop_reason = (
                        f"DIVERGED: grad_norm > 10.0 for 3 consecutive logs "
                        f"(last={grad_norm:.2f} at step {state.global_step})"
                    )
                    print(f"\n[AUTO-STOP][SFT] {self.stop_reason}")
                    control.should_training_stop = True
                    return
            else:
                self.high_grad_streak = 0

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        if not metrics or "eval_loss" not in metrics:
            return
        eval_loss = float(metrics["eval_loss"])
        if math.isnan(eval_loss) or math.isinf(eval_loss):
            self.stop_reason = f"DIVERGED: eval_loss={eval_loss} at step {state.global_step}"
            print(f"\n[AUTO-STOP][SFT] {self.stop_reason}")
            control.should_training_stop = True
            return

        if self.initial_eval_loss is None:
            self.initial_eval_loss = eval_loss

        if eval_loss < self.best_eval_loss - 1e-4:
            self.best_eval_loss = eval_loss
            self.no_improve_evals = 0
        else:
            self.no_improve_evals += 1
            print(
                f"[HEALTH][SFT] eval_loss did not improve ({eval_loss:.4f} vs best {self.best_eval_loss:.4f}, "
                f"streak={self.no_improve_evals}/{self.patience})"
            )

        if (
            model is not None
            and self.tokenizer is not None
            and self.probe_samples
            and state.global_step > 0
            and state.global_step % self.probe_steps == 0
        ):
            self._run_generation_probe(model, state.global_step)

        if self.no_improve_evals >= self.patience:
            rel_drop = (
                (self.initial_eval_loss - self.best_eval_loss) / max(self.initial_eval_loss, 1e-6)
                if self.initial_eval_loss
                else 0.0
            )
            if rel_drop >= 0.03 and self.last_probe_copy_avg <= 0.55:
                self.stop_reason = (
                    f"EARLY_STOP_GOOD: eval_loss converged at {self.best_eval_loss:.4f} "
                    f"(drop={rel_drop*100:.1f}% vs initial {self.initial_eval_loss:.4f})"
                )
            else:
                self.stop_reason = (
                    f"EARLY_STOP_OVERFIT: eval_loss stalled early "
                    f"(best={self.best_eval_loss:.4f}, drop={rel_drop*100:.1f}%)"
                )
            print(f"\n[AUTO-STOP][SFT] {self.stop_reason}")
            control.should_training_stop = True

    def _run_generation_probe(self, model, step: int) -> None:
        was_training = model.training
        try:
            FastLanguageModel.for_inference(model)
            copy_vals, faith_vals = [], []
            samples_out = []
            for row in self.probe_samples[:4]:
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
                prompt = format_chat_messages(
                    self.tokenizer, msgs, add_generation_prompt=True, enable_thinking=False
                )
                inputs = self.tokenizer(
                    prompt, return_tensors="pt", truncation=True, max_length=2000
                ).to(model.device)
                in_len = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=220,
                        do_sample=False,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                pred = clean_vi_output(self.tokenizer.decode(out[0][in_len:], skip_special_tokens=True))
                c4 = compute_ngram_copy_ratio(row["document"], pred, n=4)
                faith = compute_faithfulness_score(pred, row["document"])
                unver_n = find_unverified_numbers(row["document"], pred)
                unver_e = find_unverified_entities(row["document"], pred)
                copy_vals.append(c4)
                faith_vals.append(faith)
                samples_out.append(
                    {
                        "pred": pred[:300],
                        "copy_4gram": round(c4, 3),
                        "faithfulness": round(faith, 3),
                        "unverified_nums": unver_n,
                        "unverified_ents": unver_e[:5],
                    }
                )

            self.last_probe_copy_avg = sum(copy_vals) / max(1, len(copy_vals))
            self.last_probe_faith_avg = sum(faith_vals) / max(1, len(faith_vals))
            self.probe_logs.append(
                {
                    "step": step,
                    "copy_4gram_avg": round(self.last_probe_copy_avg, 4),
                    "faithfulness_avg": round(self.last_probe_faith_avg, 4),
                    "samples": samples_out,
                }
            )
            print(
                f"[PROBE][step={step}] faithfulness={self.last_probe_faith_avg*100:.1f}%, "
                f"copy_4gram={self.last_probe_copy_avg*100:.1f}%"
            )
        except Exception as e:
            print(f"[WARN][PROBE] Skipped generation probe at step {step}: {e}")
        finally:
            FastLanguageModel.for_training(model)
            if was_training:
                model.train()


def _build_sft_config(cfg: PipelineConfigV2, output_dir: str, is_smoke: bool = False) -> SFTConfig:
    sig = inspect.signature(SFTConfig.__init__).parameters
    use_bf16 = is_bfloat16_supported()

    eval_steps = 10 if is_smoke else cfg.sft_eval_steps
    save_steps = 10 if is_smoke else cfg.sft_save_steps

    kwargs = {
        "output_dir": output_dir,
        "per_device_train_batch_size": cfg.sft_batch_size,
        "per_device_eval_batch_size": max(2, min(4, cfg.sft_batch_size)),
        "gradient_accumulation_steps": cfg.sft_grad_accum,
        "num_train_epochs": cfg.sft_epochs,
        "learning_rate": cfg.sft_learning_rate,
        "warmup_ratio": cfg.sft_warmup_ratio,
        "lr_scheduler_type": "cosine",
        "optim": cfg.sft_optim,
        "weight_decay": cfg.sft_weight_decay,
        "max_grad_norm": cfg.sft_max_grad_norm,
        "label_smoothing_factor": cfg.sft_label_smoothing,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "tf32": True,
        "dataloader_num_workers": 2,
        "dataloader_pin_memory": True,
        "logging_steps": 5 if is_smoke else cfg.sft_logging_steps,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "group_by_length": True,
        "seed": cfg.seed,
        "report_to": "none",
    }

    if "eval_strategy" in sig:
        kwargs["eval_strategy"] = "steps"
        kwargs["eval_steps"] = eval_steps
    elif "evaluation_strategy" in sig:
        kwargs["evaluation_strategy"] = "steps"
        kwargs["eval_steps"] = eval_steps

    if cfg.sft_max_steps > 0:
        kwargs["max_steps"] = cfg.sft_max_steps

    if "dataset_text_field" in sig:
        kwargs["dataset_text_field"] = "text"
    # Keep packing=False when using Unsloth train_on_responses_only so completion-only masking is 100% exact
    if "packing" in sig:
        kwargs["packing"] = False
    if "max_length" in sig:
        kwargs["max_length"] = cfg.max_seq_length
    elif "max_seq_length" in sig:
        kwargs["max_seq_length"] = cfg.max_seq_length
    if "dataset_num_proc" in sig:
        kwargs["dataset_num_proc"] = 4

    valid_kwargs = {k: v for k, v in kwargs.items() if k in sig}
    return SFTConfig(**valid_kwargs)


def _detect_qwen3_response_delimiters(tokenizer) -> tuple:
    probe = format_chat_messages(
        tokenizer,
        [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "DOC"},
            {"role": "assistant", "content": "SUM"},
        ],
        add_generation_prompt=False,
        enable_thinking=False,
    )
    instruction_part = "<|im_start|>user\n"
    if "<|im_start|>assistant\n<think>\n\n</think>\n\n" in probe:
        response_part = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    else:
        response_part = "<|im_start|>assistant\n"
    return instruction_part, response_part


def _verify_loss_masking(trainer: SFTTrainer) -> float:
    dl = trainer.get_train_dataloader()
    batch = next(iter(dl))
    if "labels" not in batch:
        return -1.0
    labels = batch["labels"]
    total = labels.numel()
    active = int((labels != -100).sum().item())
    ratio = active / max(1, total)
    print(f"[SANITY][SFT] Active completion-only loss tokens: {active}/{total} ({ratio*100:.2f}%)")
    if active == 0:
        raise RuntimeError("Loss masking error: ALL labels are -100! Response delimiter mismatch.")
    return ratio


def _run_sft_single_attempt(
    cfg: PipelineConfigV2,
    output_dir: str,
    is_smoke: bool,
    resume_if_possible: bool = False,
) -> Dict[str, Any]:
    sft_data_dir = cfg.resolve_output_dir(cfg.sft_dataset_dir)
    if not os.path.isfile(os.path.join(sft_data_dir, "dataset_dict.json")):
        raise FileNotFoundError(
            f"Gold SFT dataset not found at '{sft_data_dir}'. Run Stage 2 (filter) first."
        )

    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    use_4bit = cfg.load_in_4bit or (torch.cuda.is_available() and vram_gb < cfg.auto_4bit_below_vram_gb)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    print(
        f"[SFT] Loading {cfg.base_model_name} (VRAM={vram_gb:.1f}GB, 4bit={use_4bit}, "
        f"r={cfg.lora_r}, alpha={cfg.lora_alpha}, epochs={cfg.sft_epochs}, "
        f"bs={cfg.sft_batch_size}x{cfg.sft_grad_accum}, lr={cfg.sft_learning_rate}, "
        f"label_smoothing={cfg.sft_label_smoothing})..."
    )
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

    ds_dict = load_from_disk(sft_data_dir)
    probe_samples = [dict(ds_dict["validation"][i]) for i in range(min(4, len(ds_dict["validation"])))]

    def _format_batch(batch: Dict[str, list]) -> Dict[str, list]:
        texts = []
        for sys_p, doc, summ in zip(batch["system"], batch["document"], batch["summary"]):
            messages = [
                {"role": "system", "content": sys_p},
                {
                    "role": "user",
                    "content": (
                        "Hãy tóm tắt chính xác trang tài liệu PDF sau "
                        "(chỉ sử dụng thông tin có mặt trong trang, bảo toàn tuyệt đối mọi số liệu và tên riêng):\n\n"
                        f"{doc}"
                    ),
                },
                {"role": "assistant", "content": summ},
            ]
            texts.append(
                format_chat_messages(
                    tokenizer, messages, add_generation_prompt=False, enable_thinking=False
                )
            )
        return {"text": texts}

    print("[SFT] Applying Qwen3 Non-Thinking chat template...")
    train_ds = ds_dict["train"].map(_format_batch, batched=True, num_proc=4)
    val_size = min(100 if is_smoke else 600, len(ds_dict["validation"]))
    val_ds = ds_dict["validation"].select(range(val_size)).map(_format_batch, batched=True, num_proc=2)

    sft_args = _build_sft_config(cfg, output_dir, is_smoke=is_smoke)
    health_cb = SFTHealthCallback(
        patience=cfg.sft_early_stop_patience,
        probe_steps=cfg.sft_probe_steps,
        probe_samples=probe_samples,
        tokenizer=tokenizer,
    )

    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "args": sft_args,
        "callbacks": [health_cb],
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    instr_part, resp_part = _detect_qwen3_response_delimiters(tokenizer)
    print(f"[SFT] Enabling completion-only loss masking (response_part={repr(resp_part)})")
    trainer = train_on_responses_only(
        trainer,
        instruction_part=instr_part,
        response_part=resp_part,
    )

    _verify_loss_masking(trainer)

    resume_ckpt = None
    if resume_if_possible and os.path.isdir(output_dir):
        ckpts = sorted(
            [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")],
            key=lambda x: int(x.split("-")[-1]) if x.split("-")[-1].isdigit() else -1,
        )
        if ckpts:
            resume_ckpt = os.path.join(output_dir, ckpts[-1])
            print(f"[SFT] Resuming from checkpoint: {resume_ckpt}")

    print(f"[SFT] Starting training on {len(train_ds):,} gold samples (val={len(val_ds):,})...")
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)

    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )
    elapsed_sec = time.time() - t0
    log_history = list(trainer.state.log_history)

    stop_reason = health_cb.stop_reason or "COMPLETED"
    needs_retry = stop_reason.startswith("DIVERGED") or stop_reason.startswith("EARLY_STOP_OVERFIT")

    if not needs_retry:
        print(f"[SFT] Saving best LoRA adapter to {output_dir}...")
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

    result = {
        "status": "RETRY_NEEDED" if needs_retry else "OK",
        "stop_reason": stop_reason,
        "train_loss": float(getattr(train_result, "training_loss", 0.0)),
        "best_eval_loss": float(health_cb.best_eval_loss)
        if math.isfinite(health_cb.best_eval_loss)
        else None,
        "initial_eval_loss": health_cb.initial_eval_loss,
        "global_step": int(trainer.state.global_step),
        "peak_vram_gb": round(peak_vram, 2),
        "elapsed_sec": round(elapsed_sec, 1),
        "log_history": log_history,
        "probe_logs": health_cb.probe_logs,
        "hyperparams": {
            "learning_rate": cfg.sft_learning_rate,
            "epochs": cfg.sft_epochs,
            "label_smoothing": cfg.sft_label_smoothing,
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "batch_size": cfg.sft_batch_size,
            "grad_accum": cfg.sft_grad_accum,
        },
    }

    del trainer, model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def run_sft_training(
    cfg: Optional[PipelineConfigV2] = None,
    max_steps: Optional[int] = None,
    resume_if_possible: bool = True,
    max_retries: int = 3,
    force: bool = False,
) -> str:
    """Stage 3: Run 2-epoch BF16 LoRA SFT on 20k gold PDF samples with auto-recovery."""
    cfg = copy.deepcopy(cfg or get_default_config())
    cfg.ensure_dirs()
    if max_steps is not None:
        cfg.sft_max_steps = max_steps

    is_smoke = cfg.sft_max_steps > 0 and cfg.sft_max_steps <= 100
    output_dir = cfg.resolve_output_dir(cfg.sft_output_dir)
    if not force and not is_smoke and os.path.isfile(os.path.join(output_dir, "adapter_config.json")):
        print(f"[SFT] Found completed SFT adapter at {output_dir}. Skipping re-training (pass force=True to redo).")
        return output_dir

    last_res: Dict[str, Any] = {}
    for attempt in range(1, max_retries + 1):
        print(f"\n==================== [SFT ATTEMPT {attempt}/{max_retries}] ====================")
        try:
            res = _run_sft_single_attempt(
                cfg,
                output_dir=output_dir,
                is_smoke=is_smoke,
                resume_if_possible=(resume_if_possible and attempt == 1),
            )
            last_res = res
            _append_tuning_history(
                cfg,
                {
                    "phase": "sft",
                    "attempt": attempt,
                    "status": res["status"],
                    "stop_reason": res["stop_reason"],
                    "best_eval_loss": res["best_eval_loss"],
                    "peak_vram_gb": res["peak_vram_gb"],
                    "elapsed_sec": res["elapsed_sec"],
                    "hyperparams": res["hyperparams"],
                },
            )
            if res["status"] == "OK":
                log_path = cfg.resolve_file(os.path.join(cfg.metrics_dir, "sft_trainer_log.json"))
                with open(log_path, "w", encoding="utf-8") as f:
                    json.dump(res, f, ensure_ascii=False, indent=2)
                print(
                    f"[OK] Phase 1 SFT complete in {res['elapsed_sec']/60:.1f} min | "
                    f"Peak VRAM={res['peak_vram_gb']} GB | Best eval_loss={res['best_eval_loss']}"
                )
                return output_dir

            if attempt < max_retries:
                if os.path.isdir(output_dir):
                    shutil.rmtree(output_dir, ignore_errors=True)
                    os.makedirs(output_dir, exist_ok=True)
                cfg.sft_learning_rate *= 0.5
                cfg.sft_warmup_ratio = min(0.10, cfg.sft_warmup_ratio + 0.03)
                cfg.sft_weight_decay = min(0.05, cfg.sft_weight_decay * 2.0)
                print(
                    f"[AUTO-TUNE][SFT] Adjusting lr->{cfg.sft_learning_rate:.2e}, "
                    f"warmup->{cfg.sft_warmup_ratio:.2f} for retry {attempt + 1}..."
                )
        except torch.cuda.OutOfMemoryError as oom:
            print(f"[AUTO-TUNE][SFT] OOM on attempt {attempt}: {oom}")
            gc.collect()
            torch.cuda.empty_cache()
            if cfg.sft_batch_size > 2:
                cfg.sft_batch_size //= 2
                cfg.sft_grad_accum *= 2
                print(
                    f"[AUTO-TUNE][SFT] Reduced batch_size->{cfg.sft_batch_size}, "
                    f"grad_accum->{cfg.sft_grad_accum}"
                )
            else:
                raise

    raise RuntimeError(f"SFT failed after {max_retries} attempts. Last result: {last_res.get('stop_reason')}")


if __name__ == "__main__":
    run_sft_training()
