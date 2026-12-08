# CRITICAL: Import unsloth BEFORE transformers
from unsloth import FastLanguageModel

from dataclasses import dataclass, field
import os
import re
from typing import List, Optional, Tuple

import torch

from src.config import PipelineConfigV2, get_default_config
from src.text_utils import (
    clean_vi_output,
    compute_faithfulness_score,
    compute_ngram_copy_ratio,
    find_unverified_entities,
    find_unverified_numbers,
    format_chat_messages,
)

_HEADING_SPLIT_RE = re.compile(r"(?m)(?=^#{1,3}\s+)")


@dataclass
class SummaryResult:
    summary: str
    mode: str  # "single_pass" | "map_reduce"
    lora_scale_used: float
    faithfulness_score: float
    verified_numbers: bool
    verified_entities: bool
    unverified_numbers: List[str] = field(default_factory=list)
    unverified_entities: List[str] = field(default_factory=list)
    retries_used: int = 0
    rerank_candidates_checked: int = 1
    copy_4gram_ratio: float = 0.0


def set_lora_scale(model, scale: float) -> None:
    """Dynamically scale PEFT LoRA adapter contribution (1.0 = full adapter, 0.0 = pure Base)."""
    for mod in model.modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
            if not hasattr(mod, "_orig_scaling"):
                mod._orig_scaling = dict(mod.scaling)
            for k, v in mod._orig_scaling.items():
                mod.scaling[k] = v * scale


class VietnamesePDFSummarizerV2:
    """Inference engine combining:
    - Auto checkpoint resolution (GRPO -> SFT -> Base)
    - Auto 4-bit below 24GB VRAM (Colab T4 safe) / BF16 on A100 40GB
    - Factuality-Guided Best-of-N Reranking (ported from user's BARTpho notebook)
    - 3-Layer Logit Guardrail (Numbers + Proper Nouns/Entities + Anti-Copy)
    - Safe Markdown/HTML Map-Reduce for multi-page PDFs
    """

    def __init__(self, cfg: Optional[PipelineConfigV2] = None, adapter_path: Optional[str] = None):
        self.cfg = cfg or get_default_config()
        if adapter_path == "base":
            self.model_path = self.cfg.base_model_name
        else:
            self.model_path = adapter_path or self._resolve_best_checkpoint()

        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        use_4bit = self.cfg.load_in_4bit or (
            torch.cuda.is_available() and vram_gb < self.cfg.auto_4bit_below_vram_gb
        )
        print(
            f"[SUMMARIZER] Loading model from: {self.model_path} "
            f"(VRAM={vram_gb:.1f}GB, load_in_4bit={use_4bit})..."
        )
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.model_path,
            max_seq_length=self.cfg.max_seq_length,
            dtype=None,
            load_in_4bit=use_4bit,
        )
        FastLanguageModel.for_inference(self.model)

        self.underscore_bad_ids: List[List[int]] = []
        if self.cfg.block_underscore_tokens:
            self.underscore_bad_ids = [
                [tid]
                for s, tid in self.tokenizer.get_vocab().items()
                if "_" in s and tid not in (self.tokenizer.eos_token_id, self.tokenizer.pad_token_id)
            ]
        print(
            f"[SUMMARIZER] Ready (blocked {len(self.underscore_bad_ids)} underscore tokens, "
            f"reranking={self.cfg.enable_factuality_reranking})."
        )

    def _resolve_best_checkpoint(self) -> str:
        grpo_dir = self.cfg.resolve_output_dir(self.cfg.grpo_output_dir)
        sft_dir = self.cfg.resolve_output_dir(self.cfg.sft_output_dir)
        if os.path.isfile(os.path.join(grpo_dir, "adapter_config.json")):
            return grpo_dir
        if os.path.isfile(os.path.join(sft_dir, "adapter_config.json")):
            return sft_dir
        if self.cfg.hf_adapter_repo:
            print(
                f"[SUMMARIZER] No local checkpoint found. Using Hugging Face Hub adapter: "
                f"{self.cfg.hf_adapter_repo}"
            )
            return self.cfg.hf_adapter_repo
        print("[WARN] No fine-tuned LoRA checkpoint found. Falling back to base model.")
        return self.cfg.base_model_name

    def _token_len(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _chunk_markdown_safely(self, markdown_text: str, max_chunk_tokens: int) -> List[str]:
        sections = [s.strip() for s in _HEADING_SPLIT_RE.split(markdown_text) if s.strip()]
        chunks: List[str] = []
        current = ""
        for sec in sections:
            if self._token_len(sec) > max_chunk_tokens:
                parts = re.split(r"(\n\n(?![^<]*</table>))", sec)
                for p in parts:
                    p = p.strip()
                    if not p:
                        continue
                    candidate = f"{current}\n\n{p}".strip() if current else p
                    if self._token_len(candidate) <= max_chunk_tokens:
                        current = candidate
                    else:
                        if current:
                            chunks.append(current)
                        current = p
            else:
                candidate = f"{current}\n\n{sec}".strip() if current else sec
                if self._token_len(candidate) <= max_chunk_tokens:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = sec
        if current:
            chunks.append(current)
        return chunks or [markdown_text]

    @torch.inference_mode()
    def _generate_candidates(
        self,
        document_md: str,
        system_prompt: str,
        temperature: float,
        num_candidates: int = 1,
        extra_instruction: str = "",
        bad_words_ids: Optional[List[List[int]]] = None,
    ) -> List[str]:
        user_content = (
            "Hãy tóm tắt chính xác trang tài liệu PDF sau "
            "(chỉ sử dụng thông tin có mặt trong trang, bảo toàn tuyệt đối mọi số liệu và tên riêng):\n\n"
            f"{document_md}"
        )
        if extra_instruction:
            user_content = f"{extra_instruction}\n\n{user_content}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        prompt = format_chat_messages(
            self.tokenizer, messages, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=self.cfg.max_seq_length - 320
        ).to(self.model.device)
        input_len = inputs["input_ids"].shape[1]

        base_kwargs = {
            "max_new_tokens": self.cfg.infer_max_new_tokens,
            "repetition_penalty": self.cfg.infer_repetition_penalty,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if bad_words_ids:
            base_kwargs["bad_words_ids"] = bad_words_ids

        # Candidate 0: Deterministic greedy/low-temp primary hypothesis
        cands: List[str] = []
        g_kwargs = dict(base_kwargs)
        if temperature > 0.05 and num_candidates == 1:
            g_kwargs["do_sample"] = True
            g_kwargs["temperature"] = temperature
            g_kwargs["top_p"] = 0.90
        else:
            g_kwargs["do_sample"] = False

        out0 = self.model.generate(**inputs, **g_kwargs)
        cands.append(clean_vi_output(self.tokenizer.decode(out0[0][input_len:], skip_special_tokens=True)))

        # Additional N-1 diverse candidates for Factuality-Guided Reranking
        if num_candidates > 1:
            s_kwargs = dict(base_kwargs)
            s_kwargs["do_sample"] = True
            s_kwargs["temperature"] = max(0.35, temperature)
            s_kwargs["top_p"] = 0.92
            s_kwargs["num_return_sequences"] = num_candidates - 1
            outs = self.model.generate(**inputs, **s_kwargs)
            for row_ids in outs:
                txt = clean_vi_output(self.tokenizer.decode(row_ids[input_len:], skip_special_tokens=True))
                if txt and txt not in cands:
                    cands.append(txt)

        return cands

    def _select_best_by_factuality(self, document_md: str, candidates: List[str]) -> Tuple[str, float]:
        """Factuality-Guided Reranking (ported from user's BARTpho notebook):
        score = 0.65 * rank_bonus + 0.35 * faithfulness - copy_penalty
        """
        best_cand = candidates[0]
        best_faith = compute_faithfulness_score(best_cand, document_md)
        best_score = -1e9

        for rank_idx, cand in enumerate(candidates):
            faith = compute_faithfulness_score(cand, document_md)
            c4 = compute_ngram_copy_ratio(document_md, cand, n=4)
            rank_bonus = 1.0 - 0.04 * rank_idx
            copy_pen = 0.15 * max(0.0, c4 - self.cfg.guardrail_max_copy_4gram)
            combined = (
                self.cfg.rerank_rank_weight * rank_bonus
                + self.cfg.rerank_faith_weight * faith
                - copy_pen
            )
            if combined > best_score:
                best_score = combined
                best_cand = cand
                best_faith = faith

        return best_cand, best_faith

    def summarize(
        self,
        document_md: str,
        style: str = "structured",
        lora_scale: Optional[float] = None,
        use_reranking: Optional[bool] = None,
    ) -> SummaryResult:
        if style == "news_short":
            sys_prompt = self.cfg.system_prompt_news_short
            eff_scale = self.cfg.news_short_lora_scale if lora_scale is None else lora_scale
        else:
            sys_prompt = self.cfg.system_prompt_structured
            eff_scale = self.cfg.structured_lora_scale if lora_scale is None else lora_scale

        set_lora_scale(self.model, eff_scale)
        active_bad_ids = list(self.underscore_bad_ids)
        do_rerank = self.cfg.enable_factuality_reranking if use_reranking is None else use_reranking
        n_cands = self.cfg.rerank_num_candidates if do_rerank else 1

        budget = min(self.cfg.infer_max_context_tokens, self.cfg.max_seq_length - 480)
        if self._token_len(document_md) <= budget:
            mode = "single_pass"
            cands = self._generate_candidates(
                document_md,
                sys_prompt,
                temperature=self.cfg.infer_temperature,
                num_candidates=n_cands,
                bad_words_ids=active_bad_ids,
            )
            summary, faith_score = self._select_best_by_factuality(document_md, cands)
            combined = document_md
            checked_count = len(cands)
        else:
            mode = "map_reduce"
            chunks = self._chunk_markdown_safely(document_md, max_chunk_tokens=max(1024, budget - 256))
            partials = []
            for ch in chunks:
                ch_cands = self._generate_candidates(
                    ch,
                    sys_prompt,
                    temperature=self.cfg.infer_temperature,
                    num_candidates=1,
                    bad_words_ids=active_bad_ids,
                )
                partials.append(ch_cands[0])
            combined = "\n\n".join(f"Phần {i + 1}: {p}" for i, p in enumerate(partials))
            cands = self._generate_candidates(
                combined,
                sys_prompt,
                temperature=self.cfg.infer_temperature,
                num_candidates=n_cands,
                extra_instruction="Hãy tổng hợp các bản tóm tắt thành phần dưới đây thành một bản tóm tắt thống nhất, giữ chính xác mọi số liệu và tên riêng.",
                bad_words_ids=active_bad_ids,
            )
            summary, faith_score = self._select_best_by_factuality(document_md, cands)
            checked_count = len(cands)

        # 3-Layer Logit Guardrail (Numbers + Proper Nouns/Entities + Anti-Copy)
        unverified_nums = find_unverified_numbers(document_md, summary)
        unverified_ents = find_unverified_entities(document_md, summary)
        copy_ratio = compute_ngram_copy_ratio(document_md, summary, n=4)
        retries = 0

        while retries < self.cfg.guardrail_max_retries and (
            unverified_nums or unverified_ents or copy_ratio > self.cfg.guardrail_max_copy_4gram
        ):
            retries += 1
            for bad_str in unverified_ents[:10] + unverified_nums[:10]:
                for variant in (bad_str, " " + bad_str):
                    ids = self.tokenizer.encode(variant, add_special_tokens=False)
                    if ids and ids not in active_bad_ids:
                        active_bad_ids.append(ids)

            notes = []
            if unverified_nums:
                notes.append(f"CẤM sinh các con số không có trong bản gốc: {', '.join(unverified_nums[:6])}.")
            if unverified_ents:
                notes.append(f"CẤM bịa tên riêng/tổ chức không có trong bản gốc: {', '.join(unverified_ents[:6])}.")
            if copy_ratio > self.cfg.guardrail_max_copy_4gram:
                notes.append("Diễn đạt lại súc tích bằng câu văn mới, tránh sao chép nguyên văn câu dài.")

            retry_temp = (
                0.25
                if (copy_ratio > self.cfg.guardrail_max_copy_4gram and not unverified_nums and not unverified_ents)
                else self.cfg.guardrail_retry_temperature
            )
            retry_cands = self._generate_candidates(
                document_md if mode == "single_pass" else combined,
                sys_prompt,
                temperature=retry_temp,
                num_candidates=1,
                extra_instruction="CHÚ Ý BẮT BUỘC: " + " ".join(notes),
                bad_words_ids=active_bad_ids,
            )
            cand_summary = retry_cands[0]
            cand_faith = compute_faithfulness_score(cand_summary, document_md)
            if cand_faith >= faith_score:
                summary = cand_summary
                faith_score = cand_faith
                unverified_nums = find_unverified_numbers(document_md, summary)
                unverified_ents = find_unverified_entities(document_md, summary)
                copy_ratio = compute_ngram_copy_ratio(document_md, summary, n=4)
            else:
                break

        return SummaryResult(
            summary=summary,
            mode=mode,
            lora_scale_used=eff_scale,
            faithfulness_score=round(faith_score, 4),
            verified_numbers=(len(unverified_nums) == 0),
            verified_entities=(len(unverified_ents) == 0),
            unverified_numbers=unverified_nums,
            unverified_entities=unverified_ents,
            retries_used=retries,
            rerank_candidates_checked=checked_count,
            copy_4gram_ratio=copy_ratio,
        )
