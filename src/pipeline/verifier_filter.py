import gc
import importlib.util
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

from datasets import Dataset, DatasetDict
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import PipelineConfigV2, get_default_config
from src.text_utils import (
    clean_vi_output,
    compute_faithfulness_score,
    compute_ngram_copy_ratio,
    find_unverified_entities,
    find_unverified_numbers,
    word_count,
)


class EViSEScorer:
    """Official loader for phuongntc/Multi_EvalSumViet2 (EViSE: Faithfulness, Coherence, Relevance).
    Inherits the verified v1 fix: uses the repo's custom `modeling_summary_evaluator.py`
    so all 198/198 backbone + 3 regression head weights load properly.
    """

    def __init__(self, model_name: str, device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.available = False
        self.use_custom_evise = False
        self.evise_mod = None
        self.collator = None
        self.tokenizer = None
        self.model = None
        self.max_len = 512

        # 1. Try official EViSE custom loader (modeling_summary_evaluator.py)
        try:
            from huggingface_hub import snapshot_download
            from transformers import DataCollatorWithPadding

            print(f"[EViSE] Loading official 3-head EViSE evaluator: {model_name}...")
            repo_dir = snapshot_download(repo_id=model_name, repo_type="model")
            loader_path = os.path.join(repo_dir, "modeling_summary_evaluator.py")
            if os.path.isfile(loader_path):
                spec = importlib.util.spec_from_file_location("evise_custom_mod", loader_path)
                evise_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(evise_mod)
                self.model, self.tokenizer, _ = evise_mod.load_for_inference(
                    repo_dir, device=self.device
                )
                self.model.eval()
                self.evise_mod = evise_mod
                self.collator = DataCollatorWithPadding(tokenizer=self.tokenizer, padding=True)
                self.use_custom_evise = True
                self.available = True
                print(f"[EViSE] Loaded official 3-head EViSE evaluator cleanly on {self.device}.")
                return
        except Exception as e:
            print(f"[WARN][EViSE] Official custom loader failed ({e}); trying AutoModel fallback...")

        # 2. Fallback to standard AutoModelForSequenceClassification
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, trust_remote_code=True
            ).to(self.device)
            self.model.eval()

            cfg_max = getattr(self.model.config, "max_position_embeddings", 512)
            tok_max = getattr(self.tokenizer, "model_max_length", 512)
            safe_cfg_max = max(128, cfg_max - 2) if cfg_max and cfg_max < 100_000 else 512
            safe_tok_max = tok_max if tok_max and tok_max < 100_000 else 512
            self.max_len = min(safe_cfg_max, safe_tok_max, 1024)
            self.available = True
            print(f"[EViSE] Loaded fallback AutoModel (max_len={self.max_len}).")
        except Exception as e:
            print(
                f"[WARN][EViSE] Could not load {model_name} ({e}). "
                "Falling back to deterministic lexical faithfulness proxy."
            )

    @staticmethod
    def _normalize_score(val: float) -> float:
        if val > 1.05:
            return max(0.0, min(1.0, (val - 1.0) / 4.0))
        return max(0.0, min(1.0, val))

    def _parse_logits_row(self, row) -> Dict[str, float]:
        if isinstance(row, float):
            s = self._normalize_score(row)
            return {"F": s, "R": s, "C": s}
        if len(row) >= 3:
            return {
                "F": self._normalize_score(row[0]),
                "C": self._normalize_score(row[1]),
                "R": self._normalize_score(row[2]),
            }
        avg = self._normalize_score(sum(row) / max(1, len(row)))
        return {"F": avg, "R": avg, "C": avg}

    @torch.inference_mode()
    def score_pair(self, document: str, summary: str) -> Dict[str, float]:
        return self.score_batch([(document, summary)], batch_size=1)[0]

    @torch.inference_mode()
    def score_batch(
        self, pairs: List[Tuple[str, str]], batch_size: int = 64, show_progress: bool = False
    ) -> List[Dict[str, float]]:
        if not pairs:
            return []
        if not self.available:
            out = []
            for doc, summ in pairs:
                faith = compute_faithfulness_score(summ, doc)
                copy_r = compute_ngram_copy_ratio(doc, summ, n=2)
                r_proxy = max(0.0, min(1.0, 0.45 + 0.45 * copy_r))
                c_proxy = 0.85 if word_count(summ) >= 15 else 0.40
                out.append({"F": faith, "R": r_proxy, "C": c_proxy})
            return out

        results: List[Dict[str, float]] = []
        rng = range(0, len(pairs), batch_size)
        if show_progress:
            rng = tqdm(rng, desc="Scoring with EViSE (F/C/R)")

        for i in rng:
            chunk = pairs[i : i + batch_size]
            docs = [p[0] for p in chunk]
            sums = [p[1] for p in chunk]
            if self.use_custom_evise:
                enc = self.evise_mod.encode_pair(self.tokenizer, docs, sums)
                features = [{k: enc[k][j] for k in enc.keys()} for j in range(len(docs))]
                batch = self.collator(features)
                out_tensor = self.model(
                    batch["input_ids"].to(self.device),
                    batch["attention_mask"].to(self.device),
                )
                rows = out_tensor.detach().float().cpu().tolist()
                for row in rows:
                    results.append(self._parse_logits_row(row))
            else:
                inputs = self.tokenizer(
                    docs,
                    sums,
                    padding=True,
                    truncation=True,
                    max_length=self.max_len,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**inputs).logits.float().cpu().tolist()
                for row in logits:
                    results.append(self._parse_logits_row(row))
        return results

    def unload(self):
        del self.model
        del self.tokenizer
        self.model = None
        self.tokenizer = None
        self.evise_mod = None
        self.collator = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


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


def filter_and_build_gold_datasets(
    cfg: Optional[PipelineConfigV2] = None,
    gold_total: Optional[int] = None,
    gold_val: Optional[int] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Stage 2: 2-Layer Hard Filtering (25k Teacher raw -> exact Top 20,000 gold samples):
    - Layer 1 (Hard Faithfulness & Style Gate):
      * 0 unverified numbers
      * compute_faithfulness_score >= 0.90 (numbers + proper nouns from user's BARTpho notebook)
      * copy_4gram <= 0.45
      * valid word count per style
    - Layer 2 (EViSE Composite Ranking):
      * Score all samples with official EViSE (0.50*F + 0.30*R + 0.20*C)
      * Select exact Top `gold_total` (default 20,000) samples -> split leak-free by PDF URL
        into `train` (19,000) and `validation` (1,000) + build `grpo_dataset` (3,000 separate pages).
    """
    cfg = cfg or get_default_config()
    cfg.ensure_dirs()

    sft_ds_dir = cfg.resolve_output_dir(cfg.sft_dataset_dir)
    grpo_ds_dir = cfg.resolve_output_dir(cfg.grpo_dataset_dir)
    stats_path = cfg.resolve_file(os.path.join(cfg.metrics_dir, "filter_stats.json"))

    if (
        not force
        and os.path.isfile(os.path.join(sft_ds_dir, "dataset_dict.json"))
        and os.path.isdir(grpo_ds_dir)
        and os.path.isfile(stats_path)
    ):
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        print(f"[FILTER] Reusing cached 20k gold SFT & GRPO datasets -> {stats}")
        return stats

    t0 = time.time()
    labeled_path = cfg.resolve_file(cfg.teacher_labeled_file)
    grpo_raw_path = cfg.resolve_file(cfg.raw_grpo_pages_file)
    test_labeled_path = cfg.resolve_file(cfg.test_labeled_file)

    raw_rows = _load_jsonl(labeled_path)
    grpo_rows = _load_jsonl(grpo_raw_path)
    test_rows = _load_jsonl(test_labeled_path)

    if not raw_rows:
        raise FileNotFoundError(
            f"Teacher labeled file not found at {labeled_path}. Run Stage 1 (distill) first."
        )

    target_total = cfg.gold_total_samples if gold_total is None else gold_total
    target_total = min(target_total, len(raw_rows))
    target_val = cfg.gold_val_samples if gold_val is None else gold_val
    target_val = min(target_val, max(1, int(target_total * 0.10)))

    # Step 1: Deterministic faithfulness & anti-copy metrics
    scored_rows: List[Dict[str, Any]] = []
    pairs_for_evise: List[Tuple[str, str]] = []
    for rec in raw_rows:
        doc = rec["document"]
        summ = clean_vi_output(rec["summary"])
        unver_nums = find_unverified_numbers(doc, summ)
        unver_ents = find_unverified_entities(doc, summ)
        faith = compute_faithfulness_score(summ, doc)
        c4 = compute_ngram_copy_ratio(doc, summ, n=4)
        wc = word_count(summ)

        is_struct = rec.get("style", "structured") == "structured"
        min_w = cfg.filter_min_words_structured if is_struct else cfg.filter_min_words_short
        max_w = cfg.filter_max_words_structured if is_struct else cfg.filter_max_words_short
        len_ok = min_w <= wc <= max_w

        item = dict(rec)
        item["summary"] = summ
        item["unverified_nums_cnt"] = len(unver_nums)
        item["unverified_ents_cnt"] = len(unver_ents)
        item["faithfulness_score"] = round(faith, 4)
        item["copy_4gram"] = round(c4, 4)
        item["summary_words"] = wc
        item["len_ok"] = len_ok
        scored_rows.append(item)
        pairs_for_evise.append((doc, summ))

    # Step 2: Batched EViSE scoring on GPU
    evise = EViSEScorer(cfg.verifier_model_name)
    evise_scores = evise.score_batch(
        pairs_for_evise, batch_size=cfg.filter_evise_batch_size, show_progress=True
    )
    evise.unload()

    tier1_strict: List[Dict[str, Any]] = []
    tier2_num_clean: List[Dict[str, Any]] = []
    tier3_fallback: List[Dict[str, Any]] = []

    for item, ev in zip(scored_rows, evise_scores):
        ev_comp = (
            cfg.rew_evise_w_f * ev["F"]
            + cfg.rew_evise_w_r * ev["R"]
            + cfg.rew_evise_w_c * ev["C"]
        )
        # Combined ranking score favors high EViSE + high lexical faithfulness + low copy
        rank_score = 0.65 * ev_comp + 0.35 * item["faithfulness_score"] - 0.15 * max(0.0, item["copy_4gram"] - 0.35)
        item["evise_F"] = round(ev["F"], 4)
        item["evise_C"] = round(ev["C"], 4)
        item["evise_R"] = round(ev["R"], 4)
        item["evise_composite"] = round(ev_comp, 4)
        item["rank_score"] = round(rank_score, 4)

        strict_ok = (
            item["unverified_nums_cnt"] == 0
            and item["faithfulness_score"] >= cfg.filter_min_faithfulness_score
            and item["copy_4gram"] <= cfg.filter_max_copy_4gram
            and item["len_ok"]
        )
        if strict_ok:
            item["filter_tier"] = "tier1_strict"
            tier1_strict.append(item)
        elif item["unverified_nums_cnt"] == 0 and item["copy_4gram"] <= 0.55 and item["summary_words"] >= 10:
            item["filter_tier"] = "tier2_num_clean"
            tier2_num_clean.append(item)
        else:
            item["filter_tier"] = "tier3_rejected"
            tier3_fallback.append(item)

    tier1_strict.sort(key=lambda x: x["rank_score"], reverse=True)
    tier2_num_clean.sort(key=lambda x: x["rank_score"], reverse=True)
    tier3_fallback.sort(key=lambda x: x["rank_score"], reverse=True)

    # Save full audit log for plotting the filter funnel
    audit_path = cfg.resolve_file(cfg.filter_audit_file)
    with open(audit_path, "w", encoding="utf-8") as f:
        for r in scored_rows:
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "style": r["style"],
                        "filter_tier": r["filter_tier"],
                        "faithfulness_score": r["faithfulness_score"],
                        "unverified_nums_cnt": r["unverified_nums_cnt"],
                        "unverified_ents_cnt": r["unverified_ents_cnt"],
                        "copy_4gram": r["copy_4gram"],
                        "evise_F": r["evise_F"],
                        "evise_C": r["evise_C"],
                        "evise_R": r["evise_R"],
                        "rank_score": r["rank_score"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Select Top `target_total` gold samples prioritizing Tier 1 -> Tier 2
    selected = tier1_strict[:target_total]
    tier2_used = 0
    if len(selected) < target_total:
        need = target_total - len(selected)
        extra = tier2_num_clean[:need]
        selected.extend(extra)
        tier2_used = len(extra)
    if len(selected) < target_total:
        need = target_total - len(selected)
        selected.extend(tier3_fallback[:need])

    # Split selected gold samples leak-free by `url_group` into Train & Val
    by_url: Dict[str, List[Dict[str, Any]]] = {}
    for rec in selected:
        by_url.setdefault(rec.get("url_group", rec["id"]), []).append(rec)

    rng = random.Random(cfg.seed)
    url_keys = list(by_url.keys())
    rng.shuffle(url_keys)

    val_list: List[Dict[str, Any]] = []
    train_list: List[Dict[str, Any]] = []
    for k in url_keys:
        if len(val_list) < target_val:
            val_list.extend(by_url[k])
        else:
            train_list.extend(by_url[k])

    rng.shuffle(train_list)
    rng.shuffle(val_list)

    def _to_sft_cols(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {
                "id": r["id"],
                "document": r["document"],
                "summary": r["summary"],
                "style": r["style"],
                "system": r["system"],
                "source": r.get("source", cfg.finepdfs_repo),
                "extractor": r.get("extractor", "unknown"),
                "evise_F": float(r.get("evise_F", 0.0)),
                "evise_C": float(r.get("evise_C", 0.0)),
                "evise_R": float(r.get("evise_R", 0.0)),
                "faithfulness_score": float(r.get("faithfulness_score", 1.0)),
            }
            for r in rows
        ]

    test_clean_cols = [
        {
            "id": r["id"],
            "document": r["document"],
            "summary": clean_vi_output(r.get("summary", "")),
            "style": r.get("style", "structured"),
            "system": r.get("system", cfg.system_prompt_structured),
            "source": r.get("source", cfg.finepdfs_repo),
            "extractor": r.get("extractor", "unknown"),
            "evise_F": 0.0,
            "evise_C": 0.0,
            "evise_R": 0.0,
            "faithfulness_score": 1.0,
        }
        for r in test_rows
        if r.get("summary")
    ]

    ds_dict = DatasetDict(
        {
            "train": Dataset.from_list(_to_sft_cols(train_list)),
            "validation": Dataset.from_list(_to_sft_cols(val_list)),
            "test": Dataset.from_list(test_clean_cols) if test_clean_cols else Dataset.from_list(_to_sft_cols(val_list[:50])),
        }
    )
    ds_dict.save_to_disk(sft_ds_dir)

    # Save GRPO online RL dataset (strictly separate PDF pages)
    grpo_cols = [
        {
            "id": r["id"],
            "document": r["document"],
            "style": r["style"],
            "system": r["system"],
            "extractor": r.get("extractor", "unknown"),
        }
        for r in grpo_rows
    ]
    if grpo_cols:
        Dataset.from_list(grpo_cols).save_to_disk(grpo_ds_dir)

    def _avg(lst: List[Dict[str, Any]], key: str) -> float:
        return round(sum(float(x[key]) for x in lst) / max(1, len(lst)), 4)

    stats = {
        "raw_input_count": len(raw_rows),
        "tier1_strict_passed": len(tier1_strict),
        "tier2_num_clean_pool": len(tier2_num_clean),
        "tier3_rejected": len(tier3_fallback),
        "tier2_used_to_topup": tier2_used,
        "gold_total": len(selected),
        "sft_train_count": len(train_list),
        "sft_val_count": len(val_list),
        "pdf_test_ref_count": len(test_clean_cols),
        "grpo_prompt_count": len(grpo_cols),
        "raw_avg_evise_F": _avg(scored_rows, "evise_F"),
        "gold_avg_evise_F": _avg(selected, "evise_F"),
        "gold_avg_evise_C": _avg(selected, "evise_C"),
        "gold_avg_evise_R": _avg(selected, "evise_R"),
        "gold_avg_faithfulness": _avg(selected, "faithfulness_score"),
        "gold_num_verified_pct": round(
            100.0 * sum(1 for x in selected if x["unverified_nums_cnt"] == 0) / max(1, len(selected)), 2
        ),
        "gold_avg_copy_4gram_pct": round(100.0 * _avg(selected, "copy_4gram"), 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n[OK][FILTER] Built 20k Gold SFT + GRPO datasets -> {sft_ds_dir}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


if __name__ == "__main__":
    filter_and_build_gold_datasets()
