import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.config import PipelineConfigV2, get_default_config
from src.text_utils import (
    alpha_char_ratio,
    normalize_vietnamese_text,
    sanitize_and_hybridize_tables,
    text_md5,
    vietnamese_diacritic_ratio,
    word_count,
)

# Reject obvious boilerplate / TOC / bibliography-only pages
_DOT_LEADER_RE = re.compile(r"\.{5,}")
_TOC_HINT_RE = re.compile(r"(?i)^\s*(?:mục lục|danh mục bảng|danh mục hình|tài liệu tham khảo)\b")


def _extract_pages_from_finepdfs_row(
    row: Dict[str, Any],
    cfg: PipelineConfigV2,
) -> List[Dict[str, Any]]:
    """Slice a FinePDFs-Edu document into individual Vietnamese OCR PDF pages using `page_ends`
    and `per_page_languages`. Mirrors the exact inference input: 1 PDF page after OCR.
    """
    full_text = row.get("text") or ""
    if not full_text:
        return []

    url = str(row.get("url") or row.get("id") or "")
    extractor = str(row.get("extractor") or "unknown")
    if cfg.preferred_extractors and extractor != "unknown":
        if extractor not in cfg.preferred_extractors:
            return []

    page_ends = row.get("page_ends")
    per_page_langs = row.get("per_page_languages")

    # Build (page_index, page_text) slices
    raw_pages: List[Tuple[int, str]] = []
    if isinstance(page_ends, list) and len(page_ends) > 0:
        prev = 0
        for idx, end_pos in enumerate(page_ends):
            try:
                end_int = int(end_pos)
            except (TypeError, ValueError):
                continue
            if end_int <= prev or end_int > len(full_text) + 10:
                prev = max(prev, end_int)
                continue
            # Keep only pages confirmed as Vietnamese when per_page_languages is present
            if isinstance(per_page_langs, list) and idx < len(per_page_langs):
                if per_page_langs[idx] != cfg.finepdfs_lang:
                    prev = end_int
                    continue
            raw_pages.append((idx + 1, full_text[prev:end_int]))
            prev = end_int
    else:
        # Fallback if a record lacks page_ends: chunk into ~500-word page windows
        words = full_text.split()
        chunk_sz = 500
        for c_idx in range(0, len(words), chunk_sz):
            raw_pages.append((c_idx // chunk_sz + 1, " ".join(words[c_idx : c_idx + chunk_sz])))

    valid_pages: List[Dict[str, Any]] = []
    for p_num, p_raw in raw_pages:
        p_clean = sanitize_and_hybridize_tables(
            normalize_vietnamese_text(p_raw, keep_underscores=False, strip_dateline=False, preserve_newlines=True)
        )
        wc = word_count(p_clean)
        if wc < cfg.min_page_words or wc > cfg.max_page_words:
            continue
        if alpha_char_ratio(p_clean) < cfg.min_alpha_ratio:
            continue
        if vietnamese_diacritic_ratio(p_clean) < cfg.min_vi_diacritic_ratio:
            continue
        # Reject TOC pages with lots of dot leaders (".......... 12")
        if len(_DOT_LEADER_RE.findall(p_clean)) >= 4 or _TOC_HINT_RE.search(p_clean[:80]):
            continue

        valid_pages.append(
            {
                "document": p_clean,
                "url": url,
                "url_group": hashlib.md5(url.encode("utf-8")).hexdigest()[:12] if url else text_md5(p_clean)[:12],
                "page_number": p_num,
                "extractor": extractor,
                "word_count": wc,
                "source": cfg.finepdfs_repo,
            }
        )

    # Cap max pages per single PDF URL so no single textbook dominates the dataset
    if len(valid_pages) > cfg.max_pages_per_pdf_url:
        # Spread evenly across the PDF (skip cover page 1 if possible)
        step = max(1, len(valid_pages) // cfg.max_pages_per_pdf_url)
        valid_pages = valid_pages[::step][: cfg.max_pages_per_pdf_url]

    return valid_pages


def _open_finepdfs_stream(cfg: PipelineConfigV2) -> Iterable[Dict[str, Any]]:
    """Open HuggingFaceFW/finepdfs-edu (vie_Latn) in streaming mode with automatic fallback."""
    from datasets import load_dataset

    candidates = [
        (cfg.finepdfs_repo, cfg.finepdfs_lang),
        (cfg.finepdfs_fallback_repo, cfg.finepdfs_lang),
    ]
    last_err = None
    for repo, name in candidates:
        try:
            print(f"[DATA] Streaming '{repo}' (config='{name}', split='train')...")
            return load_dataset(repo, name=name, split="train", streaming=True)
        except Exception as e:
            print(f"[WARN][DATA] Could not stream {repo}/{name}: {e}")
            last_err = e
    raise RuntimeError(f"Failed to stream FinePDFs Vietnamese dataset: {last_err}")


def preview_finepdfs_pages(cfg: Optional[PipelineConfigV2] = None, num_pages: int = 5) -> List[Dict[str, Any]]:
    """Quick 30-second inspection of real Vietnamese single OCR PDF pages from FinePDFs-Edu."""
    cfg = cfg or get_default_config()
    stream = _open_finepdfs_stream(cfg)
    samples: List[Dict[str, Any]] = []
    seen_md5 = set()

    for row in stream:
        for p in _extract_pages_from_finepdfs_row(row, cfg):
            h = text_md5(p["document"])
            if h in seen_md5:
                continue
            seen_md5.add(h)
            samples.append(p)
            if len(samples) >= num_pages:
                break
        if len(samples) >= num_pages:
            break

    print(f"\n================ PREVIEW {len(samples)} REAL VIETNAMESE PDF OCR PAGES ================")
    for idx, s in enumerate(samples, 1):
        print(
            f"\n--- [Page {idx}] extractor={s['extractor']} | words={s['word_count']} "
            f"| page_no={s['page_number']} | url={s['url'][:80]} ---"
        )
        print(s["document"][:700] + ("..." if len(s["document"]) > 700 else ""))
    return samples


def _write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def prepare_raw_pdf_pages(
    cfg: Optional[PipelineConfigV2] = None,
    raw_sft_pages: Optional[int] = None,
    raw_grpo_pages: Optional[int] = None,
    raw_test_pages: Optional[int] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Stage 0: Stream FinePDFs-Edu (vie_Latn), extract clean single OCR PDF pages,
    deduplicate globally, and split strictly LEAK-FREE by PDF URL into:
      - raw_test_pages.jsonl (default 2,000)
      - raw_grpo_pages.jsonl (default 3,000)
      - raw_sft_pages.jsonl  (default 25,000)
    """
    cfg = cfg or get_default_config()
    cfg.ensure_dirs()

    n_sft = cfg.raw_sft_pages if raw_sft_pages is None else raw_sft_pages
    n_grpo = cfg.raw_grpo_pages if raw_grpo_pages is None else raw_grpo_pages
    n_test = cfg.raw_test_pages if raw_test_pages is None else raw_test_pages
    total_needed = n_sft + n_grpo + n_test

    sft_path = cfg.resolve_file(cfg.raw_sft_pages_file)
    grpo_path = cfg.resolve_file(cfg.raw_grpo_pages_file)
    test_path = cfg.resolve_file(cfg.raw_test_pages_file)
    stats_path = cfg.resolve_file(os.path.join(cfg.metrics_dir, "raw_pages_stats.json"))

    if (
        not force
        and os.path.isfile(sft_path)
        and os.path.isfile(grpo_path)
        and os.path.isfile(test_path)
        and os.path.isfile(stats_path)
    ):
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        if stats.get("sft_count", 0) >= n_sft and stats.get("grpo_count", 0) >= n_grpo:
            print(f"[DATA] Reusing cached raw PDF pages ({stats}) from Drive.")
            return stats

    from tqdm.auto import tqdm

    t0 = time.time()
    stream = _open_finepdfs_stream(cfg)

    # Collect slightly extra (~5%) so URL-grouped splitting hits exact targets cleanly
    collect_target = int(total_needed * 1.05) + 50
    by_url: Dict[str, List[Dict[str, Any]]] = {}
    seen_md5 = set()
    collected = 0
    docs_scanned = 0
    extractor_counts: Counter = Counter()

    pbar = tqdm(total=collect_target, desc="Streaming Vietnamese PDF OCR pages")
    for row in stream:
        docs_scanned += 1
        pages = _extract_pages_from_finepdfs_row(row, cfg)
        for p in pages:
            h = text_md5(p["document"])
            if h in seen_md5:
                continue
            seen_md5.add(h)
            ug = p["url_group"]
            by_url.setdefault(ug, []).append(p)
            extractor_counts[p["extractor"]] += 1
            collected += 1
            pbar.update(1)
            if collected >= collect_target:
                break
        if collected >= collect_target:
            break
    pbar.close()

    # Deterministic URL-group shuffle -> strict zero-leakage assignment: Test -> GRPO -> SFT
    rng = random.Random(cfg.seed)
    url_groups = list(by_url.keys())
    rng.shuffle(url_groups)

    test_records: List[Dict[str, Any]] = []
    grpo_records: List[Dict[str, Any]] = []
    sft_records: List[Dict[str, Any]] = []

    for ug in url_groups:
        group_pages = by_url[ug]
        if len(test_records) < n_test:
            test_records.extend(group_pages)
        elif len(grpo_records) < n_grpo:
            grpo_records.extend(group_pages)
        elif len(sft_records) < n_sft:
            sft_records.extend(group_pages)
        else:
            break

    test_records = test_records[:n_test]
    grpo_records = grpo_records[:n_grpo]
    sft_records = sft_records[:n_sft]

    # Assign stable IDs & style tags (75% structured / 25% news_short)
    def _tag_records(recs: List[Dict[str, Any]], prefix: str) -> None:
        for i, rec in enumerate(recs):
            rec["id"] = f"{prefix}_{i:06d}"
            is_struct = rng.random() < cfg.structured_style_ratio
            rec["style"] = "structured" if is_struct else "news_short"
            rec["system"] = (
                cfg.system_prompt_structured if is_struct else cfg.system_prompt_news_short
            )

    _tag_records(test_records, "test")
    _tag_records(grpo_records, "grpo")
    _tag_records(sft_records, "sft")

    # Verify zero URL overlap across splits
    test_urls = {r["url_group"] for r in test_records}
    grpo_urls = {r["url_group"] for r in grpo_records}
    sft_urls = {r["url_group"] for r in sft_records}
    assert len(test_urls & sft_urls) == 0, "Data leakage detected between Test and SFT!"
    assert len(test_urls & grpo_urls) == 0, "Data leakage detected between Test and GRPO!"
    assert len(grpo_urls & sft_urls) == 0, "Data leakage detected between GRPO and SFT!"

    _write_jsonl(test_path, test_records)
    _write_jsonl(grpo_path, grpo_records)
    _write_jsonl(sft_path, sft_records)

    stats = {
        "docs_scanned": docs_scanned,
        "unique_pdf_urls": len(url_groups),
        "sft_count": len(sft_records),
        "grpo_count": len(grpo_records),
        "test_count": len(test_records),
        "extractors": dict(extractor_counts),
        "avg_words_sft": round(
            sum(r["word_count"] for r in sft_records) / max(1, len(sft_records)), 1
        ),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"[OK][DATA] Prepared leak-free single OCR PDF pages -> {stats}")
    return stats


if __name__ == "__main__":
    preview_finepdfs_pages(num_pages=3)
