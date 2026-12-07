"""Fast CPU-only unit tests verifying core NLP, faithfulness, table, and image preprocessing utilities."""
import os
import sys

# Ensure repo root is on sys.path when invoked directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import get_default_config
from src.text_utils import (
    PerlRouge155AsciiTokenizer,
    VietnameseSyllableTokenizer,
    clean_vi_output,
    compute_faithfulness_score,
    compute_ngram_copy_ratio,
    find_unverified_entities,
    find_unverified_numbers,
    sanitize_and_hybridize_tables,
)


def test_vietnamese_normalization_and_cleanup():
    raw = "<think>nháp</think>   Chính_phủ ban hành Nghị_định 123/2025 , tỷ lệ hòa bình đạt 12,5% ."
    cleaned = clean_vi_output(raw)
    assert "<think>" not in cleaned
    assert "_" not in cleaned
    assert "hoà" in cleaned
    assert "123/2025" in cleaned


def test_faithfulness_and_hallucination_detection():
    src = (
        "Năm 2025, Tập đoàn FPT đạt doanh thu 62.800 tỷ đồng, tăng 18,5% so với năm 2024. "
        "Tổng giám đốc Nguyễn Văn Khoa cho biết mảng AI tại Hà Nội tăng trưởng mạnh."
    )
    good = (
        "Tập đoàn FPT đạt doanh thu 62.800 tỷ đồng trong năm 2025, tăng 18,5% so với 2024 "
        "với mảng AI tại Hà Nội tăng trưởng mạnh."
    )
    bad_num = "Tập đoàn FPT đạt doanh thu 99.000 tỷ đồng trong năm 2025, tăng 42%."
    bad_ent = "Ngày 28/11, Tổng giám đốc Trần Minh Tuấn tại Bình Định báo cáo doanh thu 62.800 tỷ đồng."

    assert find_unverified_numbers(src, good) == []
    assert find_unverified_entities(src, good) == []
    assert compute_faithfulness_score(good, src) >= 0.99

    assert len(find_unverified_numbers(src, bad_num)) == 2
    assert compute_faithfulness_score(bad_num, src) < 0.50

    assert len(find_unverified_entities(src, bad_ent)) >= 2
    assert compute_faithfulness_score(bad_ent, src) < 0.50


def test_hybrid_table_sanitization():
    simple_tbl = "<table><tr><th>Năm</th><th>GDP</th></tr><tr><td>2025</td><td>7,2%</td></tr></table>"
    merged_tbl = '<table class="cls"><tr><th colspan="2">Báo cáo</th></tr><tr><td>A</td><td>10</td></tr></table>'
    assert "| Năm | GDP |" in sanitize_and_hybridize_tables(simple_tbl)
    assert 'colspan="2"' in sanitize_and_hybridize_tables(merged_tbl)
    assert "class=" not in sanitize_and_hybridize_tables(merged_tbl)


def test_dual_rouge_tokenizers_and_anticopy():
    vi_toks = VietnameseSyllableTokenizer().tokenize("Tăng trưởng GDP đạt 7,2%.")
    r155_toks = PerlRouge155AsciiTokenizer().tokenize("Tăng trưởng GDP đạt 7,2%.")
    assert "tăng" in vi_toks and "trưởng" in vi_toks
    assert "gdp" in r155_toks

    text = "Hệ thống tóm tắt tài liệu PDF tiếng Việt bảo toàn tuyệt đối số liệu."
    assert compute_ngram_copy_ratio(text, text, n=4) == 1.0
    assert compute_ngram_copy_ratio(text, "Bản diễn đạt hoàn toàn mới.", n=4) == 0.0


def test_config_integrity():
    cfg = get_default_config()
    assert cfg.lora_r == 32 and cfg.lora_alpha == 64
    assert cfg.grpo_num_generations == 4 and cfg.grpo_max_steps == 600
    assert cfg.raw_sft_pages == 25_000 and cfg.gold_total_samples == 20_000


if __name__ == "__main__":
    test_vietnamese_normalization_and_cleanup()
    test_faithfulness_and_hallucination_detection()
    test_hybrid_table_sanitization()
    test_dual_rouge_tokenizers_and_anticopy()
    test_config_integrity()
    print("[ALL CORE UNIT TESTS PASSED]")
