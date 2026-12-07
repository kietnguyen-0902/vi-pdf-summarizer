import hashlib
import re
import unicodedata
from html.parser import HTMLParser
from typing import Dict, List, Sequence, Set, Tuple

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

# Vietnamese tone normalization map (ported from user's BARTpho notebook)
TONE_NORM_MAP = {
    "òa": "oà", "óa": "oá", "ỏa": "oả", "õa": "oã", "ọa": "oạ",
    "òe": "oè", "óe": "oé", "ỏe": "oẻ", "õe": "oẽ", "ọe": "oẹ",
    "ùy": "uỳ", "úy": "uý", "ủy": "uỷ", "ũy": "uỹ", "ụy": "uỵ",
}

# Precompiled regex patterns
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_LIST_ORDINAL_RE = re.compile(r"(?m)^\s*(?:[-*•]\s*)?\d+[\.\)]\s+")
_VI_NUMBER_RE = re.compile(r"(?<![A-Za-zÀ-ỹ])\d+(?:[.,/]\d+)*(?:\s?%)?")
_TABLE_BLOCK_RE = re.compile(r"<table\b[^>]*>.*?</table>", flags=re.IGNORECASE | re.DOTALL)
_VI_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_VI_UNDERSCORE_RE = re.compile(r"(?<=[A-Za-zÀ-ỹ])_(?=[A-Za-zÀ-ỹ])")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?%\)\]\}])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([\(\[\{])\s+")
_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
    r"ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ]"
)
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
_ORG_PHRASE_RE = re.compile(
    r"\b(?:Viện|Bộ|Cục|Tổng cục|Ngân hàng|Tổ chức|Hội đồng|Ủy ban|Trung tâm|Học viện|Trường|Quỹ|TAND|VKSND|UBND)"
    r"(?:\s+(?:[A-ZĐÀ-Ỹ][a-zà-ỹđ]+|cứu|và|về|của|cho|TP\.?)){1,7}"
)
_HALLUCINATED_ATTRIB_RE = re.compile(
    r"\b(?:nhóm tác giả|các nhà phân tích|các chuyên gia|giới phân tích)\b",
    flags=re.IGNORECASE,
)
_VI_CAP_TOKEN_RE = re.compile(
    r"[A-ZĐÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ]"
    r"[a-zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ0-9]*"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?:[.!?…]+|\n+)\s*")

# Common Vietnamese sentence/bullet starters that should NOT be flagged as proper nouns
_COMMON_CAP_STOPWORDS: Set[str] = {
    "tài", "liệu", "bài", "viết", "báo", "cáo", "trang", "đoạn", "phần", "mục",
    "theo", "trong", "ngoài", "tuy", "nhiên", "bên", "cạnh", "đó", "ngược", "lại",
    "đồng", "thời", "cụ", "thể", "nhìn", "chung", "tóm", "kết", "luận", "hiện",
    "nay", "từ", "đến", "trên", "dưới", "qua", "với", "về", "nhiều", "một", "các",
    "những", "việc", "sự", "đây", "là", "nếu", "khi", "sau", "trước", "vì", "do",
    "để", "nhằm", "gồm", "bao", "đặc", "biệt", "ngoài", "ra", "cuối", "cùng",
    "thứ", "nhất", "hai", "ba", "bốn", "năm", "chính", "phủ", "nhà", "nước",
    "ngày", "tháng", "quý", "giai", "đoạn", "tổng", "số", "tỷ", "lệ", "mức",
    "hệ", "thống", "quá", "trình", "phương", "pháp", "nghiên", "cứu", "chương",
    "điều", "khoản", "điểm", "bảng", "hình", "biểu", "đồ", "nguồn", "chú", "ý",
}


def normalize_vietnamese_text(
    text: str,
    keep_underscores: bool = False,
    strip_dateline: bool = False,
    preserve_newlines: bool = False,
) -> str:
    """Normalize Vietnamese text: Unicode NFC, tone normalization, optional dateline strip,
    and underscore/punctuation cleanup.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text.strip())

    if strip_dateline:
        text = re.sub(r"^\([^)]{2,30}\)\s*[\-–—:]\s*", "", text)
        text = re.sub(
            r"^[A-ZĐÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ\s\.\-\_]{2,25}[:\-–—]\s*",
            "",
            text,
        )

    for old_t, new_t in TONE_NORM_MAP.items():
        text = text.replace(old_t, new_t)
        text = text.replace(old_t.capitalize(), new_t.capitalize())
        text = text.replace(old_t.upper(), new_t.upper())

    if not keep_underscores:
        text = _VI_UNDERSCORE_RE.sub(" ", text)
        text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
        text = _SPACE_AFTER_OPEN_RE.sub(r"\1", text)

    if preserve_newlines:
        return normalize_whitespace(text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_whitespace(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def strip_think_tags(text: str) -> str:
    """Remove Qwen3 <think>...</think> blocks (including unclosed ones if truncated)."""
    if not text:
        return ""
    text = _THINK_TAG_RE.sub("", text)
    text = _UNCLOSED_THINK_RE.sub("", text)
    return text.strip()


def clean_vi_output(text: str) -> str:
    """Post-process generated Vietnamese summaries: strip <think>, normalize NFC/tone, remove underscores."""
    cleaned = strip_think_tags(text)
    return normalize_vietnamese_text(cleaned, keep_underscores=False, strip_dateline=False, preserve_newlines=True)


def text_md5(text: str) -> str:
    normalized = " ".join(_VI_WORD_RE.findall((text or "").lower()))
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def word_count(text: str) -> int:
    return len(_VI_WORD_RE.findall(text or ""))


def vietnamese_diacritic_ratio(text: str) -> float:
    if not text:
        return 0.0
    alpha_chars = sum(1 for c in text if c.isalpha())
    if alpha_chars == 0:
        return 0.0
    diac_chars = len(_VI_DIACRITIC_RE.findall(text))
    return diac_chars / float(alpha_chars)


def alpha_char_ratio(text: str) -> float:
    if not text:
        return 0.0
    non_space = sum(1 for c in text if not c.isspace())
    if non_space == 0:
        return 0.0
    alpha_chars = sum(1 for c in text if c.isalpha())
    return alpha_chars / float(non_space)


class VietnameseSyllableTokenizer:
    """Metric Reference 1: Unicode-aware Vietnamese syllable tokenizer preserving all diacritics."""

    def tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        norm = normalize_vietnamese_text(text, keep_underscores=False, strip_dateline=False).lower()
        return _VI_WORD_RE.findall(norm)


class PerlRouge155AsciiTokenizer:
    """Metric Reference 2: Exact replica of ROUGE-1.5.5.pl / ViT5 & BARTpho leaderboard tokenizer
    ($text =~ s/[^A-Za-z0-9\\-]/ /g;) ported from user's BARTpho notebook for apples-to-apples comparison.
    """

    def tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        clean = text.replace("_", " ").lower()
        clean = re.sub(r"[^a-z0-9\-]+", " ", clean)
        return [t for t in clean.split() if t]


def compute_ngram_copy_ratio(source: str, summary: str, n: int = 4) -> float:
    """Fraction of summary n-grams that appear verbatim in source (extractive copy detector)."""
    src_tokens = _VI_WORD_RE.findall(
        normalize_vietnamese_text(source, keep_underscores=False).lower()
    )
    sum_tokens = _VI_WORD_RE.findall(
        normalize_vietnamese_text(summary, keep_underscores=False).lower()
    )
    if len(sum_tokens) < n or len(src_tokens) < n:
        return 0.0

    src_ngrams = {tuple(src_tokens[i : i + n]) for i in range(len(src_tokens) - n + 1)}
    sum_ngrams = [tuple(sum_tokens[i : i + n]) for i in range(len(sum_tokens) - n + 1)]
    if not sum_ngrams:
        return 0.0

    copied = sum(1 for ng in sum_ngrams if ng in src_ngrams)
    return copied / float(len(sum_ngrams))


def _canonical_float_str(val: float) -> str:
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _parse_vietnamese_number_variants(token: str) -> Set[str]:
    """Parse raw numeric token into canonical variants supporting Vietnamese (1.500.000 / 12,5%),
    English (1,500.25), and dates/fractions (25/2, 2024/2025).
    """
    raw = token.replace("%", "").strip()
    if not raw:
        return set()

    candidates: Set[str] = {raw}
    if "/" in raw:
        # Date or ratio e.g. 25/2 or 25/02/2025 -> match exact and zero-stripped parts
        parts = [p.lstrip("0") or "0" for p in raw.split("/")]
        candidates.add("/".join(parts))
        return candidates

    dot_count = raw.count(".")
    comma_count = raw.count(",")

    try:
        if dot_count > 0 and comma_count > 0:
            if raw.rfind(",") > raw.rfind("."):
                val = float(raw.replace(".", "").replace(",", "."))
            else:
                val = float(raw.replace(",", ""))
            candidates.add(_canonical_float_str(val))
        elif dot_count > 1:
            candidates.add(_canonical_float_str(float(raw.replace(".", ""))))
        elif comma_count > 1:
            candidates.add(_canonical_float_str(float(raw.replace(",", ""))))
        elif comma_count == 1:
            left, right = raw.split(",")
            candidates.add(_canonical_float_str(float(f"{left}.{right}")))
            if len(right) == 3 and 1 <= len(left) <= 3:
                candidates.add(_canonical_float_str(float(f"{left}{right}")))
        elif dot_count == 1:
            left, right = raw.split(".")
            candidates.add(_canonical_float_str(float(f"{left}.{right}")))
            if len(right) == 3 and 1 <= len(left) <= 3:
                candidates.add(_canonical_float_str(float(f"{left}{right}")))
        else:
            candidates.add(_canonical_float_str(float(raw)))
    except ValueError:
        pass

    return candidates


def extract_vietnamese_numbers(text: str, strip_list_ordinals: bool = False) -> List[Tuple[str, Set[str]]]:
    """Return list of (raw_token, canonical_variants) found in text."""
    if not text:
        return []
    cleaned = _LIST_ORDINAL_RE.sub("", text) if strip_list_ordinals else text
    results: List[Tuple[str, Set[str]]] = []
    for match in _VI_NUMBER_RE.finditer(cleaned):
        tok = match.group(0).strip()
        variants = _parse_vietnamese_number_variants(tok)
        if variants:
            results.append((tok, variants))
    return results


def find_unverified_numbers(source_text: str, summary_text: str) -> List[str]:
    """Return numeric tokens present in summary_text that do not match any number in source_text."""
    source_entries = extract_vietnamese_numbers(source_text, strip_list_ordinals=False)
    source_pool: Set[str] = set()
    for _, variants in source_entries:
        source_pool.update(variants)

    summary_entries = extract_vietnamese_numbers(summary_text, strip_list_ordinals=True)
    unverified: List[str] = []
    seen: Set[str] = set()
    for raw_tok, variants in summary_entries:
        if not (variants & source_pool):
            if raw_tok not in seen:
                unverified.append(raw_tok)
                seen.add(raw_tok)
    return unverified


def extract_proper_nouns_vi(text: str) -> Set[str]:
    """Extract Vietnamese proper-noun tokens (capitalized tokens NOT at sentence/bullet start),
    plus multi-word capitalized spans and acronyms.
    Upgraded from user's BARTpho notebook to avoid false positives on sentence-initial words.
    """
    if not text:
        return set()
    clean = normalize_vietnamese_text(text, keep_underscores=False, strip_dateline=False, preserve_newlines=True)
    proper_tokens: Set[str] = set()

    # Split into sentences/lines and inspect non-initial tokens
    for sent in _SENTENCE_SPLIT_RE.split(clean):
        sent = re.sub(r"^[\s\-*•#>0-9\.\)]+", "", sent).strip()
        if not sent:
            continue
        words = sent.split()
        for idx, raw_w in enumerate(words):
            w = raw_w.strip(".,!?;:\"'“”‘’()[]{}-–—/\\…:*")
            if len(w) < 2:
                continue
            if idx == 0:
                # Keep all-caps acronyms (e.g., GDP, WHO, EVN) even at sentence start
                if _ACRONYM_RE.fullmatch(w):
                    proper_tokens.add(w.lower())
                continue
            if _VI_CAP_TOKEN_RE.fullmatch(w):
                low = w.lower()
                if low not in _COMMON_CAP_STOPWORDS:
                    proper_tokens.add(low)
    return proper_tokens


def find_unverified_entities(source_text: str, summary_text: str) -> List[str]:
    """Detect hallucinated acronyms, organization phrases, journalist attributions, AND
    unverified mid-sentence Vietnamese proper nouns not present in source_text.
    """
    if not summary_text:
        return []
    src_norm = normalize_vietnamese_text(source_text, keep_underscores=False, strip_dateline=False).lower()
    sum_norm = normalize_vietnamese_text(summary_text, keep_underscores=False, strip_dateline=False, preserve_newlines=True)
    src_word_set = set(_VI_WORD_RE.findall(src_norm))

    unverified: List[str] = []
    seen_low: Set[str] = set()

    # 1. Acronyms, org phrases, hallucinated attributions
    for regex in (_ACRONYM_RE, _ORG_PHRASE_RE, _HALLUCINATED_ATTRIB_RE):
        for m in regex.finditer(sum_norm):
            phrase = m.group(0).strip()
            low = phrase.lower()
            if phrase and low not in src_norm and low not in seen_low:
                unverified.append(phrase)
                seen_low.add(low)

    # 2. Mid-sentence Vietnamese proper nouns (names, locations, institutions)
    for tok in sorted(extract_proper_nouns_vi(sum_norm)):
        if tok not in src_word_set and tok not in src_norm and tok not in seen_low:
            unverified.append(tok)
            seen_low.add(tok)

    return unverified


def compute_faithfulness_score(pred: str, src: str) -> float:
    """Factuality / Faithfulness Score in [0.0, 1.0] ported & upgraded from user's BARTpho notebook:
    - Number precision (65% weight) using Vietnamese canonical number matching
    - Proper-noun & entity precision (35% weight) using mid-sentence proper nouns + acronyms
    - Hard VRP penalty: if ANY number in pred is unverified (num_prec < 1.0), halve final score.
    """
    if not pred or not pred.strip():
        return 0.0

    pred_nums = extract_vietnamese_numbers(pred, strip_list_ordinals=True)
    if not pred_nums:
        num_prec = 1.0
    else:
        unver_nums = set(find_unverified_numbers(src, pred))
        matched = sum(1 for raw_tok, _ in pred_nums if raw_tok not in unver_nums)
        num_prec = matched / float(len(pred_nums))

    pred_caps = extract_proper_nouns_vi(pred)
    src_norm = normalize_vietnamese_text(src, keep_underscores=False, strip_dateline=False).lower()
    src_words = set(_VI_WORD_RE.findall(src_norm))
    if not pred_caps:
        ent_prec = 1.0
    else:
        matched_ents = sum(1 for e in pred_caps if (e in src_words or e in src_norm))
        ent_prec = matched_ents / float(len(pred_caps))

    faithfulness = 0.65 * num_prec + 0.35 * ent_prec
    if num_prec < 1.0:
        faithfulness *= 0.50
    return float(max(0.0, min(1.0, faithfulness)))


def format_chat_messages(
    tokenizer,
    messages: Sequence[Dict[str, str]],
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
) -> str:
    """Safely format chat messages across Qwen3 and older transformers tokenizers."""
    try:
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def _html_table_to_markdown(table_tag) -> str:
    rows = []
    for tr in table_tag.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue
        row_vals = [
            normalize_whitespace(cell.get_text(" ", strip=True)).replace("|", "\\|").replace("\n", " ")
            for cell in cells
        ]
        rows.append(row_vals)
    if not rows:
        return ""
    num_cols = max(len(r) for r in rows)
    padded = [r + [""] * (num_cols - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * num_cols) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _clean_merged_html_table(table_tag) -> str:
    allowed_tags = {"table", "thead", "tbody", "tfoot", "tr", "th", "td", "caption"}
    for tag in list(table_tag.find_all(True)):
        if tag.name not in allowed_tags:
            tag.unwrap()
    for tag in [table_tag] + list(table_tag.find_all(True)):
        new_attrs = {}
        if tag.name in ("td", "th"):
            for span_attr in ("colspan", "rowspan"):
                val = tag.attrs.get(span_attr)
                if val is not None:
                    try:
                        int_val = int(str(val).strip())
                        if int_val > 1:
                            new_attrs[span_attr] = str(int_val)
                    except ValueError:
                        pass
        tag.attrs = new_attrs
    return re.sub(r"\s+", " ", str(table_tag)).strip()


def _fallback_parse_table_html(raw_html: str) -> str:
    """Stdlib HTMLParser fallback when BeautifulSoup4 is not installed locally."""
    has_merge = bool(re.search(r'(?:colspan|rowspan)\s*=\s*["\']?\s*[2-9]', raw_html, flags=re.IGNORECASE))
    if has_merge:
        # Strip attributes except colspan/rowspan > 1
        cleaned = re.sub(r'\s+(?!colspan=|rowspan=)[a-zA-Z\-]+\s*=\s*("[^"]*"|\'[^\']*\'|[^\s>]+)', "", raw_html)
        return re.sub(r"\s+", " ", cleaned).strip()

    class _TableExtractor(HTMLParser):
        def __init__(self):
            super().__init__()
            self.rows: List[List[str]] = []
            self._row: List[str] = []
            self._cell: List[str] = []
            self._in_cell = False

        def handle_starttag(self, tag, attrs):
            t = tag.lower()
            if t == "tr":
                self._row = []
            elif t in ("td", "th"):
                self._in_cell = True
                self._cell = []

        def handle_endtag(self, tag):
            t = tag.lower()
            if t in ("td", "th") and self._in_cell:
                self._row.append(normalize_whitespace("".join(self._cell)).replace("|", "\\|"))
                self._in_cell = False
            elif t == "tr" and self._row:
                self.rows.append(self._row)
                self._row = []

        def handle_data(self, data):
            if self._in_cell:
                self._cell.append(data)

    parser = _TableExtractor()
    parser.feed(raw_html)
    rows = parser.rows
    if not rows:
        return ""
    num_cols = max(len(r) for r in rows)
    padded = [r + [""] * (num_cols - len(r)) for r in rows]
    lines = ["| " + " | ".join(padded[0]) + " |", "| " + " | ".join(["---"] * num_cols) + " |"]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def sanitize_and_hybridize_tables(markdown_text: str) -> str:
    """Convert simple HTML <table> to compact Markdown; keep merged-cell tables as clean HTML."""
    if not markdown_text or "<table" not in markdown_text.lower():
        return markdown_text

    def _replace_table(match: re.Match) -> str:
        raw_html = match.group(0)
        if BeautifulSoup is None:
            out = _fallback_parse_table_html(raw_html)
            return "\n\n" + out + "\n\n" if out else ""
        try:
            soup = BeautifulSoup(raw_html, "lxml")
        except Exception:
            soup = BeautifulSoup(raw_html, "html.parser")
        table = soup.find("table")
        if table is None:
            return raw_html

        has_merge = False
        for cell in table.find_all(["td", "th"]):
            for attr in ("colspan", "rowspan"):
                val = cell.attrs.get(attr)
                if val is not None:
                    try:
                        if int(str(val).strip()) > 1:
                            has_merge = True
                            break
                    except ValueError:
                        pass
            if has_merge:
                break

        if has_merge:
            return "\n\n" + _clean_merged_html_table(table) + "\n\n"
        md_table = _html_table_to_markdown(table)
        return "\n\n" + md_table + "\n\n" if md_table else ""

    cleaned = _TABLE_BLOCK_RE.sub(_replace_table, markdown_text)
    return normalize_whitespace(cleaned)
