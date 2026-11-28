"""Devanagari script analysis, spiritual verse detection, and Unicode normalization helpers."""

from __future__ import annotations

import re
import unicodedata

# Devanagari Unicode block: U+0900..U+097F
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_DEVANAGARI_WORD_RE = re.compile(r"[\u0900-\u097F]{2,}")
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Typical Hindi/Sanskrit chapter headings in spiritual literature
CHAPTER_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"अध्याय|प्रकरण|खण्ड|खंड|सर्ग|परिच्छेद|प्रसंग|अंक|भाग|स्कन्ध|काण्ड|कांड|"
    r"उपदेश|प्रवचन|सत्संग|प्रस्तावना|भूमिका|प्राक्कथन|उपसंहार|परिशिष्ट|"
    r"chapter|part|section|prologue|epilogue|preface|introduction"
    r")\b",
    re.IGNORECASE,
)

# Standalone page numbers (Devanagari or Arabic numerals, optionally wrapped in dashes/brackets)
PAGE_NUM_RE = re.compile(r"^\s*[-—–\[\(\s]*[\d०-९]{1,4}[-—–\]\)\s]*$")

# Shloka / verse markers: double danda (॥), verse numbering ॥१॥ / || 12 ||, om / invocation
VERSE_END_MARKER_RE = re.compile(r"(?:॥\s*[\d०-९]*\s*॥|\|\|\s*[\d०-९]*\s*\|\||॥\s*$)")
SENTENCE_END_RE = re.compile(r"[।॥\.?!:;”\"'\)\]]\s*$")


def normalize_devanagari(text: str) -> str:
    """NFC-normalize Devanagari text and collapse noisy OCR whitespace."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def devanagari_char_count(text: str) -> int:
    return len(_DEVANAGARI_RE.findall(text))


def devanagari_ratio(text: str) -> float:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    deva = sum(1 for c in non_ws if "\u0900" <= c <= "\u097f")
    return deva / float(len(non_ws))


def extract_devanagari_words(text: str) -> list[str]:
    return _DEVANAGARI_WORD_RE.findall(unicodedata.normalize("NFC", text))


def is_page_number_only(text: str) -> bool:
    return bool(PAGE_NUM_RE.match(text.strip()))


def is_chapter_heading(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned or len(cleaned) > 120:
        return False
    return bool(CHAPTER_HEADING_RE.match(cleaned))


def looks_like_verse(text: str, avg_line_width_ratio: float | None = None) -> bool:
    """Heuristic detector for Sanskrit shlokas, Hindi dohas, chaupais, and mantras."""
    cleaned = text.strip()
    if not cleaned:
        return False

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if VERSE_END_MARKER_RE.search(cleaned):
        # Double danda is a very strong indicator of Sanskrit/Hindi metered verse
        if len(lines) <= 12 and len(cleaned) <= 800:
            return True

    # Short multi-line stanza with single/double dandas at line ends (e.g., doha/chaupai couplets).
    # Note: In Hindi prose, a single `।` at the end of the last line is a normal sentence period,
    # so require >= 2 danda-terminated lines (or a double-danda `॥` checked above).
    if 2 <= len(lines) <= 8:
        danda_lines = sum(1 for ln in lines if ln.endswith(("।", "॥", "|", "||")))
        short_lines = sum(1 for ln in lines if len(ln) <= 68)
        if danda_lines >= 2 and short_lines >= len(lines) - 1:
            if avg_line_width_ratio is None or avg_line_width_ratio < 0.78:
                return True

    return False


def looks_garbled_ocr(text: str) -> bool:
    """Detect broken/corrupted OCR output that should trigger local VLM repair."""
    cleaned = text.strip()
    if not cleaned:
        return True
    non_ws = [c for c in cleaned if not c.isspace()]
    if len(non_ws) < 3:
        return False

    # High ratio of unusual punctuation/symbols indicates failed OCR
    weird = sum(
        1
        for c in non_ws
        if not (
            ("\u0900" <= c <= "\u097f")
            or c.isalnum()
            or c in ".,;:?!-'\"()[]—–।॥|/\n"
        )
    )
    if (weird / len(non_ws)) > 0.25:
        return True

    # Isolated combining vowel signs (matras) at start of words indicate broken Devanagari OCR
    broken_matra = re.findall(r"(?:^|\s)[\u093e-\u094d\u0901-\u0903]", cleaned)
    if len(broken_matra) >= 3:
        return True

    return False


def ends_sentence(text: str) -> bool:
    return bool(SENTENCE_END_RE.search(text.strip()))


def normalize_digits(text: str) -> str:
    return text.translate(_DEVANAGARI_DIGITS)
