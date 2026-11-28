"""Stage 2: Unicode, Devanagari nukta, invisible character, and whitespace normalization."""

from __future__ import annotations

import re
import unicodedata

# Zero-width, BOM, soft-hyphen, bidi, and word-joiner invisible characters
INVISIBLE_CHARS_RE = re.compile(
    "[\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad\u2060\u180e\u202a-\u202e\u2066-\u2069]"
)

# Fancy / non-ASCII spaces mapped to standard ASCII space
UNICODE_SPACES_RE = re.compile("[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")

# Explicit Devanagari nukta canonicalization map (decomposed base + U+093C -> precomposed NFC)
# NFC handles most of these, and this table guarantees canonical behavior across Python/ICU versions.
DEVANAGARI_NUKTA_MAP = {
    "\u0928\u093c": "\u0929",  # न + ़ -> ऩ
    "\u0930\u093c": "\u0931",  # र + ़ -> ऱ
    "\u0933\u093c": "\u0934",  # ळ + ़ -> ऴ
    "\u0915\u093c": "\u0958",  # क + ़ -> क़
    "\u0916\u093c": "\u0959",  # ख + ़ -> ख़
    "\u0917\u093c": "\u095a",  # ग + ़ -> ग़
    "\u091c\u093c": "\u095b",  # ज + ़ -> ज़
    "\u0921\u093c": "\u095c",  # ड + ़ -> ड़
    "\u0922\u093c": "\u095d",  # ढ + ़ -> ढ़
    "\u092b\u093c": "\u095e",  # फ + ़ -> फ़
    "\u092f\u093c": "\u095f",  # य + ़ -> य़
}
NUKTA_DECOMPOSED_RE = re.compile("|".join(re.escape(k) for k in DEVANAGARI_NUKTA_MAP))
DOUBLE_NUKTA_RE = re.compile("\u093c{2,}")

# Normalize common smart punctuation so identical quotes/dashes compare equal
PUNCT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
    }
)

HORIZ_WS_RE = re.compile(r"[ \t\f\v]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
COMPARISON_PUNCT_RE = re.compile(r"[^\w\u0900-\u097f]+", re.UNICODE)


def normalize_text(text: str) -> str:
    """Normalize text for consistent comparison and clean corpus storage."""
    if not text:
        return ""

    # 1. Strip invisible / zero-width characters
    text = INVISIBLE_CHARS_RE.sub("", text)

    # 2. Collapse repeated nukta marks before NFC, then apply NFC + explicit nukta map
    text = DOUBLE_NUKTA_RE.sub("\u093c", text)
    text = unicodedata.normalize("NFC", text)
    text = NUKTA_DECOMPOSED_RE.sub(lambda m: DEVANAGARI_NUKTA_MAP[m.group(0)], text)

    # 3. Normalize smart punctuation and Unicode whitespace
    text = text.translate(PUNCT_TRANSLATION)
    text = UNICODE_SPACES_RE.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 4. Collapse horizontal whitespace per line and excessive blank lines
    lines = [HORIZ_WS_RE.sub(" ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = MULTI_NEWLINE_RE.sub("\n\n", text).strip()
    return text


def normalize_for_comparison(text: str) -> str:
    """Aggressive comparison key (lowercased, punctuation-stripped) for leak/dup checks."""
    norm = normalize_text(text).lower()
    # Fold precomposed nukta consonants to base + strip nukta for forgiving comparison
    decomposed = unicodedata.normalize("NFD", norm).replace("\u093c", "")
    folded = unicodedata.normalize("NFC", decomposed)
    return COMPARISON_PUNCT_RE.sub(" ", folded).strip()

