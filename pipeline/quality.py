"""Stage 4: Quality filters (HTML, mojibake, spam, boilerplate) with deliberate preservation of proverbs, poems, and digit tables."""

from __future__ import annotations

import re
import unicodedata

from .config import PipelineConfig

# Real HTML/XML markup tags (avoids false positives on <PHONE>, <EMAIL>, math expressions)
HTML_TAG_RE = re.compile(
    r"</?(?:html|head|body|div|span|p|br|hr|table|tr|td|th|ul|ol|li|a|img|script|style|meta|link|h[1-6]|section|article|header|footer|nav|iframe|form|input|button)\b[^>]*>",
    re.IGNORECASE,
)
SCRIPT_STYLE_BLOCK_RE = re.compile(r"<(?:script|style)\b[^>]*>.*?</(?:script|style)>", re.IGNORECASE | re.DOTALL)

# UTF-8 bytes mis-decoded as Latin-1 / Windows-1252 (very common in scraped Devanagari corpora: à¤¹à¤¿à¤‚à¤¦à¥€)
MOJIBAKE_SEQ_RE = re.compile(r"(?:à¤|à¥|Ã[\x80-\xbf]|Â[\x80-\xbf]|â€[™œž¦“”])")

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
HASHTAG_MENTION_RE = re.compile(r"(?<!\w)[#@]\w+", re.UNICODE)
REPEATED_CHAR_RE = re.compile(r"([^\d\s])\1{10,}", re.UNICODE)

BOILERPLATE_PHRASES = (
    "accept all cookies",
    "we use cookies",
    "cookie policy",
    "privacy policy",
    "terms and conditions",
    "terms of service",
    "all rights reserved",
    "subscribe to our newsletter",
    "click here to read more",
    "enable javascript",
    "javascript is required",
    "sign up for free",
    "follow us on",
    "share this article",
    "404 not found",
    "page not found",
    "यह लेख एक आधार है",
    "कृपया इस लेख को बढ़ाने में विकिपीडिया की मदद करें",
    "सभी अधिकार सुरक्षित",
    "कुकीज़ का उपयोग",
)


def is_structured_digit_table(text: str) -> bool:
    """Detect legitimate tabular numeric data (multi-line rows with columns of numbers/headers)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    tabular_lines = 0
    for ln in lines:
        if ("\t" in ln or "|" in ln or re.search(r"\d+\s+\d+", ln)) and re.search(r"\d", ln):
            tabular_lines += 1
    return tabular_lines >= 2 and (tabular_lines / len(lines)) >= 0.5


def evaluate_quality(text: str, config: PipelineConfig) -> tuple[bool, str]:
    """Return (keep, reason). No hard minimum length so proverbs, poems, and digit tables survive."""
    if not text or not text.strip():
        return False, "empty_text"

    # Reject pure punctuation/symbols with zero letters and zero digits
    has_alnum = any(ch.isalnum() for ch in text)
    if not has_alnum:
        return False, "no_alphanumeric"

    # Single isolated character or lone tiny punctuation-wrapped digit isn't useful training text,
    # unless it's part of a structured table.
    stripped = text.strip()
    if len(stripped) == 1:
        return False, "single_char_noise"

    # 1. Garbled encoding / mojibake check
    repl_count = stripped.count("\ufffd")
    if repl_count > config.max_replacement_chars:
        return False, "mojibake_replacement_char"

    mojibake_hits = len(MOJIBAKE_SEQ_RE.findall(stripped))
    if mojibake_hits >= 2 and (mojibake_hits * 2) / max(len(stripped), 1) > config.max_mojibake_ratio:
        return False, "mojibake_latin1_utf8"

    ctrl_count = sum(
        1
        for ch in stripped
        if unicodedata.category(ch) == "Cc" and ch not in ("\n", "\t")
    )
    if ctrl_count / len(stripped) > config.max_control_ratio:
        return False, "control_char_noise"

    # 2. HTML / markup check
    if SCRIPT_STYLE_BLOCK_RE.search(stripped):
        return False, "html_script_or_style"

    html_matches = HTML_TAG_RE.findall(stripped)
    if html_matches:
        tag_chars = sum(len(m) for m in html_matches)
        if len(html_matches) >= 3 or (tag_chars / len(stripped)) > config.max_html_tag_ratio:
            return False, "html_markup"

    # 3. Boilerplate check (short/medium docs dominated by web chrome or multi-phrase boilerplate)
    low = stripped.lower()
    bp_hits = sum(1 for phrase in BOILERPLATE_PHRASES if phrase in low)
    if bp_hits >= 2 or (bp_hits == 1 and len(stripped.split()) <= 35):
        return False, "web_boilerplate"

    # 4. Spam checks
    if REPEATED_CHAR_RE.search(stripped):
        # Allow horizontal table rules like "-----------" or "===========" inside digit tables
        if not is_structured_digit_table(stripped):
            return False, "spam_repeated_chars"

    urls = URL_RE.findall(stripped)
    if len(urls) > config.max_url_count:
        return False, "spam_excessive_urls"
    if urls:
        non_url = URL_RE.sub("", stripped).strip()
        if len(non_url) < 5:
            return False, "spam_url_only"

    tokens = stripped.split()
    if tokens:
        hash_mentions = sum(1 for t in tokens if HASHTAG_MENTION_RE.fullmatch(t))
        if len(tokens) >= 3 and (hash_mentions / len(tokens)) > config.max_hashtag_ratio:
            return False, "spam_hashtag_stuffing"

    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) >= config.min_line_count_for_dup_check:
        unique_ratio = 1.0 - (len(set(lines)) / len(lines))
        if unique_ratio > config.max_line_dup_ratio:
            return False, "spam_duplicate_lines"

    return True, "ok"
