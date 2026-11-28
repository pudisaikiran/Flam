"""Stage 3: Deterministic script + lexicon language identification (hi, hi-Latn, en, other)."""

from __future__ import annotations

import re
import unicodedata

from .config import PipelineConfig

ASCII_WORD_RE = re.compile(r"[a-z]+")

# Unambiguous romanized Hindi function words, pronouns, postpositions, verbs, and Hinglish markers.
# Carefully excludes words that are also common English words (e.g. "main", "par", "do", "the", "is").
HI_LATN_LEXICON: frozenset[str] = frozenset(
    {
        "hai", "hain", "hoon", "hun", "hu", "nahi", "nahin", "nai", "na",
        "kya", "kyu", "kyun", "kyuki", "kyunki", "mein", "hum", "tum", "aap",
        "woh", "wo", "yeh", "ye", "kaise", "kaisa", "kaisi", "kahan", "kaha",
        "kab", "kaun", "kitna", "kitne", "kitni", "bhai", "yaar", "dost",
        "achha", "accha", "acha", "theek", "thik", "bhi", "aur", "lekin",
        "magar", "agar", "toh", "phir", "fir", "abhi", "aaj", "kal", "parso",
        "raha", "rahi", "rahe", "hota", "hoti", "hote", "karna", "karta",
        "karti", "karte", "karo", "karenge", "karega", "kiya", "kar", "gaya",
        "gayi", "gaye", "tha", "thi", "hoga", "hogi", "honge", "wala",
        "wali", "wale", "liye", "saath", "sath", "baad", "pehle", "pahle",
        "bahut", "bohot", "bhot", "zyada", "jyada", "kam", "sab", "kuch",
        "kuchh", "koi", "mera", "meri", "mere", "tera", "teri", "tere",
        "tumhara", "tumhari", "hamara", "hamari", "apna", "apne", "apni",
        "uska", "uski", "uske", "iska", "iski", "iske", "unka", "unki",
        "unke", "baat", "kaam", "paisa", "paise", "samajh", "pata", "chahiye",
        "chaahiye", "sakta", "sakti", "sakte", "bilkul", "matlab", "shukriya",
        "dhanyawad", "namaste", "dekho", "dekh", "suno", "bolo", "bol",
        "chalo", "jao", "aao", "mila", "mili", "mile", "lagta", "lagti",
        "laga", "diya", "diye", "liya", "ka", "ki", "ke", "ko", "se", "ne",
        "pe", "tak", "sirf", "bas", "mat", "jaldi", "arre", "arey", "haan",
        "han", "ji", "batao", "bata", "bolna", "khana", "paani", "pani",
        "zindagi", "duniya", "pyaar", "pyar", "dil", "log", "logon", "desh",
        "sarkar", "samay", "waqt", "subah", "shaam", "raat", "din", "ghar",
        "kahani", "kavita", "shayari", "yaad", "khush", "bura", "badiya",
        "badhiya", "sahi", "galat", "ek", "teen", "char", "paanch", "chhe",
        "saat", "aath", "nau", "das", "hazaar", "lakh", "crore", "yaani",
        "yani", "waise", "aise", "jaise", "jaisa", "jaisi", "kyon", "kyonki",
        "samjhe", "samjha", "padh", "padho", "likho", "likha", "socho",
        "socha", "maano", "dekha", "suna", "bola", "chala", "aaya", "aayi",
        "aaye", "jaata", "jaati", "jaate", "rahta", "rahti", "rehta", "rehti",
        "karde", "karle", "hogaya", "hogayi", "kardiya", "chalega", "chalta",
        "chalti", "banta", "banti", "banaya", "banayi", "milta", "milti",
        "behtar", "zaroor", "zaroori", "jaruri", "khabar", "khabrein",
        "dost", "yaaron", "bhaiya", "didi", "beta", "beti", "maa", "papa",
        "ladka", "ladki", "shehar", "gaon", "bazaar", "bazar", "dukaan",
        "gaadi", "sadak", "safar", "mehnat", "himmat", "umeed", "ummeed",
        "khushi", "dukh", "dard", "ishq", "mohabbat", "shuru", "khatam",
        "ab", "tab", "jab", "yahan", "yaha", "wahan", "waha", "idhar",
        "udhar", "andar", "bahar", "upar", "neeche", "aage", "peeche",
        "beech", "paas", "door", "naya", "nayi", "naye", "purana", "purani",
        "chhota", "chhoti", "bada", "badi", "bade", "acche", "achhe",
    }
)

# Common English function words to prevent single Hindi loanwords from flipping pure English docs
EN_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "the", "and", "that", "this", "with", "from", "they", "have", "were",
        "been", "will", "would", "could", "should", "which", "their", "there",
        "about", "into", "more", "other", "than", "then", "these", "those",
        "what", "when", "where", "while", "because", "although", "however",
    }
)


def _count_scripts(text: str) -> tuple[int, int, int]:
    """Return (devanagari_chars, ascii_latin_letters, other_script_letters)."""
    dev = 0
    lat = 0
    other = 0
    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            # Count Devanagari letters/marks (exclude Devanagari digits 0966-096F & dandas 0964-0965)
            if not (0x0964 <= cp <= 0x096F):
                dev += 1
        elif (65 <= cp <= 90) or (97 <= cp <= 122):
            lat += 1
        elif unicodedata.category(ch).startswith("L"):
            other += 1
    return dev, lat, other


def detect_language(text: str, config: PipelineConfig) -> str:
    """Return exactly one of: 'hi', 'hi-Latn', 'en', 'other'."""
    if not text:
        return "other"

    dev, lat, other = _count_scripts(text)
    total_letters = dev + lat + other
    if total_letters < config.min_alpha_chars_for_lang:
        return "other"

    dev_ratio = dev / total_letters
    lat_ratio = lat / total_letters
    other_ratio = other / total_letters

    # Hindi in Devanagari (including Devanagari with code-mixed English words)
    if dev >= 2 and dev_ratio >= config.hi_devanagari_ratio:
        return "hi"

    # Non-Devanagari, non-Latin scripts (Tamil, Bengali, Arabic, CJK, etc.)
    if other_ratio > 0.40:
        return "other"

    # Latin-script text: distinguish hi-Latn (Hinglish / romanized Hindi) vs en
    if lat_ratio >= 0.40:
        words = ASCII_WORD_RE.findall(text.lower())
        if not words:
            return "other"

        hi_hits = sum(1 for w in words if w in HI_LATN_LEXICON)
        en_hits = sum(1 for w in words if w in EN_FUNCTION_WORDS)
        hi_ratio = hi_hits / len(words)

        # Short Hinglish utterances (e.g. "kya haal hai", "sab theek hai bhai")
        if len(words) <= 6:
            if hi_hits >= 2 or (hi_hits == 1 and en_hits == 0 and len(words) <= 3):
                return "hi-Latn"
            return "en"

        if hi_hits >= config.hinglish_min_hits and (
            hi_ratio >= config.hinglish_min_ratio or hi_hits >= 4
        ):
            return "hi-Latn"

        return "en"

    return "other"

