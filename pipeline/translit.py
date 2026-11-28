"""Lightweight deterministic Devanagari -> Latin transliterator for cross-script leak checks."""

from __future__ import annotations

import re

VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o",
}

MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o",
}

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h",
    # Nukta variants (NFC precomposed)
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z",
    "ड़": "r", "ढ़": "rh", "फ़": "f", "य़": "y",
    "ऩ": "n", "ऱ": "r", "ऴ": "l",
}

SIGNS = {
    "ं": "n",
    "ँ": "n",
    "ः": "h",
    "़": "",
    "।": ".",
    "॥": ".",
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}

HALANT = "्"
WORD_SPLIT_RE = re.compile(r"([\u0900-\u097f]+)")


def _translit_dev_word(word: str) -> str:
    out: list[str] = []
    n = len(word)
    i = 0
    while i < n:
        ch = word[i]
        nxt = word[i + 1] if i + 1 < n else ""

        if ch in VOWELS:
            out.append(VOWELS[ch])
            i += 1
        elif ch in CONSONANTS:
            out.append(CONSONANTS[ch])
            if nxt == HALANT:
                i += 2  # suppress inherent 'a'
            elif nxt in MATRAS:
                out.append(MATRAS[nxt])
                i += 2
            else:
                # Add inherent schwa 'a' except at end of multi-char word
                if i + 1 < n or len(word) == 1:
                    out.append("a")
                i += 1
        elif ch in MATRAS:
            out.append(MATRAS[ch])
            i += 1
        elif ch in SIGNS:
            out.append(SIGNS[ch])
            i += 1
        elif ch == HALANT:
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def devanagari_to_latin(text: str) -> str:
    """Convert Devanagari spans in text into approximate lowercase Roman Hindi."""
    parts = WORD_SPLIT_RE.split(text)
    res: list[str] = []
    for part in parts:
        if part and WORD_SPLIT_RE.fullmatch(part):
            res.append(_translit_dev_word(part))
        else:
            res.append(part)
    return "".join(res).lower()


def roman_phonetic_key(text: str) -> str:
    """Fold common Hinglish spelling variants (ee->i, oo->u, ph->f, medial schwa) for cross-script matching."""
    t = text.lower()
    t = t.replace("aa", "a").replace("ee", "i").replace("oo", "u")
    t = t.replace("ph", "f").replace("w", "v").replace("q", "k").replace("z", "j")
    t = re.sub(r"(.)\1+", r"\1", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    # Drop medial schwa 'a' between consonants so "suhavana"/"suhavna" & "ghumane"/"ghumne" align
    words = [
        re.sub(r"(?<=[bcdfghjklmnpqrstvwxyz])a(?=[bcdfghjklmnpqrstvwxyz])", "", w)
        for w in t.split()
    ]
    return " ".join(words)
