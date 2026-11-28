"""Stage 6: PII redaction (<PHONE>, <EMAIL>, <AADHAAR> with Verhoeff checksum, <PAN>)."""

from __future__ import annotations

import re

# Verhoeff multiplication, permutation, and inverse tables for Aadhaar checksum validation
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def is_valid_verhoeff(digits: str) -> bool:
    """Validate 12-digit Aadhaar number via Verhoeff checksum (first digit 2-9, non-uniform)."""
    if len(digits) != 12 or not digits.isdigit() or digits[0] in ("0", "1") or len(set(digits)) == 1:
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9_%+-])"
)

# 12-digit Aadhaar (bare or 4-4-4 separated by space/hyphen), bounded so longer numbers aren't sliced
AADHAAR_CANDIDATE_RE = re.compile(
    r"(?<![\d.])([2-9]\d{3}(?:[\s-]\d{4}){2}|[2-9]\d{11})(?![\d.])"
)

# Indian PAN: 5 uppercase letters, 4 digits, 1 uppercase letter
PAN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Za-z0-9])")

# Indian mobile numbers (+91 / 0 optional, starting 6-9, 10 digits, optional space/hyphen after 5th digit)
# plus explicit +91 / 0-STD landline numbers with separator. Bounded so decimals/IDs survive.
PHONE_RE = re.compile(
    r"(?<![\d.])(?:"
    r"(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}"
    r"|"
    r"(?:\+91[\s-]|0\d{2,4}[\s-])\d{6,8}"
    r")(?![\d.])"
)


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """
    Redact emails, Verhoeff-valid Aadhaar numbers, PANs, and Indian phone numbers.
    Returns (redacted_text, counts_by_type).
    """
    counts = {"email": 0, "aadhaar": 0, "pan": 0, "phone": 0}

    def _sub_email(m: re.Match[str]) -> str:
        counts["email"] += 1
        return "<EMAIL>"

    def _sub_aadhaar(m: re.Match[str]) -> str:
        digits = re.sub(r"[\s-]", "", m.group(0))
        if is_valid_verhoeff(digits):
            counts["aadhaar"] += 1
            return "<AADHAAR>"
        return m.group(0)

    def _sub_pan(m: re.Match[str]) -> str:
        counts["pan"] += 1
        return "<PAN>"

    def _sub_phone(m: re.Match[str]) -> str:
        counts["phone"] += 1
        return "<PHONE>"

    # Order matters: emails and 12-digit Aadhaar before 10-digit phone numbers
    text = EMAIL_RE.sub(_sub_email, text)
    text = AADHAAR_CANDIDATE_RE.sub(_sub_aadhaar, text)
    text = PAN_RE.sub(_sub_pan, text)
    text = PHONE_RE.sub(_sub_phone, text)
    return text, counts
