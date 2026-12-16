"""
security_redaction.py
Secret, OTP, Token, Credential, and PII Redaction Guard (OpenUltron-inspired).

Scrubs API keys, PEM keys, JWTs, OAuth tokens, GitHub/AWS/Slack/Telegram secrets,
labelled passwords/PINs, OTP codes, Luhn-validated payment cards, and sensitive
local env secrets before content reaches logs or external model requests.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any, Dict, List

HIDDEN = "[hidden]"

_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(-----END [A-Z ]*PRIVATE KEY-----|$)", re.S),
    re.compile(r"\b(?:sk|rk|pk)-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bnvapi-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|github_pat)_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bxox[abpr]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\b\d{8,10}:AA[A-Za-z0-9_-]{30,}"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
)

_LABELLED_SECRET = re.compile(
    r"(?i)\b(password|passcode|passwd|pwd|pin|cvv|cvc|secret|api[ _-]?key|access[ _-]?token|auth[ _-]?token)"
    r"(\s*(?:is|:|=|-)\s*)(\S+)"
)

_OTP = re.compile(
    r"(?i)\b(otp|one[- ]time|verification|security|login|sign[- ]?in|auth\w*|confirmation)\b"
    r"([^.\n\d]{0,40}?)\b(\d{4,8})\b"
)

_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total, alt = total + d, not alt
    return total % 10 == 0


def _env_secrets() -> List[str]:
    markers = ("KEY", "TOKEN", "PASSWORD", "SECRET", "_ICS")
    return sorted(
        {
            v.strip()
            for k, v in os.environ.items()
            if any(m in k.upper() for m in markers) and len(v.strip()) >= 8
        },
        key=len,
        reverse=True,
    )


def redact(text: Any) -> str:
    """Scrub secrets, OTP codes, payment cards, and private keys from text."""
    s = "" if text is None else str(text)
    if not s:
        return s
    for val in _env_secrets():
        s = s.replace(val, HIDDEN)
    for pat in _PATTERNS:
        s = pat.sub(HIDDEN, s)
    s = _LABELLED_SECRET.sub(lambda m: f"{m.group(1)}{m.group(2)}{HIDDEN}", s)
    s = _OTP.sub(lambda m: f"{m.group(1)}{m.group(2)}{HIDDEN}", s)

    def _mask_card(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return HIDDEN if 13 <= len(digits) <= 19 and _luhn(digits) else m.group(0)

    return _CARD.sub(_mask_card, s)


def looks_secret(text: Any) -> bool:
    s = "" if text is None else str(text)
    return redact(s) != s


def hash_id(value: str) -> str:
    if not value:
        return ""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def redact_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, str):
            out[k] = redact(v)
        elif isinstance(v, dict):
            out[k] = redact_dict(v)
        elif isinstance(v, list):
            out[k] = [redact(x) if isinstance(x, str) else x for x in v]
        else:
            out[k] = v
    return out
