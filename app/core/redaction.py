"""PII / secret redaction (docs/ARCHITECTURE.md §3.2 step 1, §3.7).

`redact` masks e-mail addresses, phone numbers, IPv4 addresses and secrets such as
``password: hunter2`` / ``pwd=abc`` / ``token abc123``. It is idempotent (placeholders are
never re-matched) and returns "" for None. Patterns are deliberately conservative so that
ticket vocabulary such as "P1", "v2.3", "INC000123", "2026-11-30" or "password expired"
is left untouched.
"""
from __future__ import annotations

import re

EMAIL_TOKEN = "[EMAIL]"
PHONE_TOKEN = "[PHONE]"
IP_TOKEN = "[IP]"
SECRET_TOKEN = "[SECRET]"

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")

_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
# Not preceded/followed by a digit or a dot-digit, so "1.2.3.4.5" or version strings stay intact.
_IPV4_RE = re.compile(rf"(?<![\d.]){_OCTET}(?:\.{_OCTET}){{3}}(?:/\d{{1,2}})?(?![\d]|\.\d)")

_PHONE_RE = re.compile(
    r"(?<![\w+])(?:"
    # international: +44 20 7946 0958, +1-555-123-4567, +919876543210
    r"\+\d{1,3}(?:[\s.-]?\(?\d{1,4}\)?){2,5}"
    r"|"
    # North-American style: (555) 123-4567, 555-123-4567, 555.123.4567, 555 123 4567
    r"\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}"
    r")(?![\w-])",
)

_SECRET_KEYS = (
    r"password|passwd|passphrase|pwd|passcode|pin|otp|token|access[_ -]?token|api[_ -]?key"
    r"|secret|client[_ -]?secret|access[_ -]?key|bearer"
)
# Explicit assignment ("password: x", "pwd=x", "token = x"): always redact the value.
_SECRET_ASSIGN_RE = re.compile(
    rf"\b({_SECRET_KEYS})(\s*[:=]\s*)(?!\[)([^\s,;]+)", re.IGNORECASE
)
# Whitespace form ("token abc123", "password is Summer2024!", "Bearer eyJ..."): only redact
# when the value looks like a secret (has a digit/symbol, or is a long opaque string), so
# "password expired" / "token refresh" / "PIN reset" are not touched.
_SECRET_WS_RE = re.compile(
    rf"\b({_SECRET_KEYS})(\s+(?:is\s+|was\s+)?)(?!\[)"
    r"((?=[^\s,;]*[\d!@#$%^&*_+=~?])[^\s,;]{4,}|[A-Za-z0-9_\-.]{20,})",
    re.IGNORECASE,
)


def _secret_sub(m: re.Match) -> str:
    return f"{m.group(1)}{m.group(2)}{SECRET_TOKEN}"


def redact(text: str | None) -> str:
    """Return `text` with PII and secrets masked. None -> ""."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return text
    out = _SECRET_ASSIGN_RE.sub(_secret_sub, text)
    out = _SECRET_WS_RE.sub(_secret_sub, out)
    out = _EMAIL_RE.sub(EMAIL_TOKEN, out)
    out = _IPV4_RE.sub(IP_TOKEN, out)
    out = _PHONE_RE.sub(PHONE_TOKEN, out)
    return out


def redact_fields(record: dict, fields: tuple[str, ...] = ("title", "description", "symptoms", "resolution_notes")) -> dict:
    """Return a shallow copy of `record` with the given free-text fields redacted (missing/None kept)."""
    out = dict(record)
    for f in fields:
        if out.get(f) is not None:
            out[f] = redact(out[f])
    return out
