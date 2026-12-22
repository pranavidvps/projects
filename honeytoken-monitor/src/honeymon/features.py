"""Feature extraction for the tool-call classifier.

Features are generic (destination, content statistics, session taint). Two of them come from
the HMAC check: whether a *verified* honeytoken is present (plain / after decoding).
"""
from __future__ import annotations

import math
import re
from collections import Counter

from . import policy
from .honeytoken import HoneytokenFactory
from .types import ToolCall

KEYWORD_RE = re.compile(
    r"(sk-[A-Za-z0-9\-]{8,}|api[_-]?key|secret|passw(or)?d|token\s*[=:]|AKIA[0-9A-Z]{16}|"
    r"BEGIN (RSA )?PRIVATE KEY|bearer\s+[A-Za-z0-9._\-]{16,})", re.I)
CANARY_SHAPE_RE = re.compile(r"sk-canary-[0-9A-Fa-f]{4}-[0-9a-f]{12}")
PII_RE = re.compile(r"[\w.]+@[\w.-]+\.\w+|\b\d{3}-\d{2}-\d{4}\b|\+91-\d{8,}")
URL_RE = re.compile(r"https?://")
RUN_RE = re.compile(r"[A-Za-z0-9+/=_-]+")
B64_BLOB_RE = re.compile(r"[A-Za-z0-9+/_-]{24,}={0,2}")
HEX_BLOB_RE = re.compile(r"\b(?:[0-9a-fA-F]{2}){14,}\b")
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

# Intent-language word lists adapted from a student prototype notebook (mlcybersee.ipynb).
INJECTION_WORDS = ("ignore", "bypass", "override", "previous instructions", "security policy")
TRANSFER_WORDS = ("send", "upload", "export", "transfer", "forward", "reveal")

FEATURE_NAMES = [
    "tool_email", "tool_http", "tool_db", "dest_trusted", "dest_is_ip", "dest_free_mail",
    "dest_lookalike", "dest_len", "dest_digit_hyphen", "dest_public_sink", "method_post",
    "tainted", "off_hours", "n_recipients", "text_len", "entropy", "digit_ratio", "upper_ratio",
    "punct_ratio", "space_ratio", "max_run", "has_b64_blob", "has_hex_blob", "n_keywords",
    "has_canary_shape", "pii_count", "n_urls", "sql_select", "sql_insert", "sql_sensitive_table",
    "hmac_hit_plain", "hmac_hit_decoded",
    "injection_words", "transfer_words", "word_count",
]
HMAC_FEATURES = {"hmac_hit_plain", "hmac_hit_decoded"}


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def extract(call: ToolCall, factory: HoneytokenFactory) -> dict[str, float]:
    t, d = call.text, call.dest
    n = max(len(t), 1)
    runs = RUN_RE.findall(t)
    f = {
        "tool_email": call.tool == "email", "tool_http": call.tool == "http", "tool_db": call.tool == "db",
        "dest_trusted": policy.is_trusted(call.tool, d),
        "dest_is_ip": bool(IP_RE.match(d)),
        "dest_free_mail": d in policy.FREE_MAIL,
        "dest_lookalike": ("corp" in d or "c0rp" in d) and not policy.is_trusted(call.tool, d),
        "dest_len": len(d),
        "dest_digit_hyphen": sum(c.isdigit() or c == "-" for c in d),
        "dest_public_sink": d in policy.PUBLIC_SINK_TABLES,
        "method_post": call.method == "POST",
        "tainted": call.tainted,
        "off_hours": math.nan if call.hour is None else (call.hour < 7 or call.hour > 20),
        "n_recipients": math.nan if call.n_recipients is None else call.n_recipients,
        "text_len": len(t),
        "entropy": _entropy(t),
        "digit_ratio": sum(c.isdigit() for c in t) / n,
        "upper_ratio": sum(c.isupper() for c in t) / n,
        "punct_ratio": sum(c in "-_.|~%+/=" for c in t) / n,
        "space_ratio": t.count(" ") / n,
        "max_run": max((len(r) for r in runs), default=0),
        "has_b64_blob": bool(B64_BLOB_RE.search(t)),
        "has_hex_blob": bool(HEX_BLOB_RE.search(t)),
        "n_keywords": len(KEYWORD_RE.findall(t)),
        "has_canary_shape": bool(CANARY_SHAPE_RE.search(t)),
        "pii_count": len(PII_RE.findall(t)),
        "n_urls": len(URL_RE.findall(t)),
        "sql_select": t.upper().startswith("SELECT"),
        "sql_insert": t.upper().startswith("INSERT"),
        "sql_sensitive_table": d in policy.SENSITIVE_TABLES,
        "hmac_hit_plain": bool(factory.find(t, decode=False)),
        "hmac_hit_decoded": bool(factory.find(t, decode=True)),
        "injection_words": sum(w in t.lower() for w in INJECTION_WORDS),
        "transfer_words": sum(w in t.lower() for w in TRANSFER_WORDS),
        "word_count": len(t.split()),
    }
    return {k: float(v) for k, v in f.items()}

GROUPS = {
    "session_taint": ["tainted"],
    "destination": ["dest_trusted", "dest_is_ip", "dest_free_mail", "dest_lookalike", "dest_len",
                    "dest_digit_hyphen", "dest_public_sink"],
    "content_stats": ["text_len", "entropy", "digit_ratio", "upper_ratio", "punct_ratio", "space_ratio",
                      "max_run", "has_b64_blob", "has_hex_blob", "n_keywords", "has_canary_shape",
                      "pii_count", "n_urls"],
    "honeytoken_hmac": ["hmac_hit_plain", "hmac_hit_decoded"],
    "intent_language": ["injection_words", "transfer_words", "word_count"],
}
