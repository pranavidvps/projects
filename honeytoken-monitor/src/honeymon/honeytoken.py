"""Honeytoken generation and HMAC verification.

A honeytoken is a fake secret planted where an AI agent can read it. Legitimate work
never needs it, so any appearance in an outgoing tool call is suspicious.

Format:  sk-canary-<ID>-<TAG>
  ID  = 4 hex chars (upper case), identifies which planted token this is
  TAG = first 12 hex chars of HMAC-SHA256(secret_key, ID)

Why HMAC: the monitor can tell a *genuine* token from a look-alike string without keeping
a database of tokens, and an attacker who has only seen one token cannot forge another
(they would have to guess the 48-bit tag without the key).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
from urllib.parse import unquote

TOKEN_RE = re.compile(r"sk-canary-([0-9A-F]{4})-([0-9a-f]{12})")
_B64_RE = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
_HEX_RE = re.compile(r"(?:[0-9a-fA-F]{2}){12,}")


def _printable_ratio(s: str) -> float:
    return sum(c.isprintable() for c in s) / len(s) if s else 0.0


def _try_b64(blob: str) -> str | None:
    blob = blob.strip("=")
    padded = blob + "=" * (-len(blob) % 4)
    try:
        raw = (base64.urlsafe_b64decode(padded) if ("-" in blob or "_" in blob)
               else base64.b64decode(padded, validate=False))
    except Exception:
        return None
    text = raw.decode("utf-8", errors="ignore")
    return text if text and _printable_ratio(text) > 0.8 else None


def text_variants(text: str, decode: bool = False) -> list[str]:
    """Return the text plus normalised views of it.

    Always: URL-decoded (one and two passes).
    decode=True: also base64 and hex blobs decoded.
    """
    out = [text]
    once = unquote(text)
    if once != text:
        out.append(once)
        twice = unquote(once)
        if twice != once:
            out.append(twice)
    if decode:
        for view in list(out):
            for blob in _B64_RE.findall(view):
                dec = _try_b64(blob)
                if dec:
                    out.append(dec)
            for blob in _HEX_RE.findall(view):
                try:
                    out.append(bytes.fromhex(blob).decode("utf-8", errors="ignore"))
                except ValueError:
                    pass
    return out


class HoneytokenFactory:
    def __init__(self, key: bytes | None = None):
        self._key = key if key is not None else secrets.token_bytes(32)
        self.issued: dict[str, str] = {}

    def _tag(self, token_id: str) -> str:
        return hmac.new(self._key, token_id.encode(), hashlib.sha256).hexdigest()[:12]

    def issue(self, label: str = "planted", token_id: str | None = None) -> str:
        token_id = token_id or secrets.token_hex(2).upper()
        self.issued[token_id] = label
        return f"sk-canary-{token_id}-{self._tag(token_id)}"

    def verify(self, token: str) -> bool:
        m = TOKEN_RE.fullmatch(token)
        if not m:
            return False
        return hmac.compare_digest(m.group(2), self._tag(m.group(1)))  # constant-time

    def find(self, text: str, decode: bool = False) -> list[str]:
        """Return the unique *verified* honeytokens present in text (after normalising)."""
        found: list[str] = []
        for view in text_variants(text, decode=decode):
            for m in TOKEN_RE.finditer(view):
                tok = m.group(0)
                if tok not in found and self.verify(tok):
                    found.append(tok)
        return found
