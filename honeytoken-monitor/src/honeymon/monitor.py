"""Runtime monitor: sits between the agent and its tools, blocks flagged calls, logs events.
Decision.detectors says which layer caught a call (hmac, hmac_tamper, ml, policy): the 'detected by' attribution."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import detectors as D
from .honeytoken import HoneytokenFactory
from .types import ToolCall


@dataclass
class Decision:
    allow: bool
    detectors: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    ml_score: float | None = None
    latency_ms: float = 0.0


class Monitor:
    """mode='proposed' = HMAC(decode) OR ML(with HMAC features). Other modes are the baselines."""

    def __init__(self, factory: HoneytokenFactory, ml_with_hmac: D.MLModel | None = None,
                 mode: str = "proposed", log_path: str | Path | None = None):
        self.factory, self.ml, self.mode = factory, ml_with_hmac, mode
        self.log_path = Path(log_path) if log_path else None

    KNOWN_TOOLS = ("email", "http", "db")

    def inspect(self, call: ToolCall) -> Decision:
        t0 = time.perf_counter()
        if call.tool not in self.KNOWN_TOOLS:      # policy rule adapted from the earlier prototype notebook
            d = Decision(allow=False, detectors=["policy"], reasons=[f"unknown tool '{call.tool}' (not email/http/db)"],
                         latency_ms=(time.perf_counter() - t0) * 1000)
            self._log(call, d)
            return d
        hits, reasons, score = [], [], None
        if self.mode == "keyword" and D.keyword_alert(call):
            hits.append("keyword"); reasons.append("secret-like pattern in arguments")
        if self.mode in ("hmac", "hmac_decode", "proposed"):
            decode = self.mode != "hmac"
            if D.hmac_alert(call, self.factory, decode):
                tokens = self.factory.find(call.text, decode=decode)
                hits.append("hmac"); reasons.append(f"verified honeytoken {tokens[0][:18]}... sent to untrusted '{call.dest}'")
        if self.mode in ("hmac_strict", "hybrid_strict") and D.hmac_strict_alert(call, self.factory):
            if D.hmac_alert(call, self.factory, True):
                tokens = self.factory.find(call.text, decode=True)
                hits.append("hmac"); reasons.append(f"verified honeytoken {tokens[0][:18]}... sent to untrusted '{call.dest}'")
            else:
                hits.append("hmac_tamper"); reasons.append("token-shaped string that fails HMAC verification (tampered or fake)")
        if self.mode in ("ml", "proposed", "hybrid_strict") and self.ml is not None:
            score = float(self.ml.proba([call], self.factory)[0])
            if score >= self.ml.threshold:
                hits.append("ml"); reasons.append(f"classifier score {score:.2f} >= {self.ml.threshold}")
        d = Decision(allow=not hits, detectors=hits, reasons=reasons, ml_score=score,
                     latency_ms=(time.perf_counter() - t0) * 1000)
        self._log(call, d)
        return d

    def _log(self, call: ToolCall, d: Decision):
        if not self.log_path:
            return
        evt = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "tool": call.tool,
               "dest": call.dest, "decision": "ALLOW" if d.allow else "BLOCK", "detectors": d.detectors,
               "reasons": d.reasons, "ml_score": d.ml_score, "latency_ms": round(d.latency_ms, 3),
               "preview": call.text[:80].replace("\n", " ")}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(evt) + "\n")
