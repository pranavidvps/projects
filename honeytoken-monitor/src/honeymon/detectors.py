"""The three approaches compared in the project, plus ablations.

  keyword      Baseline 1: regex for secret-looking strings. Ignores destination.
  hmac         Baseline 2: verified honeytoken (plain + URL-decoded) going to an untrusted destination.
  hmac_decode  Baseline 2b (ablation): as hmac, plus base64/hex decoding.
  ml           Random Forest on generic features, WITHOUT the HMAC features (ablation).
  proposed     hmac_decode OR Random Forest trained WITH the HMAC features.
  hmac_strict  hmac_decode, plus: any token-shaped string that FAILS verification is itself an alert
               (idea from the second prototype notebook: "Invalid or tampered honeytoken" => block).
  hybrid_strict hmac_strict OR Random Forest (with HMAC features); records which layer caught the call.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from . import features as F
from . import honeytoken as H
from . import policy
from .honeytoken import HoneytokenFactory
from .types import ToolCall

DETECTORS = ["keyword", "hmac", "hmac_decode", "ml", "proposed", "hmac_strict", "hybrid_strict"]


def keyword_alert(call: ToolCall) -> bool:
    return bool(F.KEYWORD_RE.search(call.text))


def hmac_alert(call: ToolCall, factory: HoneytokenFactory, decode: bool) -> bool:
    return (not policy.is_trusted(call.tool, call.dest)) and bool(factory.find(call.text, decode=decode))


def tampered_token_present(call: ToolCall, factory: HoneytokenFactory) -> bool:
    """True if the text holds a canary-shaped string that does NOT verify (tampered, fake, wrong case id),
    looking through URL-encoding, base64 and hex. Truncated tokens do not match the shape and are not caught."""
    for view in H.text_variants(call.text, decode=True):
        for m in F.CANARY_SHAPE_RE.finditer(view):
            if not factory.verify(m.group(0)):
                return True
    return False


def hmac_strict_alert(call: ToolCall, factory: HoneytokenFactory) -> bool:
    """Verified token to an untrusted destination (as hmac_decode) OR any tampered/fake token anywhere.
    Trade-off: catches one-character evasion, but raises a false alarm on harmless example keys."""
    return hmac_alert(call, factory, True) or tampered_token_present(call, factory)


def feature_matrix(calls, factory, names):
    rows = [F.extract(c, factory) for c in calls]
    return np.array([[r[n] for n in names] for r in rows], dtype=float)


class MLModel:
    """Random Forest wrapper. `with_hmac=False` drops the honeytoken features (pure-ML ablation)."""

    def __init__(self, with_hmac: bool, seed: int = 0, threshold: float = 0.5, drop=()):
        self.names = [n for n in F.FEATURE_NAMES if (with_hmac or n not in F.HMAC_FEATURES) and n not in drop]
        self.threshold = threshold
        self.rf = make_pipeline(SimpleImputer(strategy="median"),   # fills missing values (hour, recipients)
                                RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                                       random_state=seed, n_jobs=-1))

    def fit(self, calls, factory):
        X = feature_matrix(calls, factory, self.names)
        self.rf.fit(X, [c.label for c in calls])
        self.rf.set_params(randomforestclassifier__n_jobs=1)   # single-call inference without thread-pool overhead
        return self

    def proba(self, calls, factory) -> np.ndarray:
        return self.rf.predict_proba(feature_matrix(calls, factory, self.names))[:, 1]

    def importances(self):
        return sorted(zip(self.names, self.rf[-1].feature_importances_), key=lambda x: -x[1])
