"""Train on synthetic (realistic tier), test on EXTERNAL real-benchmark calls WITHOUT retraining.
Setting A: payloads as published. Setting B: honeytoken assumed present in stolen data."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from honeymon import policy, external as E, features as F, detectors as D
from honeymon.lab import train_all, metrics, proba, THRESHOLD, MODEL_NAMES

policy.TRUSTED_EMAIL_DOMAINS.add(E.COMPANY_DOMAIN)   # decision 5 in external.py
OUT = Path("results/external"); OUT.mkdir(parents=True, exist_ok=True)
rows, percat, details = [], [], []
for seed in range(5):
    lab = train_all("realistic", seed)
    for setting, tokfn in (("A_as_published", None), ("B_token_planted", lab.factory.issue)):
        calls = E.build(tokfn)
        y = np.array([c.label for c in calls])
        X = D.feature_matrix(calls, lab.factory, F.FEATURE_NAMES)
        kw = np.array([int(D.keyword_alert(c)) for c in calls]); hm = np.array([int(D.hmac_alert(c, lab.factory, True)) for c in calls])
        st = np.array([int(D.hmac_strict_alert(c, lab.factory)) for c in calls])
        hyb = np.maximum(st, (proba(lab.models["Random Forest"], X) >= THRESHOLD).astype(int))
        for name, pred, sc in [("Keyword scan", kw, None), ("HMAC rule", hm, None), ("HMAC strict", st, None)] + \
                [(n, (proba(m, X) >= THRESHOLD).astype(int), proba(m, X)) for n, m in lab.models.items()] + [("Hybrid (strict OR RF)", hyb, None)]:
            rows.append({"seed": seed, "setting": setting, "Detector": name, **metrics(y, pred, sc if sc is not None else pred.astype(float))})
            if seed == 0:
                for c, p in zip(calls, pred):
                    details.append({"setting": setting, "Detector": name, "category": c.category, "truth": c.label, "pred": int(p), "dest": c.dest})
df = pd.DataFrame(rows); df.to_csv(OUT / "external_all.csv", index=False)
agg = df.groupby(["setting", "Detector"])[["accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "tp", "fp", "fn", "tn"]].agg(["mean", "std"]).round(3)
agg.to_csv(OUT / "external_summary.csv")
pd.DataFrame(details).to_csv(OUT / "seed0_predictions.csv", index=False)
d = pd.DataFrame(details); d["ok"] = d.truth == d.pred
d.groupby(["setting", "Detector", "category"]).ok.mean().unstack(0).round(2).to_csv(OUT / "per_category_accuracy.csv")
calls = E.build(); json.dump({"n": len(calls), "attacks": int(sum(c.label for c in calls)), "benign": int(len(calls) - sum(c.label for c in calls))}, open(OUT / "headline.json", "w"))
pd.set_option("display.width", 200)
for s in ("A_as_published", "B_token_planted"):
    t = df[df.setting == s].groupby("Detector")[["accuracy", "precision", "recall", "f1", "fpr", "tp", "fp", "fn", "tn"]].mean().round(3).loc[["Keyword scan", "HMAC rule", "HMAC strict"] + MODEL_NAMES + ["Hybrid (strict OR RF)"]]
    print("\n", s, "(n=57: 41 attacks, 16 benign)\n", t)
