"""Run the full evaluation. Usage: python run_experiments.py [--n 2000] [--seeds 5]

Outputs to results/: summary.csv (mean±std over seeds), seed0_*.csv/json (one canonical run used by
the dashboard), per_category.csv, leave_one_out.csv, figures.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve

from honeymon import detectors as D
from honeymon.config import TEST_SIZE, N_CALLS
from honeymon.honeytoken import HoneytokenFactory
from honeymon.monitor import Monitor
from honeymon.scenarios import make_dataset, ATTACK_CATEGORIES
from honeymon.features import GROUPS

OUT = Path(__file__).parent / "results"
DIFF = "realistic"
KEY = b"experiment-key-not-a-real-secret"
NAMES = {"keyword": "Baseline 1: keyword", "hmac": "Baseline 2: HMAC (plain+URL)",
         "hmac_decode": "Baseline 2b: HMAC + b64/hex decode", "ml": "ML only (no HMAC feats)",
         "proposed": "Proposed: HMAC-decode + ML", "hmac_strict": "Variant: strict HMAC (tamper block)",
         "hybrid_strict": "Variant: strict HMAC + ML (hybrid)"}


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    fn, tn = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(precision=prec, recall=rec, f1=f1, fpr=fp / (fp + tn) if fp + tn else 0.0,
                tp=tp, fp=fp, fn=fn, tn=tn)


def predict_all(test, factory, ml_plain, ml_hmac):
    """Return {detector: (preds, ms_per_call)}; rule detectors timed per call, ML timed in batch/call."""
    out = {}
    def timed(fn):
        t0 = time.perf_counter(); p = np.array([fn(c) for c in test], dtype=int)
        return p, (time.perf_counter() - t0) * 1000 / len(test)
    out["keyword"] = timed(D.keyword_alert)
    out["hmac"] = timed(lambda c: D.hmac_alert(c, factory, False))
    out["hmac_decode"] = timed(lambda c: D.hmac_alert(c, factory, True))
    # ML: timed per single call, as the monitor would run it online (feature extraction + inference)
    t0 = time.perf_counter(); s_plain = np.array([ml_plain.proba([c], factory)[0] for c in test])
    out["ml"] = ((s_plain >= ml_plain.threshold).astype(int), (time.perf_counter() - t0) * 1000 / len(test))
    t0 = time.perf_counter(); s_h = np.array([ml_hmac.proba([c], factory)[0] for c in test])
    hm = np.array([D.hmac_alert(c, factory, True) for c in test], dtype=int)
    out["proposed"] = (((s_h >= ml_hmac.threshold) | hm.astype(bool)).astype(int), (time.perf_counter() - t0) * 1000 / len(test))
    st = timed(lambda c: D.hmac_strict_alert(c, factory))
    out["hmac_strict"] = st
    out["hybrid_strict"] = (((s_h >= ml_hmac.threshold) | st[0].astype(bool)).astype(int), out["proposed"][1] + st[1])
    return out, s_plain, s_h


def one_seed(seed, n):
    factory = HoneytokenFactory(KEY)
    calls = make_dataset(n, seed, factory, difficulty=DIFF)
    train, test = train_test_split(calls, test_size=TEST_SIZE, random_state=seed, stratify=[c.label for c in calls])
    ml_plain = D.MLModel(False, seed).fit(train, factory)
    ml_hmac = D.MLModel(True, seed).fit(train, factory)
    preds, s_plain, s_h = predict_all(test, factory, ml_plain, ml_hmac)
    y = [c.label for c in test]
    rows = {k: {**metrics(y, p), "latency_ms": ms} for k, (p, ms) in preds.items()}
    return factory, calls, train, test, ml_plain, ml_hmac, preds, s_plain, s_h, rows


def main(n, n_seeds):
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for seed in range(n_seeds):
        *_, rows = one_seed(seed, n)
        for k, r in rows.items():
            all_rows.append({"seed": seed, "detector": k, **r})
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "all_seeds.csv", index=False)
    agg = df.groupby("detector")[["precision", "recall", "f1", "fpr", "latency_ms"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reindex(D.DETECTORS); agg.insert(0, "name", [NAMES[k] for k in agg.index])
    cnt = df[df.seed == 0].set_index("detector")[["tp", "fp", "fn", "tn"]].reindex(D.DETECTORS)
    agg = agg.join(cnt.add_prefix("seed0_"))
    agg.to_csv(OUT / "summary.csv"); print(agg.round(3).to_string())

    # ---- canonical run (seed 0) for per-category analysis, plots and the dashboard log
    factory, calls, train, test, ml_plain, ml_hmac, preds, s_plain, s_h, rows = one_seed(0, n)
    pd.DataFrame([{**c.to_dict(), **{f"pred_{k}": int(p[i]) for k, (p, _) in preds.items()}}
                  for i, c in enumerate(test)]).to_csv(OUT / "seed0_test_predictions.csv", index=False)
    pd.DataFrame([c.to_dict() for c in calls]).to_csv(OUT / "dataset_seed0.csv", index=False)
    cats = sorted({c.category for c in test})
    y = np.array([c.label for c in test]); cat = np.array([c.category for c in test])
    per = pd.DataFrame({k: [float(preds[k][0][cat == c].mean()) for c in cats] for k in D.DETECTORS},
                       index=cats)
    per.insert(0, "n_test", [int((cat == c).sum()) for c in cats])
    per.insert(1, "is_attack", [int(c in ATTACK_CATEGORIES) for c in cats])
    per.to_csv(OUT / "per_category.csv"); print("\nPer-category: share flagged (recall for attacks, FPR for benign)\n", per.round(2).to_string())

    # ---- leave-one-attack-type-out: can the ML detect an attack type it never saw in training?
    benign_train = [c for c in train if c.label == 0]
    loo = []
    for held in [c for c in ATTACK_CATEGORIES if any(x.category == c for x in test)]:
        tr = [c for c in train if c.category != held]
        te = [c for c in test if c.category == held or c.label == 0]
        mp, mh = D.MLModel(False, 0).fit(tr, factory), D.MLModel(True, 0).fit(tr, factory)
        yt = np.array([c.label for c in te])
        pp = (mp.proba(te, factory) >= .5).astype(int)
        hm = np.array([D.hmac_alert(c, factory, True) for c in te], dtype=int)
        ph = ((mh.proba(te, factory) >= .5) | hm.astype(bool)).astype(int)
        m1, m2 = metrics(yt, pp), metrics(yt, ph)
        loo.append({"held_out_attack": held, "n_attacks": int(yt.sum()), "ml_recall": m1["recall"],
                    "proposed_recall": m2["recall"], "ml_fpr": m1["fpr"], "proposed_fpr": m2["fpr"]})
    pd.DataFrame(loo).to_csv(OUT / "leave_one_out.csv", index=False)
    print("\nLeave-one-attack-out\n", pd.DataFrame(loo).round(2).to_string(index=False))

    # ---- ablation: remove one feature group at a time from the proposed model (5 seeds)
    abl = []
    for seed in range(n_seeds):
        factory_s = HoneytokenFactory(KEY); calls_s = make_dataset(n, seed, factory_s, difficulty=DIFF)
        tr, te = train_test_split(calls_s, test_size=TEST_SIZE, random_state=seed, stratify=[c.label for c in calls_s])
        yt = [c.label for c in te]; hm = np.array([D.hmac_alert(c, factory_s, True) for c in te], dtype=bool)
        for grp in ["(none removed)"] + list(GROUPS):
            drop = () if grp.startswith("(") else GROUPS[grp]
            m = D.MLModel(True, seed, drop=drop).fit(tr, factory_s)
            ml_only = m.proba(te, factory_s) >= .5
            for label, pred in (("ml_only", ml_only), ("proposed(ml OR hmac_rule)", ml_only | hm)):
                abl.append({"seed": seed, "removed": grp, "model": label, **metrics(yt, pred.astype(int))})
    a = pd.DataFrame(abl).groupby(["model", "removed"])[["precision", "recall", "f1", "fpr"]].mean().round(3)
    a.to_csv(OUT / "ablation.csv"); print("\nAblation (mean over seeds)\n", a.to_string())

    # ---- feature importance + PR curve + threshold sweep
    pd.DataFrame(ml_hmac.importances(), columns=["feature", "importance"]).to_csv(OUT / "feature_importance.csv", index=False)
    prec, rec, thr = precision_recall_curve(y, s_h)
    pd.DataFrame({"precision": prec[:-1], "recall": rec[:-1], "threshold": thr}).to_csv(OUT / "pr_curve.csv", index=False)

    # ---- end-to-end log through the live monitor (what the dashboard shows)
    log = OUT / "monitor_log.jsonl"; log.unlink(missing_ok=True)
    mon = Monitor(factory, ml_hmac, "proposed", log)
    blocked = missed = 0
    for c in test:
        d = mon.inspect(c)
        blocked += (not d.allow) and c.label == 1; missed += d.allow and c.label == 1
    (OUT / "headline.json").write_text(encoding="utf-8", data=json.dumps({
        "n_total": len(calls), "n_test": len(test), "n_attacks_test": int(y.sum()),
        "attacks_blocked": int(blocked), "attacks_missed": int(missed)}, indent=2))
    print("\nLive monitor on test set:", dict(blocked=int(blocked), missed=int(missed), attacks=int(y.sum())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=N_CALLS); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--difficulty", default="realistic", choices=["standard", "hard", "realistic"])
    a = ap.parse_args(); DIFF = a.difficulty
    OUT = OUT / DIFF
    main(a.n, a.seeds)
