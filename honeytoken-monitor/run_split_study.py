"""Which hold-out ratio estimates performance best here: 70/30 or 80/20?

DECISION RULE (written before running, so the result cannot be steered):
  For each of 10 data seeds, generate the realistic dataset, then for each of the 5 models compute
    F1 on a stratified 70/30 split, F1 on a stratified 80/20 split, and a 10-fold stratified CV F1
    (the reference: it trains on 90% of the data, closest to the final model trained on everything).
  For each ratio, error = sqrt(bias^2 + std^2) of test-F1 against the reference, averaged over models
  (bias = mean test F1 - mean reference F1; std = std of test F1 over the 10 seeds).
  Pick the ratio with the smaller error. If they differ by less than 0.002, pick 80/20 (more training data).
Outputs: results/split_study.csv and results/split_study.json
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.base import clone
from honeymon.honeytoken import HoneytokenFactory
from honeymon.config import N_CALLS
from honeymon.scenarios import make_dataset
from honeymon import features as F, detectors as D
from honeymon.lab import make_models, metrics, proba, THRESHOLD

rows = []
for seed in range(10):
    fac = HoneytokenFactory(b"split-study"); calls = make_dataset(N_CALLS, seed, fac, difficulty="realistic")
    X = D.feature_matrix(calls, fac, F.FEATURE_NAMES); y = np.array([c.label for c in calls])
    for name, m in make_models(seed).items():
        r = {"seed": seed, "model": name}
        for ts in (0.3, 0.2):
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, random_state=seed, stratify=y)
            mm = clone(m).fit(Xtr, ytr); r[f"f1_{int((1-ts)*100)}_{int(ts*100)}"] = metrics(yte, (proba(mm, Xte) >= THRESHOLD).astype(int))["f1"]
        p = cross_val_predict(clone(m), X, y, cv=StratifiedKFold(10, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
        r["f1_cv10"] = metrics(y, (p >= THRESHOLD).astype(int))["f1"]
        rows.append(r); print(seed, name, {k: round(v, 3) for k, v in r.items() if k.startswith("f1")}, flush=True)
df = pd.DataFrame(rows); Path("results").mkdir(exist_ok=True); df.to_csv("results/split_study.csv", index=False)
out = {}
for col in ("f1_70_30", "f1_80_20"):
    errs = []
    for mname, g in df.groupby("model"):
        bias = g[col].mean() - g["f1_cv10"].mean(); errs.append(np.sqrt(bias ** 2 + g[col].std() ** 2))
    out[col] = {"error": float(np.mean(errs)), "mean_std": float(df.groupby("model")[col].std().mean()),
                "mean_bias": float(np.mean([g[col].mean() - g["f1_cv10"].mean() for _, g in df.groupby("model")]))}
out["reference_cv10_mean_f1"] = float(df.f1_cv10.mean())
a, b = out["f1_70_30"]["error"], out["f1_80_20"]["error"]
out["chosen_test_size"] = 0.2 if (b <= a or abs(a - b) < 0.002) else 0.3
json.dump(out, open("results/split_study.json", "w"), indent=1); print(json.dumps(out, indent=1))
