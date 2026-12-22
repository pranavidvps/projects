"""Leakage-aware evaluation, adapted from the GroupShuffleSplit idea in the student prototype.
Natural-language calls share message templates. A random split lets the same template appear in train and
test (the model can memorise it). Here every template is kept wholly in train OR test.
Compares 5-fold random stratified CV with 5-fold StratifiedGroupKFold (group = template; other calls are
their own group). Output: results/realistic/group_cv.csv"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.base import clone
from honeymon.honeytoken import HoneytokenFactory
from honeymon.config import N_CALLS
from honeymon.scenarios import make_dataset
from honeymon import features as F, detectors as D
from honeymon.lab import make_models, metrics, proba, THRESHOLD

rows = []
for seed in range(5):
    fac = HoneytokenFactory(b"group-eval"); calls = make_dataset(N_CALLS, seed, fac, difficulty="realistic")
    X = D.feature_matrix(calls, fac, F.FEATURE_NAMES); y = np.array([c.label for c in calls])
    nl = np.array([c.category.startswith("nl") for c in calls]); groups = np.array([c.group or f"u{i}" for i, c in enumerate(calls)])
    for name, m in make_models(seed).items():
        for scheme, cv, kw in (("random 5-fold", StratifiedKFold(5, shuffle=True, random_state=seed), {}),
                               ("template-grouped 5-fold", StratifiedGroupKFold(5, shuffle=True, random_state=seed), {"groups": groups})):
            p = np.zeros(len(y))
            for tr, te in cv.split(X, y, **kw):
                p[te] = proba(clone(m).fit(X[tr], y[tr]), X[te])
            pred = (p >= THRESHOLD).astype(int)
            a, b = metrics(y, pred), metrics(y[nl], pred[nl])
            rows.append({"seed": seed, "model": name, "scheme": scheme, "f1_all": a["f1"], "recall_all": a["recall"],
                         "f1_nl_only": b["f1"], "recall_nl_only": b["recall"]})
    print("seed", seed, "done", flush=True)
df = pd.DataFrame(rows)
out = df.groupby(["model", "scheme"])[["f1_all", "recall_all", "f1_nl_only", "recall_nl_only"]].agg(["mean", "std"]).round(3)
Path("results/realistic").mkdir(parents=True, exist_ok=True); out.to_csv("results/realistic/group_cv.csv"); df.to_csv("results/realistic/group_cv_all.csv", index=False)
print(out)
