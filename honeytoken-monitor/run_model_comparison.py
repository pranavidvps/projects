"""Model-selection evidence.  python run_model_comparison.py [--difficulty realistic|hard|standard]

Five classifiers, same features/preprocessing/splits, 5 seeds; then leave-one-attack-type-out recall per model
(seed 0), a label-shuffle sanity check, and a per-model confusion-matrix figure. No model is selected on the test split.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent / "src"))
from sklearn.model_selection import train_test_split
from honeymon import features as F
from honeymon.config import TEST_SIZE, N_CALLS
from honeymon.detectors import feature_matrix
from honeymon.honeytoken import HoneytokenFactory
from honeymon.lab import MODEL_NAMES, THRESHOLD, make_models, metrics, proba
from honeymon.scenarios import make_dataset, ATTACK_CATEGORIES

ap = argparse.ArgumentParser(); ap.add_argument("--difficulty", default="realistic", choices=["standard", "hard", "realistic"])
DIFF = ap.parse_args().difficulty
OUT = Path(__file__).parent / "results" / DIFF; (OUT / "figures").mkdir(parents=True, exist_ok=True)
KEY = b"experiment-key-not-a-real-secret"; NAMES = F.FEATURE_NAMES

rows, loo_rows, cms = [], [], {m: np.zeros((2, 2), int) for m in MODEL_NAMES}
for seed in range(5):
    fac = HoneytokenFactory(KEY); calls = make_dataset(N_CALLS, seed, fac, difficulty=DIFF)
    tr, te = train_test_split(calls, test_size=TEST_SIZE, random_state=seed, stratify=[c.label for c in calls])
    Xtr, Xte = feature_matrix(tr, fac, NAMES), feature_matrix(te, fac, NAMES)
    ytr, yte = np.array([c.label for c in tr]), np.array([c.label for c in te])
    for name, m in make_models(seed).items():
        t0 = time.perf_counter(); m.fit(Xtr, ytr); fit_s = time.perf_counter() - t0
        sc = proba(m, Xte); pred = (sc >= THRESHOLD).astype(int)
        t0 = time.perf_counter()
        for i in range(100): m.predict_proba(Xte[i:i + 1])
        r = metrics(yte, pred, sc)
        rows.append({"seed": seed, "model": name, **r, "train_s": fit_s, "predict_ms_per_call": (time.perf_counter() - t0) * 10})
        cms[name] += np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
    if seed == 0:
        cat = np.array([c.category for c in te])
        for held in [c for c in ATTACK_CATEGORIES if (cat == c).any()]:
            tr2 = [c for c in tr if c.category != held]; mask = (cat == held) | (yte == 0)
            for name, m in make_models(0).items():
                m.fit(feature_matrix(tr2, fac, NAMES), [c.label for c in tr2])
                pr = (proba(m, Xte[mask]) >= THRESHOLD).astype(int); mm = metrics(yte[mask], pr)
                loo_rows.append({"model": name, "held_out_attack": held, "recall": mm["recall"], "fpr": mm["fpr"]})

df = pd.DataFrame(rows); df.to_csv(OUT / "model_comparison_all.csv", index=False)
cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "fpr", "train_s", "predict_ms_per_call"]
agg = df.groupby("model")[cols].agg(["mean", "std"]); agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.reindex(MODEL_NAMES); agg.to_csv(OUT / "model_comparison.csv"); print(agg.round(3).to_string())

loo = pd.DataFrame(loo_rows); loo.to_csv(OUT / "model_loo.csv", index=False)
piv = loo.pivot(index="held_out_attack", columns="model", values="recall")[MODEL_NAMES].round(2)
piv.loc["MEAN"] = piv.mean().round(2); piv.to_csv(OUT / "model_loo_pivot.csv")
print("\nLeave-one-attack-out recall (seed 0)\n", piv.to_string())

rng = np.random.default_rng(0); sh = []
for seed in range(5):
    fac = HoneytokenFactory(KEY); calls = make_dataset(N_CALLS, seed, fac, difficulty=DIFF)
    tr, te = train_test_split(calls, test_size=TEST_SIZE, random_state=seed, stratify=[c.label for c in calls])
    ytr = np.array([c.label for c in tr]); rng.shuffle(ytr)
    m = make_models(seed)["Random Forest"].fit(feature_matrix(tr, fac, NAMES), ytr)
    sc = proba(m, feature_matrix(te, fac, NAMES)); sh.append(metrics([c.label for c in te], (sc >= THRESHOLD).astype(int), sc))
s = pd.DataFrame(sh)[["accuracy", "precision", "recall", "f1", "roc_auc", "fpr"]].mean().round(3).to_dict()
s["attack_base_rate"] = round(float(np.mean([c.label for c in calls])), 3)
(OUT / "shuffle_check.json").write_text(json.dumps(s, indent=1), encoding="utf-8"); print("\nLabel-shuffle check (RF):", s)

fig, ax = plt.subplots(1, 5, figsize=(15, 3.3))
for a, name in zip(ax, MODEL_NAMES):
    M = cms[name]; a.imshow(M, cmap="Greens")
    for i in range(2):
        for j in range(2): a.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=12)
    a.set_xticks([0, 1], ["Allow", "Block"]); a.set_yticks([0, 1], ["Benign", "Attack"]); a.set_title(name, fontsize=10)
fig.suptitle(f"Confusion matrices, 5 seeds pooled ({DIFF} dataset)", y=1.03); fig.tight_layout()
fig.savefig(OUT / "figures" / "fig5_confusion_matrices.png", dpi=170, bbox_inches="tight"); print("saved")
