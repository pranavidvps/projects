"""The ML pipeline end to end, in one readable script.   python train.py

Steps: generate data -> extract features -> stratified split -> train Random Forest ->
evaluate on train AND test (overfitting check) -> confusion matrix -> feature importance -> save model.
"""
import sys
from pathlib import Path
import joblib, numpy as np
sys.path.insert(0, str(Path(__file__).parent / "src"))
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

from honeymon import features as F
from honeymon.config import TEST_SIZE, N_CALLS
from honeymon.detectors import feature_matrix
from honeymon.honeytoken import HoneytokenFactory
from honeymon.scenarios import make_dataset

SEED = 0
# 1. DATA: 2,000 synthetic tool calls (25% attacks), each with a ground-truth label
factory = HoneytokenFactory(b"experiment-key-not-a-real-secret")
calls = make_dataset(N_CALLS, SEED, factory, difficulty="realistic")
y = np.array([c.label for c in calls])
print(f"1. Data: {len(calls)} tool calls, {y.sum()} attacks ({y.mean():.0%}), {len(calls) - y.sum()} benign")

# 2. FEATURES: each call becomes a row of 32 numbers (session taint, destination, content stats, HMAC result)
X = feature_matrix(calls, factory, F.FEATURE_NAMES)
n_missing = int(np.isnan(X).sum())
print(f"   (the realistic dataset has {n_missing} missing feature values: some logs lack hour or recipient count)")
print(f"2. Features: matrix shape {X.shape}; first call -> " +
      ", ".join(f"{n}={v:g}" for n, v in list(zip(F.FEATURE_NAMES, X[0]))[:6]) + " ...")

# 3. SPLIT: 80% train / 20% test, stratified so both keep the 25% attack share. Test data is never used for training.
idx_tr, idx_te = train_test_split(np.arange(len(calls)), test_size=TEST_SIZE, random_state=SEED, stratify=y)
Xtr, Xte, ytr, yte = X[idx_tr], X[idx_te], y[idx_tr], y[idx_te]
print(f"3. Split: train {len(ytr)} ({ytr.mean():.0%} attacks), test {len(yte)} ({yte.mean():.0%} attacks)")

# 4. PREPROCESS + TRAIN: fill missing values with the training median, then a Random Forest.
#    class_weight='balanced' compensates for attacks being the minority class.
model = make_pipeline(SimpleImputer(strategy="median"),
                      RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1))
model.fit(Xtr, ytr)
print("4. Trained: median imputation -> Random Forest (300 trees, min_samples_leaf=2, class_weight=balanced)")

# 5. EVALUATE on train and test. A big gap would mean overfitting.
def report(name, Xs, ys):
    p = model.predict(Xs)
    print(f"   {name:5s} precision={precision_score(ys, p):.3f} recall={recall_score(ys, p):.3f} f1={f1_score(ys, p):.3f}")
    return p
print("5. Evaluation")
report("train", Xtr, ytr); p = report("test", Xte, yte)

# 6. CONFUSION MATRIX on the test set
tn, fp, fn, tp = confusion_matrix(yte, p).ravel()
print(f"6. Confusion matrix (test): benign allowed={tn}, benign blocked (false positive)={fp}, attacks missed={fn}, attacks blocked={tp}")

# 7. WHICH FEATURES MATTER
print("7. Top 8 features by importance")
for n, imp in sorted(zip(F.FEATURE_NAMES, model[-1].feature_importances_), key=lambda t: -t[1])[:8]:
    print(f"   {n:22s} {imp:.3f}")

# 8. SAVE the trained model
out = Path(__file__).parent / "models"; out.mkdir(exist_ok=True)
joblib.dump({"model": model, "features": F.FEATURE_NAMES}, out / "rf_monitor.joblib")
print(f"8. Saved model to {out / 'rf_monitor.joblib'}")
print("\nNote: single split, single seed. run_model_comparison.py compares five models over 5 seeds; run_experiments.py adds ablations.")
