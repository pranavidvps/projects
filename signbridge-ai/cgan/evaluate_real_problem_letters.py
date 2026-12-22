
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

# Load the existing SignBridge classifier
pipeline = joblib.load(
    "trained_models/signbridge_classifier.joblib"
)

# Load original real training samples
X_train = pd.read_csv("cgan/outputs/X_train.csv")
y_train = pd.read_csv("cgan/outputs/y_train.csv").values.ravel()

# Load real validation samples
X_val = pd.read_csv("cgan/outputs/X_val.csv")
y_val = pd.read_csv("cgan/outputs/y_val.csv").values.ravel()

problem_labels = [8, 10, 11, 16, 20]
problem_names = ["I", "K", "L", "Q", "U"]

# Evaluate only these five classes
mask = pd.Series(y_val).isin(problem_labels).to_numpy()

X_problem = X_val.loc[mask]
y_problem = y_val[mask]

predictions = pipeline.predict(X_problem)

print("\n========== REAL VALIDATION RESULTS ==========")

print(
    classification_report(
        y_problem,
        predictions,
        labels=problem_labels,
        target_names=problem_names,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(
    pd.DataFrame(
        confusion_matrix(
            y_problem,
            predictions,
            labels=problem_labels
        ),
        index=problem_names,
        columns=problem_names
    )
)

print("\n========== REAL TRAINING RESULTS ==========")

train_mask = pd.Series(y_train).isin(problem_labels).to_numpy()

train_predictions = pipeline.predict(X_train.loc[train_mask])

print(
    classification_report(
        y_train[train_mask],
        train_predictions,
        labels=problem_labels,
        target_names=problem_names,
        zero_division=0
    )
)
