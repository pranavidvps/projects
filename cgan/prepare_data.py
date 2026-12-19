
import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    PROJECT_ROOT, "data", "isl_landmarks.csv"
)

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "outputs"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

print("Loading ISL landmark dataset...")

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)

# ============================================================
# BASIC VALIDATION
# ============================================================

if "target" not in df.columns:
    raise ValueError("Dataset must contain a 'target' column.")

if "uses_two_hands" not in df.columns:
    raise ValueError("Dataset must contain 'uses_two_hands'.")

if df.isnull().any().any():
    raise ValueError("Dataset contains missing values.")

# Verify labels
expected_labels = set(range(26))
actual_labels = set(df["target"].unique())

if actual_labels != expected_labels:
    raise ValueError("Expected labels 0-25 (A-Z).")

# Verify hand-presence encoding
right_cols = [col for col in df.columns if col.startswith("right_hand_")]
right_missing = (df[right_cols] == -1).all(axis=1)
expected_missing = df["uses_two_hands"] == 0
if not (right_missing == expected_missing).all():
    raise ValueError("Right-hand placeholders do not match uses_two_hands.")

# ============================================================
# SEPARATE FEATURES AND LABELS
# ============================================================

y = df["target"].astype("int64")
X = df.drop(columns=["target"]).astype("float32")

print("Feature shape:", X.shape)
print("Label shape:", y.shape)

# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ============================================================
# SAVE DATA
# ============================================================

X_train.to_csv(
    os.path.join(OUTPUT_DIR, "X_train.csv"),
    index=False
)

X_val.to_csv(
    os.path.join(OUTPUT_DIR, "X_val.csv"),
    index=False
)

y_train.to_csv(
    os.path.join(OUTPUT_DIR, "y_train.csv"),
    index=False,
    header=["target"]
)

y_val.to_csv(
    os.path.join(OUTPUT_DIR, "y_val.csv"),
    index=False,
    header=["target"]
)

# Save feature metadata
metadata = {
    "num_classes": 26,
    "class_mapping": {
        str(i): chr(ord("A") + i)
        for i in range(26)
    },
    "feature_columns": X.columns.tolist(),
    "num_features": len(X.columns),
    "missing_right_hand_value": -1.0,
    "uses_two_hands_encoding": {
        "0": "Only left hand",
        "1": "Both hands"
    },
    "split": {
        "method": "stratified random split",
        "validation_fraction": 0.20,
        "random_state": 42
    }
}

with open(
    os.path.join(OUTPUT_DIR, "metadata.json"),
    "w"
) as file:
    json.dump(metadata, file, indent=4)

# ============================================================
# SUMMARY
# ============================================================

print("\n========== DATA PREPARATION COMPLETE ==========")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Number of features:", X.shape[1])

print("\nTraining hand distribution:")
print(X_train["uses_two_hands"].value_counts())

print("\nValidation hand distribution:")
print(X_val["uses_two_hands"].value_counts())

print("\nSaved files inside cgan/outputs/")
