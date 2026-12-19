
import os
import json
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# FEATURE GROUPS
# ============================================================

def get_coordinate_columns(columns):

    return [
        col for col in columns
        if col.startswith("left_hand_")
        or col.startswith("right_hand_")
    ]


# ============================================================
# FIT NORMALIZATION PARAMETERS
# ============================================================

def fit_scaler(X):

    coordinate_columns = get_coordinate_columns(X.columns)

    left_columns = [
        col for col in coordinate_columns
        if col.startswith("left_hand_")
    ]

    right_columns = [
        col for col in coordinate_columns
        if col.startswith("right_hand_")
    ]

    # Left hand is always present in this dataset.
    left_values = X[left_columns].to_numpy(dtype=np.float32)

    # Only use actual right-hand coordinates.
    right_present = X["uses_two_hands"].to_numpy() == 1

    right_values = X.loc[
        right_present, right_columns
    ].to_numpy(dtype=np.float32)

    # Calculate per-feature minimum and maximum.
    minimum = np.concatenate([
        left_values.min(axis=0),
        right_values.min(axis=0)
    ])

    maximum = np.concatenate([
        left_values.max(axis=0),
        right_values.max(axis=0)
    ])

    scaler = {
        "coordinate_columns": coordinate_columns,
        "minimum": minimum.tolist(),
        "maximum": maximum.tolist()
    }

    return scaler


# ============================================================
# TRANSFORM COORDINATES
# ============================================================

def transform_coordinates(X, scaler):

    X = X.copy()

    coordinate_columns = scaler["coordinate_columns"]

    minimum = np.array(
        scaler["minimum"], dtype=np.float32
    )

    maximum = np.array(
        scaler["maximum"], dtype=np.float32
    )

    values = X[coordinate_columns].to_numpy(
        dtype=np.float32
    )

    # Normalize to [-1, 1].
    denominator = maximum - minimum
    denominator[denominator == 0] = 1.0

    normalized = (
        2.0 * (values - minimum) / denominator
    ) - 1.0

    # Restore missing right-hand placeholders.
    right_columns = [
        i for i, col in enumerate(coordinate_columns)
        if col.startswith("right_hand_")
    ]

    right_missing = (
        X["uses_two_hands"].to_numpy() == 0
    )

    normalized[np.ix_(right_missing, right_columns)] = -1.0

    return normalized.astype(np.float32)


# ============================================================
# MAIN PREPROCESSING
# ============================================================

def prepare_training_data():

    X_train = pd.read_csv(
        os.path.join(OUTPUT_DIR, "X_train.csv")
    )

    X_val = pd.read_csv(
        os.path.join(OUTPUT_DIR, "X_val.csv")
    )

    # Fit only on training data.
    scaler = fit_scaler(X_train)

    X_train_normalized = transform_coordinates(
        X_train, scaler
    )

    X_val_normalized = transform_coordinates(
        X_val, scaler
    )

    # Save normalization parameters.
    scaler_path = os.path.join(
        OUTPUT_DIR, "scaler.json"
    )

    with open(scaler_path, "w") as file:
        json.dump(scaler, file, indent=4)

    np.save(
        os.path.join(OUTPUT_DIR, "X_train_normalized.npy"),
        X_train_normalized
    )

    np.save(
        os.path.join(OUTPUT_DIR, "X_val_normalized.npy"),
        X_val_normalized
    )

    print("\n========== PREPROCESSING COMPLETE ==========")

    print("Training shape:", X_train_normalized.shape)
    print("Validation shape:", X_val_normalized.shape)

    print(
        "Training coordinate range:",
        X_train_normalized.min(),
        "to",
        X_train_normalized.max()
    )

    print("Scaler saved:", scaler_path)


if __name__ == "__main__":
    prepare_training_data()
