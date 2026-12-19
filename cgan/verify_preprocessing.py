
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

X_train = np.load(
    os.path.join(OUTPUT_DIR, "X_train_normalized.npy")
)

X_val = np.load(
    os.path.join(OUTPUT_DIR, "X_val_normalized.npy")
)

original_train = pd.read_csv(
    os.path.join(OUTPUT_DIR, "X_train.csv")
)

print("========== NORMALIZED DATA CHECK ==========")

print("NaN values:", np.isnan(X_train).sum())
print("Infinite values:", np.isinf(X_train).sum())

print("\nTraining shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# Get right-hand column positions from coordinate columns only.
coordinate_columns = [
    col for col in original_train.columns
    if col.startswith("left_hand_")
    or col.startswith("right_hand_")
]

right_columns = [
    i for i, col in enumerate(coordinate_columns)
    if col.startswith("right_hand_")
]

one_hand_mask = (
    original_train["uses_two_hands"].to_numpy() == 0
)

two_hand_mask = ~one_hand_mask

one_hand_right = X_train[
    np.ix_(one_hand_mask, right_columns)
]

two_hand_right = X_train[
    np.ix_(two_hand_mask, right_columns)
]

print(
    "\nOne-hand samples with all right coordinates = -1:",
    np.all(one_hand_right == -1, axis=1).sum(),
    "/",
    len(one_hand_right)
)

print(
    "Two-hand samples with all right coordinates = -1:",
    np.all(two_hand_right == -1, axis=1).sum(),
    "/",
    len(two_hand_right)
)

print("\nOne-hand samples:", one_hand_mask.sum())
print("Two-hand samples:", two_hand_mask.sum())

print("\nOverall coordinate range:")
print("Minimum:", X_train.min())
print("Maximum:", X_train.max())
