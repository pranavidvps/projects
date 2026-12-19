import numpy as np
import pandas as pd

X = np.load("cgan/outputs/X_train_normalized.npy")

print("Normalized training array")
print("Shape:", X.shape)
print("Minimum:", X.min())
print("Maximum:", X.max())

# Check coordinates exceeding the expected range
above_one = np.sum(X > 1.0)
below_minus_one = np.sum(X < -1.0)

print("\nValues above 1:", above_one)
print("Values below -1:", below_minus_one)

# Check original coordinate data
df = pd.read_csv("cgan/outputs/X_train.csv")

coordinate_columns = [
    c for c in df.columns
    if c.startswith("left_hand_") or c.startswith("right_hand_")
]

original = df[coordinate_columns].to_numpy()

print("\nOriginal training coordinates")
print("Minimum:", original.min())
print("Maximum:", original.max())