
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import accuracy_score, classification_report

# Load classifier
model = joblib.load(
    "trained_models/signbridge_classifier.joblib"
)

# Load generated samples
generated = pd.read_csv(
    "cgan/outputs/generated_evaluation_valid.csv"
)

# Load scaler parameters
with open("cgan/outputs/scaler.json", "r") as file:
    scaler = json.load(file)

coordinate_columns = scaler["coordinate_columns"]
minimum = np.array(scaler["minimum"])
maximum = np.array(scaler["maximum"])

# Extract generated information
y_true = generated["target"].to_numpy()
hand_types = generated["uses_two_hands"].to_numpy()
normalized = generated[[f"coordinate_{i}" for i in range(126)]].to_numpy()

# Reverse Min-Max normalization from [-1, 1]
original_coordinates = (
    ((normalized + 1) / 2) * (maximum - minimum) + minimum
)

# Restore missing right-hand placeholders for one-hand samples
one_hand_mask = hand_types == 0
original_coordinates[one_hand_mask, 63:] = -1.0

# Reconstruct classifier input with original feature names
X_generated = pd.DataFrame(
    np.column_stack([hand_types, original_coordinates]),
    columns=model.feature_names_in_
)

# Predict
y_pred = model.predict(X_generated)

# Evaluate
print("\n========== GENERATED DATA RECOGNITION ==========")
print(
    "Recognition accuracy:",
    round(accuracy_score(y_true, y_pred) * 100, 2),
    "%"
)

print("\nClassification report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=range(26),
        target_names=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
        zero_division=0
    )
)

# Save confusion matrix
from sklearn.metrics import confusion_matrix

matrix = confusion_matrix(y_true, y_pred, labels=range(26))

pd.DataFrame(
    matrix,
    index=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    columns=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
).to_csv("cgan/outputs/generated_confusion_matrix.csv")

print("\nConfusion matrix saved.")
