import pandas as pd
import joblib

from sklearn.metrics import accuracy_score, classification_report

# Load the original classifier
model = joblib.load(
    "trained_models/signbridge_classifier.joblib"
)

# Load real validation data
X_val = pd.read_csv("cgan/outputs/X_val.csv")
y_val = pd.read_csv("cgan/outputs/y_val.csv").values.ravel()

# Preserve the exact feature order expected by the model
X_val = X_val[model.feature_names_in_]

# Predict
predictions = model.predict(X_val)

print("Real validation accuracy:",
      round(accuracy_score(y_val, predictions) * 100, 2), "%")

print("\nClassification report:")
print(
    classification_report(
        y_val,
        predictions,
        labels=range(26),
        target_names=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
        zero_division=0
    )
)