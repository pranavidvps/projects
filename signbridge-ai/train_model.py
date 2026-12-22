# import os
# import json
# import time
# import joblib
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.pipeline import Pipeline
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.svm import SVC
# from sklearn.neural_network import MLPClassifier
# from sklearn.metrics import (accuracy_score,classification_report,confusion_matrix)
# DATA_PATH = "data/isl_landmarks.csv"
# MODEL_DIR = "trained_models"
# RANDOM_STATE = 42
# os.makedirs(MODEL_DIR, exist_ok=True)
# print("\n" + "=" * 60)
# print("SIGNBRIDGE - MODEL TRAINING")
# print("=" * 60)
# print("\nLoading dataset...")
# df = pd.read_csv(DATA_PATH)
# print(f"Dataset shape: {df.shape}")
# TARGET_COLUMN = "target"
# X = df.drop(columns=[TARGET_COLUMN])
# y = df[TARGET_COLUMN]
# feature_names = X.columns.tolist()
# print(f"\nNumber of features: {X.shape[1]}")
# print(f"Number of classes: {y.nunique()}")
# print("\nCreating train/validation/test split...")
# X_train, X_temp, y_train, y_temp = train_test_split(
#     X,
#     y,
#     test_size=0.30,
#     stratify=y,
#     random_state=RANDOM_STATE
# )
# X_val, X_test, y_val, y_test = train_test_split(
#     X_temp,
#     y_temp,
#     test_size=0.50,
#     stratify=y_temp,
#     random_state=RANDOM_STATE
# )
# print(f"\nTraining samples:   {len(X_train)}")
# print(f"Validation samples: {len(X_val)}")
# print(f"Test samples:       {len(X_test)}")
# models = {
#     "RandomForest": RandomForestClassifier(
#         n_estimators=500,        # Increased trees for better stability on similar shapes
#         max_depth=25,            # Controlled depth to prevent overfitting on noisy landmarks
#         min_samples_split=4,
#         min_samples_leaf=2,
#         class_weight="balanced",
#         n_jobs=-1,
#         random_state=RANDOM_STATE
#     ),
#     "SVM": Pipeline([
#         ("scaler", StandardScaler()),
#         ("model", SVC(
#             kernel="rbf",
#             C=50.0,              # Increased from 10 to 50 for much tighter decision boundaries between C/O and D/Q
#             gamma="scale",
#             probability=True,
#             random_state=RANDOM_STATE
#         ))
#     ]),

#     "MLP": Pipeline([
#         ("scaler", StandardScaler()),
#         ("model", MLPClassifier(
#             hidden_layer_sizes=(512, 256),  # Expanded hidden units for finer geometric feature learning
#             activation="relu",
#             solver="adam",
#             alpha=0.0001,
#             batch_size=128,
#             learning_rate_init=0.0005,      # Lower learning rate for stable convergence
#             max_iter=150,
#             early_stopping=True,
#             validation_fraction=0.1,
#             n_iter_no_change=15,
#             random_state=RANDOM_STATE,
#             verbose=True
#         ))
#     ])
# }
# results = {}
# best_model_name = None
# best_model = None
# best_validation_accuracy = -1
# for name, model in models.items():
#     print("\n" + "=" * 60)
#     print(f"TRAINING: {name}")
#     print("=" * 60)
#     start_time = time.time()
#     model.fit(X_train, y_train)
#     training_time = time.time() - start_time
#     y_val_pred = model.predict(X_val)
#     validation_accuracy = accuracy_score(y_val,y_val_pred)
#     print(f"\n{name} Results")
#     print(f"Training time: {training_time:.2f} seconds")
#     print(
#         f"Validation accuracy: "
#         f"{validation_accuracy:.4f}"
#     )
#     results[name] = {
#         "validation_accuracy": float(
#             validation_accuracy
#         ),
#         "training_time_seconds": float(
#             training_time
#         )
#     }
#     if validation_accuracy > best_validation_accuracy:
#         best_validation_accuracy = validation_accuracy
#         best_model_name = name
#         best_model = model
# print("\n" + "=" * 60)
# print("MODEL COMPARISON")
# print("=" * 60)
# for name, result in results.items():
#     print(
#         f"{name}: "
#         f"{result['validation_accuracy']:.4f}"
#     )
# print("\nBEST MODEL:")
# print(best_model_name)
# print(
#     f"Validation Accuracy: "
#     f"{best_validation_accuracy:.4f}"
# )
# print("\n" + "=" * 60)
# print("FINAL TEST EVALUATION")
# print("=" * 60)

# y_test_pred = best_model.predict(X_test)

# test_accuracy = accuracy_score(
#     y_test,
#     y_test_pred
# )

# print(
#     f"\nTest Accuracy: "
#     f"{test_accuracy:.4f}"
# )
# class_names = [
#     chr(ord("A") + i)
#     for i in range(26)
# ]

# print("\nCLASSIFICATION REPORT:\n")

# print(
#     classification_report(
#         y_test,
#         y_test_pred,
#         labels=list(range(26)),
#         target_names=class_names,
#         zero_division=0
#     )
# )
# cm = confusion_matrix(
#     y_test,
#     y_test_pred,
#     labels=list(range(26))
# )

# cm_df = pd.DataFrame(
#     cm,
#     index=class_names,
#     columns=class_names
# )

# cm_path = os.path.join(
#     MODEL_DIR,
#     "confusion_matrix.csv"
# )

# cm_df.to_csv(cm_path)

# print(
#     f"\nConfusion matrix saved to: "
#     f"{cm_path}"
# )
# model_path = os.path.join(
#     MODEL_DIR,
#     "signbridge_classifier.joblib"
# )

# joblib.dump(
#     best_model,
#     model_path
# )

# print(
#     f"\nBest model saved to: "
#     f"{model_path}"
# )
# schema_path = os.path.join(
#     MODEL_DIR,
#     "feature_schema.json"
# )
# with open(schema_path, "w") as file:
#     json.dump(
#         {
#             "feature_names": feature_names,
#             "target_mapping": {
#                 str(i): chr(ord("A") + i)
#                 for i in range(26)
#             },
#             "best_model": best_model_name,
#             "validation_accuracy":
#                 float(best_validation_accuracy),
#             "test_accuracy":
#                 float(test_accuracy)
#         },
#         file,
#         indent=4
#     )
# print(
#     f"Feature schema saved to: "
#     f"{schema_path}"
# )
# results["best_model"] = best_model_name
# results["test_accuracy"] = float(test_accuracy)
# results_path = os.path.join(MODEL_DIR,"training_results.json")
# with open(results_path, "w") as file:
#     json.dump(
#         results,
#         file,
#         indent=4
#     )
# print(
#     f"Training results saved to: "
#     f"{results_path}"
# )
# print("\n" + "=" * 60)
# print("SIGNBRIDGE TRAINING COMPLETE")
# print("=" * 60)
import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from core.engineered_features import transform_matrix_127_to_168

DATA_PATH = "data/isl_landmarks.csv"
MODEL_DIR = "trained_models"
RANDOM_STATE = 42
os.makedirs(MODEL_DIR, exist_ok=True)

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
X_raw = df.drop(columns=["target"]).values.astype(np.float32)
y = df["target"].astype(int).values

print("Computing 168-dim position/scale-invariant geometric features...")
X_eng = transform_matrix_127_to_168(X_raw, mirror_x=False)

X_train, X_temp, y_train, y_temp, X_raw_train, _ = train_test_split(
    X_eng, y, X_raw, test_size=0.30, stratify=y, random_state=RANDOM_STATE
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
)

print("Adding mirrored hand augmentation to training split...")
X_train_mirrored = transform_matrix_127_to_168(X_raw_train, mirror_x=True)
X_train_aug = np.vstack([X_train, X_train_mirrored])
y_train_aug = np.concatenate([y_train, y_train])

svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=RANDOM_STATE)),
])

print(f"Training SVM (RBF) on {X_train_aug.shape[0]} samples (this takes ~1-2 minutes on CPU)...")
t0 = time.time()
svm_pipeline.fit(X_train_aug, y_train_aug)
train_time = time.time() - t0

val_acc = accuracy_score(y_val, svm_pipeline.predict(X_val))
y_test_pred = svm_pipeline.predict(X_test)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"SVM Training time: {train_time:.2f}s | Val Acc: {val_acc:.4f} | Test Acc: {test_acc:.4f}")
class_names = [chr(ord("A") + i) for i in range(26)]
print(classification_report(y_test, y_test_pred, labels=list(range(26)), target_names=class_names, zero_division=0))

pd.DataFrame(
    confusion_matrix(y_test, y_test_pred, labels=list(range(26))),
    index=class_names,
    columns=class_names,
).to_csv(os.path.join(MODEL_DIR, "confusion_matrix.csv"))

joblib.dump(svm_pipeline, os.path.join(MODEL_DIR, "signbridge_classifier.joblib"))

with open(os.path.join(MODEL_DIR, "feature_schema.json"), "w", encoding="utf-8") as f:
    json.dump({
        "feature_mode": "engineered_168",
        "num_features": 168,
        "best_model": "SVM",
        "validation_accuracy": float(val_acc),
        "test_accuracy": float(test_acc),
    }, f, indent=4)

print("Saved SVM model to trained_models/signbridge_classifier.joblib")