import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ============================================================
# 1. CONFIGURATION & DATA LOADING
# ============================================================

DATA_PATH = "data/isl_landmarks.csv"
OUTPUT_DIR = "trained_models"
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

print("\n" + "=" * 85)
print("SIGNBRIDGE - MODEL-LEVEL CLASSIFIER COMPARISON (SVM vs RF vs MLP vs 1D-CNN)")
print("=" * 85)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at '{DATA_PATH}'. Run this script from the SignBridge root folder."
    )

print("\nLoading dataset...")
df = pd.read_csv(DATA_PATH)

TARGET_COLUMN = "target"
X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

# Exact 70% Train / 15% Validation / 15% Test stratified split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
)

print(f"Total Samples     : {len(df):,}")
print(f"Features          : {X.shape[1]} | Classes: {y.nunique()} (A-Z)")
print(f"Train / Val / Test: {len(X_train):,} / {len(X_val):,} / {len(X_test):,}")


# ============================================================
# 2. 1D-CNN WRAPPER FOR TABULAR LANDMARK COORDINATES
# ============================================================

class Landmark1DCNN(nn.Module):
    def __init__(self, num_features=127, num_classes=26):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.25)
        )
        flattened_size = 128 * (num_features // 2)
        self.classifier = nn.Sequential(
            nn.Linear(flattened_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # x shape: (batch, 1, num_features)
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def train_and_predict_cnn(X_tr, y_tr, X_v, X_te, epochs=25, batch_size=256):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler = StandardScaler()

    X_tr_scaled = scaler.fit_transform(X_tr).astype(np.float32)
    X_v_scaled = scaler.transform(X_v).astype(np.float32)
    X_te_scaled = scaler.transform(X_te).astype(np.float32)

    train_dataset = TensorDataset(
        torch.tensor(X_tr_scaled).unsqueeze(1),
        torch.tensor(y_tr.to_numpy(), dtype=torch.long)
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = Landmark1DCNN(num_features=X_tr.shape[1], num_classes=26).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_tensor = torch.tensor(X_v_scaled).unsqueeze(1).to(device)
        test_tensor = torch.tensor(X_te_scaled).unsqueeze(1).to(device)
        val_preds = model(val_tensor).argmax(dim=1).cpu().numpy()
        test_preds = model(test_tensor).argmax(dim=1).cpu().numpy()

    return val_preds, test_preds


# ============================================================
# 3. DEFINE SCIKIT-LEARN MODELS
# ============================================================

sklearn_models = {
    "SVM (RBF)": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            random_state=RANDOM_STATE
        ))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE
    ),
    "MLP (Neural Net)": Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            solver="adam",
            batch_size=256,
            max_iter=100,
            early_stopping=True,
            random_state=RANDOM_STATE
        ))
    ])
}


# ============================================================
# 4. TRAIN & EVALUATE ALL MODELS
# ============================================================

comparison_rows = []
predictions_store = {}

for name, clf in sklearn_models.items():
    print(f"\n-> Training & Evaluating: {name}...")
    start_time = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - start_time

    y_val_pred = clf.predict(X_val)
    y_test_pred = clf.predict(X_test)
    predictions_store[name] = y_test_pred

    comparison_rows.append({
        "Model": name,
        "Val_Accuracy": accuracy_score(y_val, y_val_pred),
        "Test_Accuracy": accuracy_score(y_test, y_test_pred),
        "Precision_Macro": precision_score(y_test, y_test_pred, average="macro", zero_division=0),
        "Recall_Macro": recall_score(y_test, y_test_pred, average="macro", zero_division=0),
        "F1_Macro": f1_score(y_test, y_test_pred, average="macro", zero_division=0),
        "F1_Weighted": f1_score(y_test, y_test_pred, average="weighted", zero_division=0),
        "Train_Time_s": train_time
    })

print("\n-> Training & Evaluating: 1D-CNN (PyTorch)...")
start_time = time.time()
cnn_val_pred, cnn_test_pred = train_and_predict_cnn(X_train, y_train, X_val, X_test)
cnn_time = time.time() - start_time
predictions_store["1D-CNN"] = cnn_test_pred

comparison_rows.append({
    "Model": "1D-CNN",
    "Val_Accuracy": accuracy_score(y_val, cnn_val_pred),
    "Test_Accuracy": accuracy_score(y_test, cnn_test_pred),
    "Precision_Macro": precision_score(y_test, cnn_test_pred, average="macro", zero_division=0),
    "Recall_Macro": recall_score(y_test, cnn_test_pred, average="macro", zero_division=0),
    "F1_Macro": f1_score(y_test, cnn_test_pred, average="macro", zero_division=0),
    "F1_Weighted": f1_score(y_test, cnn_test_pred, average="weighted", zero_division=0),
    "Train_Time_s": cnn_time
})


# ============================================================
# 5. DISPLAY MODEL-LEVEL COMPARISON IN TERMINAL
# ============================================================

comparison_df = pd.DataFrame(comparison_rows).sort_values(
    by="Test_Accuracy", ascending=False
).reset_index(drop=True)

display_df = comparison_df.copy()
for col in ["Val_Accuracy", "Test_Accuracy", "Precision_Macro", "Recall_Macro", "F1_Macro", "F1_Weighted"]:
    display_df[col] = (display_df[col] * 100).map(lambda x: f"{x:.2f}%")
display_df["Train_Time_s"] = display_df["Train_Time_s"].map(lambda x: f"{x:.2f}s")

print("\n" + "=" * 95)
print("MODEL-LEVEL COMPARISON TABLE (SORTED BY TEST ACCURACY)")
print("=" * 95)
print(display_df.to_string(index=False))
print("=" * 95)

# Save CSV for report/documentation
csv_out = os.path.join(OUTPUT_DIR, "model_level_comparison.csv")
comparison_df.round(6).to_csv(csv_out, index=False)
print(f"\nSaved raw comparison metrics to: {csv_out}")

# Also print the cGAN Original_BN vs No_BN Model-Level Comparison if available
cgan_summary_path = os.path.join("cgan", "outputs", "final_analysis", "final_model_comparison.csv")
if os.path.exists(cgan_summary_path):
    cgan_df = pd.read_csv(cgan_summary_path)
    print("\n" + "=" * 95)
    print("cGAN ABLATION MODEL-LEVEL COMPARISON (Original_BN vs No_BN)")
    print("=" * 95)
    print(cgan_df.round(5).to_string(index=False))
    print("=" * 95)