import os
import time
from collections import Counter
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
from sklearn.metrics import accuracy_score, f1_score

# ============================================================
# 1. LOAD DATA & SPLIT
# ============================================================

DATA_PATH = "data/isl_landmarks.csv"
OUTPUT_DIR = "trained_models"
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

print("\n" + "=" * 95)
print("SIGNBRIDGE - ISOLATED + CONTINUOUS SIGN LANGUAGE RECOGNITION (CSLR) BENCHMARK")
print("=" * 95)

df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["target"])
y = df["target"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
)

X_test_np = X_test.to_numpy(dtype=np.float32)
y_test_np = y_test.to_numpy(dtype=np.int64)


# ============================================================
# 2. SYNTHETIC CONTINUOUS STREAM GENERATOR (WITH TRANSITIONS)
# ============================================================

def build_continuous_streams(X_pool, y_pool, num_words=400, min_len=4, max_len=7, hold_frames=7, trans_frames=2):
    """
    Builds continuous sign streams from real test samples.
    Each sign is held for `hold_frames`, with `trans_frames` interpolated
    transition frames between consecutive signs to simulate hand movement.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    class_indices = {c: np.where(y_pool == c)[0] for c in range(26)}

    streams_X = []
    target_words = []
    frame_targets = []

    for _ in range(num_words):
        word_len = int(rng.integers(min_len, max_len + 1))
        chosen_labels = []
        while len(chosen_labels) < word_len:
            nxt = int(rng.integers(0, 26))
            # Avoid identical consecutive letters in standard CTC stream test
            if not chosen_labels or nxt != chosen_labels[-1]:
                chosen_labels.append(nxt)

        word_str = "".join(chr(ord("A") + c) for c in chosen_labels)
        target_words.append(word_str)

        seq_frames = []
        seq_labels = []

        for idx_pos, label in enumerate(chosen_labels):
            sample_indices = rng.choice(class_indices[label], size=hold_frames, replace=True)
            held_block = X_pool[sample_indices]
            seq_frames.append(held_block)
            seq_labels.extend([label] * hold_frames)

            # Interpolate noisy transition frames to next sign
            if idx_pos < len(chosen_labels) - 1:
                next_label = chosen_labels[idx_pos + 1]
                start_vec = held_block[-1]
                end_vec = X_pool[rng.choice(class_indices[next_label])]
                for t in range(1, trans_frames + 1):
                    alpha = t / (trans_frames + 1)
                    interp = (1.0 - alpha) * start_vec + alpha * end_vec
                    interp[0] = start_vec[0] if alpha < 0.5 else end_vec[0]
                    seq_frames.append(interp.reshape(1, -1))
                    seq_labels.append(label if alpha < 0.5 else next_label)

        streams_X.append(np.vstack(seq_frames))
        frame_targets.append(np.array(seq_labels, dtype=np.int64))

    return streams_X, target_words, frame_targets


def levenshtein_distance(s1, s2):
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def decode_continuous_predictions(frame_preds, window_size=5, min_run=3):
    """
    Temporal Majority Smoothing + CTC-style duplicate & short-transition collapse.
    """
    smoothed = []
    for i in range(len(frame_preds)):
        start = max(0, i - window_size // 2)
        end = min(len(frame_preds), i + window_size // 2 + 1)
        most_common = Counter(frame_preds[start:end]).most_common(1)[0][0]
        smoothed.append(most_common)

    # Run-length encoding to filter out brief 1-2 frame transition flickers
    collapsed_chars = []
    if not smoothed:
        return ""

    curr_label = smoothed[0]
    curr_len = 1
    for lbl in smoothed[1:]:
        if lbl == curr_label:
            curr_len += 1
        else:
            if curr_len >= min_run:
                char = chr(ord("A") + int(curr_label))
                if not collapsed_chars or collapsed_chars[-1] != char:
                    collapsed_chars.append(char)
            curr_label = lbl
            curr_len = 1

    if curr_len >= min_run:
        char = chr(ord("A") + int(curr_label))
        if not collapsed_chars or collapsed_chars[-1] != char:
            collapsed_chars.append(char)

    return "".join(collapsed_chars)


print("\nBuilding 400 continuous multi-sign test streams (with noisy transition frames)...")
streams_X, target_words, frame_targets = build_continuous_streams(X_test_np, y_test_np)
all_stream_frames = np.vstack(streams_X)
all_stream_labels = np.concatenate(frame_targets)
stream_lengths = [len(s) for s in streams_X]
print(f"Total Continuous Stream Frames: {len(all_stream_frames):,} across {len(target_words)} words.")


# ============================================================
# 3. 1D-CNN DEFINITION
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
        self.classifier = nn.Sequential(
            nn.Linear(128 * (num_features // 2), 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ============================================================
# 4. TRAIN & EVALUATE ALL MODELS ON ISOLATED + CSLR
# ============================================================

models = {
    "SVM (RBF)": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", C=10, gamma="scale", random_state=RANDOM_STATE))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
    ),
    "MLP (Neural Net)": Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPClassifier(
            hidden_layer_sizes=(256, 128), batch_size=256, max_iter=100,
            early_stopping=True, random_state=RANDOM_STATE
        ))
    ])
}

results = []
stream_df = pd.DataFrame(all_stream_frames, columns=X.columns)

def evaluate_cslr_stream(all_frame_preds):
    frame_acc = accuracy_score(all_stream_labels, all_frame_preds)
    total_edits = 0
    total_chars = 0
    exact_word_matches = 0

    idx = 0
    for length, target_word in zip(stream_lengths, target_words):
        seq_preds = all_frame_preds[idx: idx + length]
        idx += length
        decoded_word = decode_continuous_predictions(seq_preds)

        edits = levenshtein_distance(target_word, decoded_word)
        total_edits += edits
        total_chars += len(target_word)
        if decoded_word == target_word:
            exact_word_matches += 1

    cer = total_edits / max(1, total_chars)
    word_acc = exact_word_matches / len(target_words)
    wer = 1.0 - word_acc
    return frame_acc, word_acc, cer, wer


for name, clf in models.items():
    print(f"-> Training & Evaluating {name} (Isolated + CSLR)...")
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_t = time.time() - t0

    iso_preds = clf.predict(X_test)
    stream_preds = clf.predict(stream_df)
    frame_acc, word_acc, cer, wer = evaluate_cslr_stream(stream_preds)

    results.append({
        "Model": name,
        "Isolated_Test_Acc": accuracy_score(y_test, iso_preds),
        "Isolated_F1": f1_score(y_test, iso_preds, average="macro"),
        "CSLR_Frame_Acc": frame_acc,
        "CSLR_Word_Acc": word_acc,
        "CSLR_CER (Lower=Better)": cer,
        "CSLR_WER (Lower=Better)": wer,
        "Train_Time_s": train_t
    })

# 1D-CNN (Fast 12-epoch configuration)
print("-> Training & Evaluating 1D-CNN (Isolated + CSLR)...")
t0 = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_train).astype(np.float32)
X_te_s = scaler.transform(X_test).astype(np.float32)
X_st_s = scaler.transform(stream_df).astype(np.float32)

loader = DataLoader(
    TensorDataset(torch.tensor(X_tr_s).unsqueeze(1), torch.tensor(y_train.to_numpy(), dtype=torch.long)),
    batch_size=256, shuffle=True
)
cnn = Landmark1DCNN(X.shape[1], 26).to(device)
opt = torch.optim.Adam(cnn.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

cnn.train()
for _ in range(12):
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        opt.zero_grad()
        loss_fn(cnn(bx), by).backward()
        opt.step()
cnn_time = time.time() - t0

cnn.eval()
with torch.no_grad():
    iso_cnn_preds = cnn(torch.tensor(X_te_s).unsqueeze(1).to(device)).argmax(dim=1).cpu().numpy()
    stream_cnn_preds = cnn(torch.tensor(X_st_s).unsqueeze(1).to(device)).argmax(dim=1).cpu().numpy()

frame_acc, word_acc, cer, wer = evaluate_cslr_stream(stream_cnn_preds)
results.append({
    "Model": "1D-CNN",
    "Isolated_Test_Acc": accuracy_score(y_test, iso_cnn_preds),
    "Isolated_F1": f1_score(y_test, iso_cnn_preds, average="macro"),
    "CSLR_Frame_Acc": frame_acc,
    "CSLR_Word_Acc": word_acc,
    "CSLR_CER (Lower=Better)": cer,
    "CSLR_WER (Lower=Better)": wer,
    "Train_Time_s": cnn_time
})

# ============================================================
# 5. PRINT FINAL COMPARISON TABLE
# ============================================================

res_df = pd.DataFrame(results).sort_values(by="CSLR_Word_Acc", ascending=False).reset_index(drop=True)
disp = res_df.copy()
for col in ["Isolated_Test_Acc", "Isolated_F1", "CSLR_Frame_Acc", "CSLR_Word_Acc", "CSLR_CER (Lower=Better)", "CSLR_WER (Lower=Better)"]:
    disp[col] = (disp[col] * 100).map(lambda x: f"{x:.2f}%")
disp["Train_Time_s"] = disp["Train_Time_s"].map(lambda x: f"{x:.2f}s")

print("\n" + "=" * 110)
print("ISOLATED SLR vs. CONTINUOUS SLR (CSLR) EVALUATION METRICS")
print("=" * 110)
print(disp.to_string(index=False))
print("=" * 110)

out_csv = os.path.join(OUTPUT_DIR, "cslr_and_isolated_comparison.csv")
res_df.round(6).to_csv(out_csv, index=False)
print(f"\nSaved full metrics to: {out_csv}")