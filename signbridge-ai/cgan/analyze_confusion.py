
import pandas as pd
import numpy as np

matrix = pd.read_csv(
    "cgan/outputs/generated_confusion_matrix.csv",
    index_col=0
)

letters = matrix.index.tolist()

print("========== MISCLASSIFICATION ANALYSIS ==========")

for i, letter in enumerate(letters):
    row = matrix.iloc[i].to_numpy()
    total = row.sum()
    correct = row[i]
    accuracy = correct / total if total else 0

    mistakes = []

    for j, count in enumerate(row):
        if i != j and count > 0:
            mistakes.append((letters[j], int(count)))

    mistakes.sort(key=lambda x: x[1], reverse=True)

    print(f"\n{letter}: {correct}/{total} correct ({accuracy*100:.1f}%)")

    if mistakes:
        print("Most confused with:", mistakes[:3])
    else:
        print("No misclassifications")


print("\n========== OVERALL PREDICTION DISTRIBUTION ==========")

prediction_counts = matrix.sum(axis=0)

for letter, count in prediction_counts.items():
    print(f"{letter}: {count}")
