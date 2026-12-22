
import pandas as pd

history = pd.read_csv(
    "cgan/outputs/training_history_masked.csv"
)

print("\n========== TRAINING HISTORY ==========")

print("\nColumns:")
print(history.columns.tolist())

print("\nFirst 10 epochs:")
print(history.head(10).to_string(index=False))

print("\nLast 10 epochs:")
print(history.tail(10).to_string(index=False))

print("\nTraining statistics:")

for column in history.columns:
    if column.lower().startswith(("g_", "d_")) or "loss" in column.lower():
        print(f"\n{column}")
        print(f"  Initial: {history[column].iloc[0]:.4f}")
        print(f"  Final:   {history[column].iloc[-1]:.4f}")
        print(f"  Minimum: {history[column].min():.4f}")
        print(f"  Maximum: {history[column].max():.4f}")
