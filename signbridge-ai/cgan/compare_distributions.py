import numpy as np
import pandas as pd

# Load real normalized coordinates
real_coordinates = np.load(
    "cgan/outputs/X_train_normalized.npy"
)

# Load real features and labels separately
real_metadata = pd.read_csv(
    "cgan/outputs/X_train.csv"
)

real_labels = pd.read_csv(
    "cgan/outputs/y_train.csv"
).iloc[:, 0].to_numpy()

# Load generated samples
generated = pd.read_csv(
    "cgan/outputs/generated_evaluation.csv"
)

generated_coordinates = generated.iloc[:, 2:].to_numpy()

real_hand_types = real_metadata["uses_two_hands"].to_numpy()

mean_differences = []
std_differences = []
results = []

print("\n========== MATCHED CONDITION EVALUATION ==========")

for label in range(26):
    for hand_type in [0, 1]:

        # Match real samples by label and hand configuration
        real_mask = (
            (real_labels == label) &
            (real_hand_types == hand_type)
        )

        real_group = real_coordinates[real_mask]

        # Match generated samples by the same conditions
        generated_mask = (
            (generated["target"].to_numpy() == label) &
            (generated["uses_two_hands"].to_numpy() == hand_type)
        )

        generated_group = generated_coordinates[generated_mask]

        if len(real_group) == 0 or len(generated_group) == 0:
            print(f"Skipping label {label}, hand type {hand_type}")
            continue

        real_mean = np.mean(real_group, axis=0)
        generated_mean = np.mean(generated_group, axis=0)

        real_std = np.std(real_group, axis=0)
        generated_std = np.std(generated_group, axis=0)

        mean_diff = np.mean(np.abs(real_mean - generated_mean))
        std_diff = np.mean(np.abs(real_std - generated_std))

        mean_differences.append(mean_diff)
        std_differences.append(std_diff)

        results.append({
            "letter": chr(65 + label),
            "hand_type": hand_type,
            "real_samples": len(real_group),
            "generated_samples": len(generated_group),
            "mean_difference": mean_diff,
            "std_difference": std_diff
        })

        print(
            f"{chr(65 + label)} | "
            f"Hand: {hand_type} | "
            f"Real: {len(real_group)} | "
            f"Generated: {len(generated_group)} | "
            f"Mean diff: {mean_diff:.4f} | "
            f"Std diff: {std_diff:.4f}"
        )

results_df = pd.DataFrame(results)

results_df.to_csv(
    "cgan/outputs/distribution_comparison.csv",
    index=False
)

print("\n========== OVERALL RESULTS ==========")

print(
    "Average coordinate mean difference:",
    round(float(np.mean(mean_differences)), 4)
)

print(
    "Average coordinate standard deviation difference:",
    round(float(np.mean(std_differences)), 4)
)

print("\nDetailed results saved to:")
print("cgan/outputs/distribution_comparison.csv")