
import os
import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

CONSISTENCY_PATH = os.path.join(
    OUTPUT_DIR,
    "condition_consistency",
    "condition_consistency_results.csv"
)

NOISE_PATH = os.path.join(
    OUTPUT_DIR,
    "noise_sensitivity",
    "noise_sensitivity_results.csv"
)

LABEL_PATH = os.path.join(
    OUTPUT_DIR,
    "condition_sensitivity",
    "label_influence_results.csv"
)

REPORT_DIR = os.path.join(
    OUTPUT_DIR,
    "final_analysis"
)

os.makedirs(REPORT_DIR, exist_ok=True)


# --------------------------------------------------
# 2. LOAD EXPERIMENT RESULTS
# --------------------------------------------------

print("Loading previous experiment results...")

consistency = pd.read_csv(CONSISTENCY_PATH)
noise = pd.read_csv(NOISE_PATH)
label_influence = pd.read_csv(LABEL_PATH)

print("All experiment results loaded.")


# --------------------------------------------------
# 3. MODEL-LEVEL COMPARISON
# --------------------------------------------------

model_summary = consistency.groupby("model").agg(
    average_mean_difference=("mean_difference", "mean"),
    average_std_difference=("std_difference", "mean"),
    average_real_diversity=("real_diversity", "mean"),
    average_generated_diversity=("generated_diversity", "mean"),
    average_recognition=("recognition_accuracy", "mean")
).reset_index()

# Add average noise sensitivity measurements
noise_summary = noise.groupby("model").agg(
    average_noise_coordinate_std=("coordinate_std", "mean"),
    average_noise_pair_distance=("average_pair_distance", "mean"),
    average_noise_recognition=("recognition_accuracy", "mean")
).reset_index()

model_summary = model_summary.merge(
    noise_summary,
    on="model"
)

model_summary["diversity_gap_ratio"] = (
    model_summary["average_real_diversity"] /
    model_summary["average_generated_diversity"]
)

model_summary["recognition_percentage"] = (
    model_summary["average_recognition"] * 100
)

print("\nMODEL-LEVEL COMPARISON")
print("=" * 80)

print(
    model_summary.round(5).to_string(index=False)
)


# --------------------------------------------------
# 4. LETTER-WISE COMPARISON
# --------------------------------------------------

letter_comparison = consistency.pivot(
    index="letter",
    columns="model",
    values="recognition_accuracy"
).reset_index()

letter_comparison = letter_comparison.rename(columns={
    "Original_BN": "original_bn_accuracy",
    "No_BN": "no_bn_accuracy"
})

letter_comparison["accuracy_difference"] = (
    letter_comparison["no_bn_accuracy"] -
    letter_comparison["original_bn_accuracy"]
)

def select_better_model(row):

    original = row["original_bn_accuracy"]
    no_bn = row["no_bn_accuracy"]

    if np.isclose(original, no_bn):
        return "Tie"

    if original > no_bn:
        return "Original_BN"

    return "No_BN"


letter_comparison["better_model"] = (
    letter_comparison.apply(select_better_model, axis=1)
)

print("\nLETTER-WISE RECOGNITION COMPARISON")
print("=" * 80)

print(
    letter_comparison.round(4).to_string(index=False)
)


# --------------------------------------------------
# 5. COUNT LETTERS WON BY EACH MODEL
# --------------------------------------------------

wins = letter_comparison["better_model"].value_counts()

original_wins = int(wins.get("Original_BN", 0))
no_bn_wins = int(wins.get("No_BN", 0))
ties = int(wins.get("Tie", 0))

print("\nLETTER-WISE WINS")
print("=" * 80)

print("Original BN wins:", original_wins)
print("No-BN wins:", no_bn_wins)
print("Ties:", ties)


# --------------------------------------------------
# 6. LABEL INFLUENCE SUMMARY
# --------------------------------------------------

label_summary = label_influence.groupby("model").agg(
    average_label_distance=("mean_same_noise_distance", "mean"),
    minimum_label_distance=("mean_same_noise_distance", "min"),
    maximum_label_distance=("mean_same_noise_distance", "max")
).reset_index()

print("\nLABEL INFLUENCE SUMMARY")
print("=" * 80)

print(label_summary.round(5).to_string(index=False))


# --------------------------------------------------
# 7. AUTOMATIC FINDINGS
# --------------------------------------------------

original_row = model_summary[
    model_summary["model"] == "Original_BN"
].iloc[0]

no_bn_row = model_summary[
    model_summary["model"] == "No_BN"
].iloc[0]

findings = []

if (
    no_bn_row["average_generated_diversity"] >
    original_row["average_generated_diversity"]
):
    findings.append(
        "No-BN produces greater average landmark diversity."
    )

if (
    no_bn_row["average_recognition"] >
    original_row["average_recognition"]
):
    findings.append(
        "No-BN has higher overall SVM recognition accuracy."
    )
else:
    findings.append(
        "Original BN has higher overall SVM recognition accuracy."
    )

if (
    no_bn_row["average_mean_difference"] <
    original_row["average_mean_difference"]
):
    findings.append(
        "No-BN has a lower average coordinate mean difference."
    )
else:
    findings.append(
        "Original BN has a lower average coordinate mean difference."
    )

if (
    no_bn_row["average_std_difference"] <
    original_row["average_std_difference"]
):
    findings.append(
        "No-BN has a lower average coordinate standard deviation difference."
    )
else:
    findings.append(
        "Original BN has a lower average coordinate standard deviation difference."
    )

findings.append(
    f"Original BN performs better on {original_wins} letters."
)

findings.append(
    f"No-BN performs better on {no_bn_wins} letters."
)

findings.append(
    "Neither model should be considered a validated ISL sign generator "
    "without further evaluation and expert validation."
)


# --------------------------------------------------
# 8. SAVE FINAL REPORTS
# --------------------------------------------------

model_summary_path = os.path.join(
    REPORT_DIR,
    "final_model_comparison.csv"
)

letter_path = os.path.join(
    REPORT_DIR,
    "final_letter_comparison.csv"
)

label_path = os.path.join(
    REPORT_DIR,
    "final_label_influence.csv"
)

findings_path = os.path.join(
    REPORT_DIR,
    "final_findings.txt"
)

model_summary.to_csv(model_summary_path, index=False)
letter_comparison.to_csv(letter_path, index=False)
label_summary.to_csv(label_path, index=False)

with open(findings_path, "w", encoding="utf-8") as file:

    file.write("FINAL cGAN EXPERIMENT ANALYSIS\n")
    file.write("=" * 60 + "\n\n")

    for index, finding in enumerate(findings, start=1):
        file.write(f"{index}. {finding}\n")

print("\nFINAL FINDINGS")
print("=" * 80)

for index, finding in enumerate(findings, start=1):
    print(f"{index}. {finding}")


# --------------------------------------------------
# 9. COMPLETION
# --------------------------------------------------

print("\nFinal analysis completed.")

print("\nReports saved in:")
print(REPORT_DIR)

print("\nGenerated files:")
print("- final_model_comparison.csv")
print("- final_letter_comparison.csv")
print("- final_label_influence.csv")
print("- final_findings.txt")
