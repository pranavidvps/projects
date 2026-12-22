
import os
import json
import numpy as np
import pandas as pd
import torch
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from cgan.model import Generator as OriginalGenerator, NOISE_DIM
from cgan.model_no_bn import Generator as NoBNGenerator


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
NO_BN_DIR = os.path.join(OUTPUT_DIR, "no_bn")

DEVICE = torch.device("cpu")

SAMPLES_PER_CLASS = 500
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# Only generate combinations observed in the real dataset.
# 0 = left hand only
# 1 = both hands

VALID_HAND_TYPES = {
    0: 1,  # A
    1: 1,  # B
    2: 0,  # C
    3: 1,  # D
    4: 1,  # E
    5: 1,  # F
    6: 1,  # G
    7: 1,  # H
    8: 0,  # I
    9: 1,  # J
    10: 1, # K
    11: 0, # L
    12: 1, # M
    13: 1, # N
    14: 0, # O
    15: 1, # P
    16: 1, # Q
    17: 1, # R
    18: 1, # S
    19: 1, # T
    20: 0, # U
    21: 0, # V
    22: 1, # W
    23: 1, # X
    24: 1, # Y
    25: 1  # Z
}

torch.manual_seed(42)
np.random.seed(42)


# ============================================================
# LOAD CLASSIFIER AND SCALER
# ============================================================

print("Loading SVM classifier...")

PROJECT_DIR = os.path.dirname(BASE_DIR)

classifier = joblib.load(
    os.path.join(
        PROJECT_DIR,
        "trained_models",
        "signbridge_classifier.joblib"
    )
)

with open(
    os.path.join(OUTPUT_DIR, "scaler.json"),
    "r"
) as file:

    scaler = json.load(file)

minimum = np.array(scaler["minimum"])
maximum = np.array(scaler["maximum"])


# ============================================================
# LOAD GENERATORS
# ============================================================

print("Loading original generator...")

original_generator = OriginalGenerator().to(DEVICE)

original_generator.load_state_dict(
    torch.load(
        os.path.join(
            OUTPUT_DIR,
            "generator_masked_final.pth"
        ),
        map_location=DEVICE,
        weights_only=True
    )
)

original_generator.eval()


print("Loading no-BatchNorm generator...")

no_bn_generator = NoBNGenerator().to(DEVICE)

no_bn_generator.load_state_dict(
    torch.load(
        os.path.join(
            NO_BN_DIR,
            "generator_no_bn_final.pth"
        ),
        map_location=DEVICE,
        weights_only=True
    )
)

no_bn_generator.eval()


# ============================================================
# HAND MASK
# ============================================================

def apply_hand_mask(coordinates, hand_types):

    coordinates = coordinates.clone()

    one_hand_mask = hand_types == 0

    coordinates[one_hand_mask, 63:] = -1.0

    return coordinates


# ============================================================
# GENERATE SAMPLES
# ============================================================

def generate_dataset(generator):

    all_samples = []

    for label in range(26):

        hand_type = VALID_HAND_TYPES[label]

        labels = torch.full(
            (SAMPLES_PER_CLASS,),
            label,
            dtype=torch.long,
            device=DEVICE
        )

        hand_types = torch.full(
            (SAMPLES_PER_CLASS,),
            hand_type,
            dtype=torch.long,
            device=DEVICE
        )

        noise = torch.randn(
            SAMPLES_PER_CLASS,
            NOISE_DIM,
            device=DEVICE
        )

        with torch.no_grad():

            generated = generator(
                noise,
                labels,
                hand_types
            )

            generated = apply_hand_mask(
                generated,
                hand_types
            )

        generated = generated.cpu().numpy()

        for i in range(SAMPLES_PER_CLASS):

            row = {
                "target": label,
                "uses_two_hands": hand_type
            }

            for coordinate_index in range(126):

                row[f"coordinate_{coordinate_index}"] = (
                    generated[i, coordinate_index]
                )

            all_samples.append(row)

        print(
            f"Generated {SAMPLES_PER_CLASS} samples "
            f"for {LETTERS[label]}"
        )

    return pd.DataFrame(all_samples)


# ============================================================
# EVALUATE GENERATED DATA
# ============================================================

def evaluate_generator(generated, model_name):

    y_true = generated["target"].to_numpy()

    hand_types = generated[
        "uses_two_hands"
    ].to_numpy()

    normalized = generated[
        [f"coordinate_{i}" for i in range(126)]
    ].to_numpy()

    # Reverse Min-Max normalization from [-1, 1].
    original_coordinates = (
        ((normalized + 1) / 2)
        * (maximum - minimum)
        + minimum
    )

    # Restore missing right-hand placeholders.
    one_hand_mask = hand_types == 0

    original_coordinates[
        one_hand_mask, 63:
    ] = -1.0

    # Reconstruct classifier input.
    X_generated = pd.DataFrame(
        np.column_stack([
            hand_types,
            original_coordinates
        ]),
        columns=classifier.feature_names_in_
    )

    y_pred = classifier.predict(X_generated)

    accuracy = accuracy_score(y_true, y_pred)

    print(f"\n========== {model_name} ==========")

    print(
        "Recognition accuracy:",
        round(accuracy * 100, 2),
        "%"
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=range(26),
        target_names=LETTERS,
        zero_division=0,
        output_dict=True
    )

    print("\nClassification report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=range(26),
            target_names=LETTERS,
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=range(26)
    )

    # Save confusion matrix.
    matrix_path = os.path.join(
        NO_BN_DIR,
        f"{model_name.lower()}_confusion_matrix.csv"
    )

    pd.DataFrame(
        matrix,
        index=LETTERS,
        columns=LETTERS
    ).to_csv(matrix_path)

    # Save generated samples.
    samples_path = os.path.join(
        NO_BN_DIR,
        f"{model_name.lower()}_generated_samples.csv"
    )

    generated.to_csv(
        samples_path,
        index=False
    )

    print("Confusion matrix saved:", matrix_path)
    print("Generated samples saved:", samples_path)

    return {
        "model": model_name,
        "accuracy": accuracy,
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"]
    }


# ============================================================
# MAIN
# ============================================================

def main():

    os.makedirs(NO_BN_DIR, exist_ok=True)

    print("\nGenerating samples from original model...")

    original_samples = generate_dataset(
        original_generator
    )

    print("\nGenerating samples from no-BatchNorm model...")

    no_bn_samples = generate_dataset(
        no_bn_generator
    )

    original_results = evaluate_generator(
        original_samples,
        "Original_BN"
    )

    no_bn_results = evaluate_generator(
        no_bn_samples,
        "No_BN"
    )

    # Save side-by-side comparison.
    comparison = pd.DataFrame([
        original_results,
        no_bn_results
    ])

    comparison_path = os.path.join(
        NO_BN_DIR,
        "recognition_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    print("\n========== FINAL COMPARISON ==========")
    print(comparison.to_string(index=False))

    print("\nComparison saved to:", comparison_path)


if __name__ == "__main__":
    main()
