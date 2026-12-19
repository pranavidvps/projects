
import os
import json
import numpy as np
import pandas as pd
import torch
import joblib

from sklearn.model_selection import train_test_split

from cgan.model import Generator as OriginalGenerator, NOISE_DIM
from cgan.model_no_bn import Generator as NoBNGenerator


# --------------------------------------------------
# 1. SETTINGS AND PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

DEVICE = torch.device("cpu")

SAMPLES_PER_CLASS = 500
RANDOM_STATE = 42

ORIGINAL_CHECKPOINT = os.path.join(
    BASE_DIR, "outputs", "generator_masked_final.pth"
)

NO_BN_CHECKPOINT = os.path.join(
    BASE_DIR, "outputs", "no_bn", "generator_no_bn_final.pth"
)

SCALER_PATH = os.path.join(
    BASE_DIR, "outputs", "scaler.json"
)

DATASET_PATH = os.path.join(
    PROJECT_DIR, "data", "isl_landmarks.csv"
)

CLASSIFIER_PATH = os.path.join(
    PROJECT_DIR, "trained_models", "signbridge_classifier.joblib"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "condition_consistency"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# 2. LOAD MODELS
# --------------------------------------------------

print("Loading models...")

original_generator = OriginalGenerator().to(DEVICE)
no_bn_generator = NoBNGenerator().to(DEVICE)

original_generator.load_state_dict(
    torch.load(
        ORIGINAL_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )
)

no_bn_generator.load_state_dict(
    torch.load(
        NO_BN_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )
)

original_generator.eval()
no_bn_generator.eval()

generators = {
    "Original_BN": original_generator,
    "No_BN": no_bn_generator
}

classifier = joblib.load(CLASSIFIER_PATH)

with open(SCALER_PATH, "r") as file:
    scaler_data = json.load(file)

coordinate_columns = scaler_data["coordinate_columns"]
minimum = np.array(scaler_data["minimum"])
maximum = np.array(scaler_data["maximum"])

print("Models loaded successfully.")


# --------------------------------------------------
# 3. LOAD REAL DATA
# --------------------------------------------------

print("\nLoading real dataset...")

real_df = pd.read_csv(DATASET_PATH)

# Recreate the stratified 80/20 split used in preparation.
_, real_validation_df = train_test_split(
    real_df,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=real_df["target"]
)

print("Real validation shape:", real_validation_df.shape)


# --------------------------------------------------
# 4. NORMALIZE REAL COORDINATES
# --------------------------------------------------

def normalize_real_coordinates(data):

    coordinates = data[coordinate_columns].to_numpy(
        dtype=np.float32
    )

    normalized = (
        2 * (coordinates - minimum) /
        (maximum - minimum)
    ) - 1

    # Preserve the absent right-hand placeholder
    one_hand_mask = (
        data["uses_two_hands"].to_numpy() == 0
    )

    normalized[one_hand_mask, 63:] = -1.0

    return normalized


real_validation_coordinates = normalize_real_coordinates(
    real_validation_df
)


# --------------------------------------------------
# 5. GENERATE SAMPLES
# --------------------------------------------------

def generate_samples(generator, label, hand_type, noise):

    noise_tensor = torch.tensor(
        noise,
        dtype=torch.float32,
        device=DEVICE
    )

    labels = torch.full(
        (len(noise),),
        label,
        dtype=torch.long,
        device=DEVICE
    )

    hand_types = torch.full(
        (len(noise),),
        hand_type,
        dtype=torch.long,
        device=DEVICE
    )

    with torch.no_grad():
        generated = generator(
            noise_tensor,
            labels,
            hand_types
        )

    generated = generated.cpu().numpy()

    if hand_type == 0:
        generated[:, 63:] = -1.0

    return generated


# --------------------------------------------------
# 6. PREPARE CLASSIFIER INPUT
# --------------------------------------------------

def prepare_classifier_input(generated, hand_type):

    original_coordinates = (
        ((generated + 1) / 2) * (maximum - minimum)
    ) + minimum

    if hand_type == 0:
        original_coordinates[:, 63:] = -1.0

    hand_column = np.full(
        (len(generated), 1),
        hand_type
    )

    combined = np.column_stack([
        hand_column,
        original_coordinates
    ])

    return pd.DataFrame(
        combined,
        columns=classifier.feature_names_in_
    )


# --------------------------------------------------
# 7. VALID HAND CONFIGURATIONS
# --------------------------------------------------

VALID_HAND_TYPES = {
    0: 1,   # A
    1: 1,   # B
    2: 0,   # C
    3: 1,   # D
    4: 1,   # E
    5: 1,   # F
    6: 1,   # G
    7: 1,   # H
    8: 0,   # I
    9: 1,   # J
    10: 1,  # K
    11: 0,  # L
    12: 1,  # M
    13: 1,  # N
    14: 0,  # O
    15: 1,  # P
    16: 1,  # Q
    17: 1,  # R
    18: 1,  # S
    19: 1,  # T
    20: 0,  # U
    21: 0,  # V
    22: 1,  # W
    23: 1,  # X
    24: 1,  # Y
    25: 1   # Z
}


# --------------------------------------------------
# 8. COMPARE REAL AND GENERATED DISTRIBUTIONS
# --------------------------------------------------

print("\nStarting 26-letter consistency experiment...\n")

rng = np.random.default_rng(42)

results = []

for model_name, generator in generators.items():

    print(f"\nMODEL: {model_name}")
    print("-" * 50)

    for label in range(26):

        letter = chr(label + ord("A"))
        hand_type = VALID_HAND_TYPES[label]

        # Select real validation samples for this letter
        real_mask = (
            (real_validation_df["target"].to_numpy() == label) &
            (
                real_validation_df["uses_two_hands"].to_numpy()
                == hand_type
            )
        )

        real_samples = real_validation_coordinates[real_mask]

        if len(real_samples) == 0:
            print(f"Skipping {letter}: no real validation samples.")
            continue

        # Generate fixed-size sample
        noise = rng.normal(
            0,
            1,
            size=(SAMPLES_PER_CLASS, NOISE_DIM)
        ).astype(np.float32)

        generated_samples = generate_samples(
            generator,
            label,
            hand_type,
            noise
        )

        # Compare means
        real_mean = np.mean(real_samples, axis=0)
        generated_mean = np.mean(generated_samples, axis=0)

        mean_difference = np.mean(
            np.abs(real_mean - generated_mean)
        )

        # Compare standard deviations
        real_std = np.std(real_samples, axis=0)
        generated_std = np.std(generated_samples, axis=0)

        std_difference = np.mean(
            np.abs(real_std - generated_std)
        )

        # Average diversity
        generated_diversity = np.mean(generated_std)
        real_diversity = np.mean(real_std)

        # SVM recognition
        classifier_input = prepare_classifier_input(
            generated_samples,
            hand_type
        )

        predictions = classifier.predict(classifier_input)

        recognition_accuracy = np.mean(
            predictions == label
        )

        unique, counts = np.unique(
            predictions,
            return_counts=True
        )

        prediction_distribution = {
            chr(int(pred) + ord("A")): int(count)
            for pred, count in zip(unique, counts)
        }

        results.append({
            "model": model_name,
            "letter": letter,
            "real_sample_count": len(real_samples),
            "generated_sample_count": len(generated_samples),
            "mean_difference": mean_difference,
            "std_difference": std_difference,
            "real_diversity": real_diversity,
            "generated_diversity": generated_diversity,
            "recognition_accuracy": recognition_accuracy,
            "prediction_distribution": str(
                prediction_distribution
            )
        })

        print(
            f"{letter}: "
            f"Mean diff={mean_difference:.5f} | "
            f"Std diff={std_difference:.5f} | "
            f"Recognition={recognition_accuracy * 100:.2f}%"
        )


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_path = os.path.join(
    OUTPUT_DIR,
    "condition_consistency_results.csv"
)

results_df.to_csv(output_path, index=False)


# --------------------------------------------------
# 10. MODEL-LEVEL SUMMARY
# --------------------------------------------------

summary = results_df.groupby("model").agg(
    average_mean_difference=("mean_difference", "mean"),
    average_std_difference=("std_difference", "mean"),
    average_real_diversity=("real_diversity", "mean"),
    average_generated_diversity=("generated_diversity", "mean"),
    average_recognition_accuracy=("recognition_accuracy", "mean")
).reset_index()

summary_path = os.path.join(
    OUTPUT_DIR,
    "model_consistency_summary.csv"
)

summary.to_csv(summary_path, index=False)


# --------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 70)
print("26-LETTER CONSISTENCY RESULTS")
print("=" * 70)

print(
    results_df[
        [
            "model",
            "letter",
            "mean_difference",
            "std_difference",
            "recognition_accuracy"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 70)
print("MODEL-LEVEL SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\nExperiment completed!")

print("Detailed results:", output_path)
print("Model summary:", summary_path)
