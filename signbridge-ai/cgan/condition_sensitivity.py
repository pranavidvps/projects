
import os
import json
import numpy as np
import pandas as pd
import torch
import joblib

from itertools import combinations

from cgan.model import Generator as OriginalGenerator, NOISE_DIM
from cgan.model_no_bn import Generator as NoBNGenerator


# --------------------------------------------------
# 1. SETTINGS AND PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

DEVICE = torch.device("cpu")
SAMPLES_PER_CLASS = 500

TEST_LETTERS = ["C", "I", "K", "T", "U"]

LETTER_TO_LABEL = {
    letter: ord(letter) - ord("A")
    for letter in TEST_LETTERS
}

VALID_HAND_TYPES = {
    "C": 0,
    "I": 0,
    "K": 1,
    "T": 1,
    "U": 0
}

ORIGINAL_CHECKPOINT = os.path.join(
    BASE_DIR, "outputs", "generator_masked_final.pth"
)

NO_BN_CHECKPOINT = os.path.join(
    BASE_DIR, "outputs", "no_bn", "generator_no_bn_final.pth"
)

SCALER_PATH = os.path.join(
    BASE_DIR, "outputs", "scaler.json"
)

CLASSIFIER_PATH = os.path.join(
    PROJECT_DIR, "trained_models", "signbridge_classifier.joblib"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "condition_sensitivity"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# 2. LOAD MODELS, SCALER AND CLASSIFIER
# --------------------------------------------------

print("Loading models and classifier...")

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

minimum = np.array(scaler_data["minimum"])
maximum = np.array(scaler_data["maximum"])

print("All models loaded successfully.")


# --------------------------------------------------
# 3. GENERATE LANDMARKS
# --------------------------------------------------

def generate_samples(generator, letter, hand_type, noise):

    label = LETTER_TO_LABEL[letter]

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

    # Restore absent right-hand coordinates
    if hand_type == 0:
        generated[:, 63:] = -1.0

    return generated


# --------------------------------------------------
# 4. PREPARE CLASSIFIER INPUT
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
# 5. GENERATE EACH LETTER USING IDENTICAL NOISE
# --------------------------------------------------

print("\nGenerating samples...")

rng = np.random.default_rng(42)

# One shared noise matrix for every tested letter
shared_noise = rng.normal(
    0,
    1,
    size=(SAMPLES_PER_CLASS, NOISE_DIM)
).astype(np.float32)

generated_data = {}

recognition_results = []

for model_name, generator in generators.items():

    print(f"\nModel: {model_name}")

    generated_data[model_name] = {}

    for letter in TEST_LETTERS:

        hand_type = VALID_HAND_TYPES[letter]

        generated = generate_samples(
            generator,
            letter,
            hand_type,
            shared_noise
        )

        generated_data[model_name][letter] = generated

        classifier_input = prepare_classifier_input(
            generated,
            hand_type
        )

        predictions = classifier.predict(classifier_input)

        expected_label = LETTER_TO_LABEL[letter]

        accuracy = np.mean(
            predictions == expected_label
        )

        unique, counts = np.unique(
            predictions,
            return_counts=True
        )

        prediction_distribution = {
            chr(int(label) + ord("A")): int(count)
            for label, count in zip(unique, counts)
        }

        recognition_results.append({
            "model": model_name,
            "letter": letter,
            "hand_type": hand_type,
            "recognition_accuracy": accuracy,
            "prediction_distribution": str(
                prediction_distribution
            )
        })

        print(
            f"  {letter}: "
            f"{accuracy * 100:.2f}% recognition"
        )


# --------------------------------------------------
# 6. TEST LABEL INFLUENCE
# --------------------------------------------------

print("\nMeasuring label influence...")

label_results = []

# Compare only letters with the same hand configuration.
# This isolates the effect of changing the class label
# from the effect of changing the hand configuration.

hand_groups = {
    "Left_only": ["C", "I", "U"],
    "Both_hands": ["K", "T"]
}

for model_name in generators:

    for group_name, letters in hand_groups.items():

        for letter_a, letter_b in combinations(letters, 2):

            samples_a = generated_data[model_name][letter_a]
            samples_b = generated_data[model_name][letter_b]

            # Compare outputs generated from the SAME noise.
            distances = np.linalg.norm(
                samples_a - samples_b,
                axis=1
            )

            mean_distance = np.mean(distances)
            median_distance = np.median(distances)

            label_results.append({
                "model": model_name,
                "hand_group": group_name,
                "letter_a": letter_a,
                "letter_b": letter_b,
                "mean_same_noise_distance": mean_distance,
                "median_same_noise_distance": median_distance
            })

            print(
                f"{model_name}: {letter_a} vs {letter_b} "
                f"-> Mean distance: {mean_distance:.5f}"
            )


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

recognition_df = pd.DataFrame(recognition_results)
label_df = pd.DataFrame(label_results)

recognition_path = os.path.join(
    OUTPUT_DIR,
    "condition_recognition_results.csv"
)

label_path = os.path.join(
    OUTPUT_DIR,
    "label_influence_results.csv"
)

recognition_df.to_csv(
    recognition_path,
    index=False
)

label_df.to_csv(
    label_path,
    index=False
)


# --------------------------------------------------
# 8. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("CLASS RECOGNITION RESULTS")
print("=" * 60)

print(
    recognition_df[
        [
            "model",
            "letter",
            "recognition_accuracy"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 60)
print("LABEL INFLUENCE RESULTS")
print("=" * 60)

print(
    label_df.to_string(index=False)
)

print("\nExperiment completed!")

print(f"Recognition results: {recognition_path}")
print(f"Label influence results: {label_path}")
