
import os
import json
import numpy as np
import pandas as pd
import torch
import joblib

from cgan.model import Generator as OriginalGenerator, NOISE_DIM
from cgan.model_no_bn import Generator as NoBNGenerator


# --------------------------------------------------
# 1. PATHS AND SETTINGS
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
    BASE_DIR, "outputs", "noise_sensitivity"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# 2. LOAD MODELS AND CLASSIFIER
# --------------------------------------------------

print("Loading generators and classifier...")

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

classifier = joblib.load(CLASSIFIER_PATH)

with open(SCALER_PATH, "r") as file:
    scaler_data = json.load(file)

minimum = np.array(scaler_data["minimum"])
maximum = np.array(scaler_data["maximum"])

print("Models loaded successfully.")


# --------------------------------------------------
# 3. GENERATE SAMPLES
# --------------------------------------------------

def generate_samples(generator, letter, noise):

    label = LETTER_TO_LABEL[letter]
    hand_type = VALID_HAND_TYPES[letter]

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
# 4. CONVERT TO CLASSIFIER INPUT FORMAT
# --------------------------------------------------

def prepare_classifier_input(generated, hand_type):

    # Inverse MinMax scaling
    original_coordinates = (
        ((generated + 1) / 2) * (maximum - minimum)
    ) + minimum

    # Restore original missing-hand placeholder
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
# 5. RUN NOISE-SENSITIVITY EXPERIMENT
# --------------------------------------------------

all_results = []

generators = {
    "Original_BN": original_generator,
    "No_BN": no_bn_generator
}

# Same random seed means both models receive identical
# noise vectors for each letter.
rng = np.random.default_rng(42)

print("\nStarting noise-sensitivity experiment...\n")

for letter in TEST_LETTERS:

    print(f"Testing letter {letter}...")

    hand_type = VALID_HAND_TYPES[letter]

    # Generate one fixed set of latent noise vectors.
    # Both generators will receive exactly this same set.
    noise = rng.normal(
        0,
        1,
        size=(SAMPLES_PER_CLASS, NOISE_DIM)
    ).astype(np.float32)

    for model_name, generator in generators.items():

        generated = generate_samples(
            generator,
            letter,
            noise
        )

        # Landmark variation
        coordinate_std = np.mean(
            np.std(generated, axis=0)
        )

        # Average pairwise distance between generated samples
        sample_distances = []

        for i in range(0, len(generated), 2):
            if i + 1 < len(generated):
                distance = np.linalg.norm(
                    generated[i] - generated[i + 1]
                )
                sample_distances.append(distance)

        average_distance = np.mean(sample_distances)

        # SVM recognition
        classifier_input = prepare_classifier_input(
            generated,
            hand_type
        )

        predictions = classifier.predict(classifier_input)

        target_label = LETTER_TO_LABEL[letter]

        recognition_accuracy = np.mean(
            predictions == target_label
        )

        # Prediction distribution
        unique, counts = np.unique(
            predictions,
            return_counts=True
        )

        prediction_distribution = {
            chr(int(label) + ord("A")): int(count)
            for label, count in zip(unique, counts)
        }

        result = {
            "letter": letter,
            "model": model_name,
            "coordinate_std": coordinate_std,
            "average_pair_distance": average_distance,
            "recognition_accuracy": recognition_accuracy,
            "prediction_distribution": str(
                prediction_distribution
            )
        }

        all_results.append(result)

        print(f"  Model: {model_name}")
        print(f"  Coordinate std: {coordinate_std:.5f}")
        print(f"  Average pair distance: {average_distance:.5f}")
        print(
            f"  SVM recognition: "
            f"{recognition_accuracy * 100:.2f}%"
        )
        print(
            f"  Predictions: {prediction_distribution}\n"
        )


# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

output_path = os.path.join(
    OUTPUT_DIR,
    "noise_sensitivity_results.csv"
)

results_df.to_csv(output_path, index=False)

print("Experiment completed!")
print(f"Results saved to: {output_path}")

print("\nFINAL COMPARISON")
print(
    results_df[
        [
            "letter",
            "model",
            "coordinate_std",
            "average_pair_distance",
            "recognition_accuracy"
        ]
    ].to_string(index=False)
)
