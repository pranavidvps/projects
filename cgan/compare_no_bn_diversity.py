
import os
import numpy as np
import pandas as pd
import torch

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
LETTERS = {
    "I": (8, 0),
    "K": (10, 1),
    "L": (11, 0),
    "Q": (16, 1),
    "U": (20, 0)
}

torch.manual_seed(42)
np.random.seed(42)


# ============================================================
# HAND MASK
# ============================================================

def apply_hand_mask(coordinates, hand_types):

    coordinates = coordinates.clone()

    one_hand_mask = hand_types == 0
    coordinates[one_hand_mask, 63:] = -1.0

    return coordinates


# ============================================================
# LOAD REAL VALIDATION DATA
# ============================================================

print("Loading real validation data...")

real_coordinates = np.load(
    os.path.join(OUTPUT_DIR, "X_val_normalized.npy")
)

real_features = pd.read_csv(
    os.path.join(OUTPUT_DIR, "X_val.csv")
)

real_labels = pd.read_csv(
    os.path.join(OUTPUT_DIR, "y_val.csv")
)["target"].to_numpy()

real_hands = real_features["uses_two_hands"].to_numpy()


# ============================================================
# LOAD GENERATORS
# ============================================================

print("Loading original generator...")

original_generator = OriginalGenerator().to(DEVICE)

original_generator.load_state_dict(
    torch.load(
        os.path.join(OUTPUT_DIR, "generator_masked_final.pth"),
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
# GENERATE SAMPLES
# ============================================================

def generate_samples(generator, label, hand_type):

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

    return generated.cpu().numpy()


# ============================================================
# DIVERSITY METRICS
# ============================================================

def calculate_metrics(samples):

    coordinate_std = np.std(samples, axis=0).mean()

    # Randomly select pairs for pairwise-distance estimation.
    pair_count = min(500, len(samples))

    first_indices = np.random.choice(
        len(samples),
        pair_count,
        replace=False
    )

    second_indices = np.random.choice(
        len(samples),
        pair_count,
        replace=True
    )

    distances = np.linalg.norm(
        samples[first_indices] - samples[second_indices],
        axis=1
    )

    return coordinate_std, distances.mean()


# ============================================================
# RUN COMPARISON
# ============================================================

results = []

print("\n========== DIVERSITY COMPARISON ==========")

for letter, (label, hand_type) in LETTERS.items():

    mask = (
        (real_labels == label) &
        (real_hands == hand_type)
    )

    real_samples = real_coordinates[mask]

    if len(real_samples) < 2:
        print(f"Skipping {letter}: insufficient real samples.")
        continue

    original_samples = generate_samples(
        original_generator,
        label,
        hand_type
    )

    no_bn_samples = generate_samples(
        no_bn_generator,
        label,
        hand_type
    )

    original_std, original_distance = calculate_metrics(
        original_samples
    )

    no_bn_std, no_bn_distance = calculate_metrics(
        no_bn_samples
    )

    real_std, real_distance = calculate_metrics(
        real_samples
    )

    results.extend([
        {
            "letter": letter,
            "model": "Real",
            "coordinate_std": real_std,
            "pairwise_distance": real_distance
        },
        {
            "letter": letter,
            "model": "Original_BN",
            "coordinate_std": original_std,
            "pairwise_distance": original_distance
        },
        {
            "letter": letter,
            "model": "No_BN",
            "coordinate_std": no_bn_std,
            "pairwise_distance": no_bn_distance
        }
    ])

    print(f"\nLETTER {letter}")
    print(
        f"Real:      std={real_std:.4f}, "
        f"distance={real_distance:.4f}"
    )
    print(
        f"Original:  std={original_std:.4f}, "
        f"distance={original_distance:.4f}"
    )
    print(
        f"No BN:     std={no_bn_std:.4f}, "
        f"distance={no_bn_distance:.4f}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_path = os.path.join(
    NO_BN_DIR,
    "diversity_comparison.csv"
)

results_df.to_csv(results_path, index=False)

print("\n========== COMPARISON COMPLETE ==========")
print("Results saved to:", results_path)
