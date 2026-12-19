
import numpy as np
import pandas as pd

real = np.load("cgan/outputs/X_train_normalized.npy")

labels = pd.read_csv(
    "cgan/outputs/y_train.csv"
).values.ravel()

generated = pd.read_csv(
    "cgan/outputs/generated_evaluation_valid.csv"
)

problem_letters = {
    8: "I",
    10: "K",
    11: "L",
    16: "Q",
    20: "U"
}

print("\n========== SAMPLE DIVERSITY ANALYSIS ==========")

for label, letter in problem_letters.items():

    real_samples = real[labels == label]

    generated_samples = generated[
        generated["target"] == label
    ][
        [f"coordinate_{i}" for i in range(126)]
    ].to_numpy()

    # Average standard deviation across coordinates
    real_diversity = real_samples.std(axis=0).mean()
    generated_diversity = generated_samples.std(axis=0).mean()

    # Average pairwise distance between samples.
    # Use a random subset to keep computation manageable.
    rng = np.random.default_rng(42)

    real_subset = real_samples[
        rng.choice(len(real_samples), 300, replace=False)
    ]

    generated_subset = generated_samples[
        rng.choice(len(generated_samples), 300, replace=False)
    ]

    def average_pairwise_distance(data):
        distances = []

        for i in range(0, len(data), 2):
            if i + 1 < len(data):
                distances.append(
                    np.linalg.norm(data[i] - data[i + 1])
                )

        return np.mean(distances)

    real_distance = average_pairwise_distance(real_subset)
    generated_distance = average_pairwise_distance(generated_subset)

    print(f"\nLETTER: {letter}")
    print(f"Real average coordinate std:      {real_diversity:.4f}")
    print(f"Generated average coordinate std: {generated_diversity:.4f}")
    print(f"Real sample pair distance:        {real_distance:.4f}")
    print(f"Generated sample pair distance:   {generated_distance:.4f}")
