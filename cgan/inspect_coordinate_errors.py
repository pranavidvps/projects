
import numpy as np
import pandas as pd

real_normalized = np.load("cgan/outputs/X_train_normalized.npy")

y_real = pd.read_csv(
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

for label, letter in problem_letters.items():

    real_data = real_normalized[y_real == label]

    generated_data = generated[
        generated["target"] == label
    ][
        [f"coordinate_{i}" for i in range(126)]
    ].to_numpy()

    mean_difference = np.abs(
        real_data.mean(axis=0) -
        generated_data.mean(axis=0)
    )

    std_difference = np.abs(
        real_data.std(axis=0) -
        generated_data.std(axis=0)
    )

    print("\n" + "=" * 55)
    print(f"LETTER: {letter}")
    print("=" * 55)

    # Left hand: coordinates 0–62
    left_error = mean_difference[:63].mean()

    # Right hand: coordinates 63–125
    right_error = mean_difference[63:].mean()

    print(f"Left-hand mean difference:  {left_error:.4f}")
    print(f"Right-hand mean difference: {right_error:.4f}")

    # Find the 10 coordinates with the largest mean mismatch
    worst_indices = np.argsort(mean_difference)[-10:][::-1]

    print("\nTop 10 mismatched coordinates:")

    for index in worst_indices:
        print(
            f"Coordinate {index:3d} | "
            f"Mean difference: {mean_difference[index]:.4f} | "
            f"Std difference: {std_difference[index]:.4f}"
        )
