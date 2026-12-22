
import numpy as np
import pandas as pd

# Load real training data
X_real = pd.read_csv("cgan/outputs/X_train.csv")
y_real = pd.read_csv("cgan/outputs/y_train.csv").values.ravel()

# Load normalized real coordinates
real_normalized = np.load(
    "cgan/outputs/X_train_normalized.npy"
)

# Load generated samples
generated = pd.read_csv(
    "cgan/outputs/generated_evaluation_valid.csv"
)

# Problem letters
problem_letters = {
    8: "I",
    10: "K",
    11: "L",
    16: "Q",
    20: "U"
}

print("========== PROBLEM LETTER COMPARISON ==========")

for label, letter in problem_letters.items():

    real_mask = y_real == label

    real_data = real_normalized[real_mask]

    gen_data = generated[
        generated["target"] == label
    ][[f"coordinate_{i}" for i in range(126)]].to_numpy()

    print(f"\nLETTER: {letter}")

    print("Real samples:", len(real_data))
    print("Generated samples:", len(gen_data))

    print(
        "Real mean:", round(float(real_data.mean()), 4),
        "| Generated mean:", round(float(gen_data.mean()), 4)
    )

    print(
        "Real std:", round(float(real_data.std()), 4),
        "| Generated std:", round(float(gen_data.std()), 4)
    )

    print(
        "Mean absolute difference:",
        round(float(np.abs(real_data.mean(axis=0) -
                           gen_data.mean(axis=0)).mean()), 4)
    )

    print(
        "Std absolute difference:",
        round(float(np.abs(real_data.std(axis=0) -
                           gen_data.std(axis=0)).mean()), 4)
    )
