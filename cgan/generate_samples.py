
import numpy as np
import pandas as pd
import torch

from cgan.model import Generator, NOISE_DIM

DEVICE = torch.device("cpu")
SAMPLES_PER_CONDITION = 500


def main():
    generator = Generator().to(DEVICE)

    generator.load_state_dict(
        torch.load(
            "cgan/outputs/generator_masked_final.pth",
            map_location=DEVICE
        )
    )

    generator.eval()

    # Only use hand configurations present in the real dataset.
    valid_hand_types = {
        0: 1, 1: 1, 2: 0, 3: 1, 4: 1, 5: 1,
        6: 1, 7: 1, 8: 0, 9: 1, 10: 1, 11: 0,
        12: 1, 13: 1, 14: 0, 15: 1, 16: 1, 17: 1,
        18: 1, 19: 1, 20: 0, 21: 0, 22: 1, 23: 1,
        24: 1, 25: 1
    }

    all_samples = []

    with torch.no_grad():

        for label, hand_type in valid_hand_types.items():

            labels = torch.full(
                (SAMPLES_PER_CONDITION,),
                label,
                dtype=torch.long
            )

            hand_types = torch.full(
                (SAMPLES_PER_CONDITION,),
                hand_type,
                dtype=torch.long
            )

            noise = torch.randn(
                SAMPLES_PER_CONDITION,
                NOISE_DIM
            )

            generated = generator(
                noise,
                labels,
                hand_types
            )

            # Keep absent right-hand coordinates at -1.
            if hand_type == 0:
                generated[:, 63:] = -1.0

            generated = generated.numpy()

            for i in range(SAMPLES_PER_CONDITION):

                row = np.concatenate([
                    [label, hand_type],
                    generated[i]
                ])

                all_samples.append(row)

    columns = [
        "target",
        "uses_two_hands"
    ] + [
        f"coordinate_{i}" for i in range(126)
    ]

    output = pd.DataFrame(
        all_samples,
        columns=columns
    )

    output.to_csv(
        "cgan/outputs/generated_evaluation_valid.csv",
        index=False
    )

    print("Generated samples:", len(output))
    print("Valid combinations:", len(valid_hand_types))
    print("Samples per combination:", SAMPLES_PER_CONDITION)
    print("Saved to cgan/outputs/generated_evaluation_valid.csv")


if __name__ == "__main__":
    main()
