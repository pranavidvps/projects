
import numpy as np
import torch
import pandas as pd

from cgan.model import Generator, NOISE_DIM

DEVICE = torch.device("cpu")

# Problem letters and their observed hand configurations
conditions = {
    "I": (8, 0),
    "K": (10, 1),
    "L": (11, 0),
    "Q": (16, 1),
    "U": (20, 0)
}

checkpoints = [10, 20, 30, 40, 50]

SAMPLES = 500

torch.manual_seed(42)

generator = Generator().to(DEVICE)

results = []

print("\n========== CHECKPOINT DIVERSITY ANALYSIS ==========")

for epoch in checkpoints:

    checkpoint_path = (
        f"cgan/outputs/generator_masked_epoch_{epoch}.pth"
    )

    generator.load_state_dict(
        torch.load(checkpoint_path, map_location=DEVICE)
    )

    generator.eval()

    print(f"\n========== EPOCH {epoch} ==========")

    for letter, (label, hand_type) in conditions.items():

        labels = torch.full(
            (SAMPLES,), label, dtype=torch.long
        )

        hand_types = torch.full(
            (SAMPLES,), hand_type, dtype=torch.long
        )

        noise = torch.randn(SAMPLES, NOISE_DIM)

        with torch.no_grad():

            generated = generator(
                noise,
                labels,
                hand_types
            )

            generated = generated.numpy()

        # Preserve missing right-hand coordinates
        if hand_type == 0:
            generated[:, 63:] = -1.0

        diversity = generated.std(axis=0).mean()

        print(
            f"{letter}: Average coordinate std = {diversity:.5f}"
        )

        results.append({
            "epoch": epoch,
            "letter": letter,
            "generated_diversity": diversity
        })

output = pd.DataFrame(results)

output.to_csv(
    "cgan/outputs/checkpoint_diversity.csv",
    index=False
)

print("\nResults saved to checkpoint_diversity.csv")
