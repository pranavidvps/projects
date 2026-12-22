
import numpy as np
import pandas as pd
import torch

from cgan.model import Generator, Discriminator, NOISE_DIM

DEVICE = torch.device("cpu")
SAMPLES = 500

conditions = {
    "I": (8, 0),
    "K": (10, 1),
    "L": (11, 0),
    "Q": (16, 1),
    "U": (20, 0)
}

# Load real validation samples
real_data = np.load("cgan/outputs/X_val_normalized.npy")

features = pd.read_csv("cgan/outputs/X_val.csv")
labels = pd.read_csv("cgan/outputs/y_val.csv")["target"].to_numpy()

hand_types = features["uses_two_hands"].to_numpy().astype(np.int64)

real_data = torch.tensor(real_data, dtype=torch.float32)
labels = torch.tensor(labels, dtype=torch.long)
hand_types = torch.tensor(hand_types, dtype=torch.long)

generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

print("\n========== LETTER-WISE DISCRIMINATOR ANALYSIS ==========")

for epoch in [10, 20, 30, 40, 50]:

    generator.load_state_dict(
        torch.load(
            f"cgan/outputs/generator_masked_epoch_{epoch}.pth",
            map_location=DEVICE
        )
    )

    discriminator.load_state_dict(
        torch.load(
            f"cgan/outputs/discriminator_masked_epoch_{epoch}.pth",
            map_location=DEVICE
        )
    )

    generator.eval()
    discriminator.eval()

    print(f"\n========== EPOCH {epoch} ==========")

    for letter, (label, hand_type) in conditions.items():

        # Select real validation samples for this letter
        mask = (
            (labels.numpy() == label) &
            (hand_types.numpy() == hand_type)
        )

        real_samples = real_data[mask][:SAMPLES]

        if len(real_samples) == 0:
            print(f"{letter}: No real validation samples found")
            continue

        condition_labels = torch.full(
            (SAMPLES,), label, dtype=torch.long
        )

        condition_hands = torch.full(
            (SAMPLES,), hand_type, dtype=torch.long
        )

        noise = torch.randn(SAMPLES, NOISE_DIM)

        with torch.no_grad():

            fake_samples = generator(
                noise,
                condition_labels,
                condition_hands
            )

            if hand_type == 0:
                fake_samples[:, 63:] = -1.0

            real_output = discriminator(
                real_samples,
                condition_labels[:len(real_samples)],
                condition_hands[:len(real_samples)]
            )

            fake_output = discriminator(
                fake_samples,
                condition_labels,
                condition_hands
            )

            real_prob = torch.sigmoid(real_output)
            fake_prob = torch.sigmoid(fake_output)

            real_accuracy = (
                real_prob >= 0.5
            ).float().mean().item()

            fake_accuracy = (
                fake_prob < 0.5
            ).float().mean().item()

        print(
            f"{letter} | "
            f"Real accuracy: {real_accuracy:.3f} | "
            f"Fake accuracy: {fake_accuracy:.3f} | "
            f"Real probability: {real_prob.mean().item():.3f} | "
            f"Fake probability: {fake_prob.mean().item():.3f}"
        )
