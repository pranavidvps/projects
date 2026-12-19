
import numpy as np
import pandas as pd
import torch

from cgan.model import Generator, Discriminator, NOISE_DIM

DEVICE = torch.device("cpu")
SAMPLES = 2000

torch.manual_seed(123)

# Load real validation data
real_data = np.load("cgan/outputs/X_val_normalized.npy")

features = pd.read_csv("cgan/outputs/X_val.csv")
labels = pd.read_csv("cgan/outputs/y_val.csv")["target"].to_numpy()

hand_types = features["uses_two_hands"].to_numpy().astype(np.int64)

# Convert to tensors
real_data = torch.tensor(real_data, dtype=torch.float32)
labels = torch.tensor(labels, dtype=torch.long)
hand_types = torch.tensor(hand_types, dtype=torch.long)

# Select a reproducible validation subset
rng = np.random.default_rng(123)
indices = rng.choice(len(real_data), SAMPLES, replace=False)

real_batch = real_data[indices].to(DEVICE)
label_batch = labels[indices].to(DEVICE)
hand_batch = hand_types[indices].to(DEVICE)

generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

checkpoints = [10, 20, 30, 40, 50]

print("\n========== DISCRIMINATOR BALANCE ==========")

for epoch in checkpoints:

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

    with torch.no_grad():

        noise = torch.randn(SAMPLES, NOISE_DIM)

        fake_batch = generator(
            noise,
            label_batch,
            hand_batch
        )

        one_hand_mask = hand_batch == 0
        fake_batch[one_hand_mask, 63:] = -1.0

        real_logits = discriminator(
            real_batch,
            label_batch,
            hand_batch
        )

        fake_logits = discriminator(
            fake_batch,
            label_batch,
            hand_batch
        )

        real_probabilities = torch.sigmoid(real_logits)
        fake_probabilities = torch.sigmoid(fake_logits)

        real_accuracy = (
            real_probabilities >= 0.5
        ).float().mean().item()

        fake_accuracy = (
            fake_probabilities < 0.5
        ).float().mean().item()

        total_accuracy = (
            real_accuracy + fake_accuracy
        ) / 2

    print(f"\nEPOCH {epoch}")
    print(f"Real average probability: {real_probabilities.mean().item():.4f}")
    print(f"Fake average probability: {fake_probabilities.mean().item():.4f}")
    print(f"Real classification accuracy: {real_accuracy:.4f}")
    print(f"Fake classification accuracy: {fake_accuracy:.4f}")
    print(f"Overall discriminator accuracy: {total_accuracy:.4f}")
