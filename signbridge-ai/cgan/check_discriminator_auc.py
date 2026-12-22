
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import roc_auc_score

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

# Load validation data
real_data = np.load("cgan/outputs/X_val_normalized.npy")

features = pd.read_csv("cgan/outputs/X_val.csv")
labels = pd.read_csv("cgan/outputs/y_val.csv")["target"].to_numpy()

hand_types = features["uses_two_hands"].to_numpy().astype(np.int64)

real_data = torch.tensor(real_data, dtype=torch.float32)

generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

results = []

print("\n========== DISCRIMINATOR ROC-AUC ANALYSIS ==========")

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

        mask = (
            (labels == label) &
            (hand_types == hand_type)
        )

        real_samples = real_data[mask][:SAMPLES]

        if len(real_samples) < 2:
            print(f"{letter}: Insufficient real samples")
            continue

        count = len(real_samples)

        condition_labels = torch.full(
            (count,), label, dtype=torch.long
        )

        condition_hands = torch.full(
            (count,), hand_type, dtype=torch.long
        )

        noise = torch.randn(count, NOISE_DIM)

        with torch.no_grad():

            fake_samples = generator(
                noise,
                condition_labels,
                condition_hands
            )

            if hand_type == 0:
                fake_samples[:, 63:] = -1.0

            real_logits = discriminator(
                real_samples,
                condition_labels,
                condition_hands
            ).squeeze().numpy()

            fake_logits = discriminator(
                fake_samples,
                condition_labels,
                condition_hands
            ).squeeze().numpy()

        # Real = 1, Fake = 0
        scores = np.concatenate([real_logits, fake_logits])

        true_labels = np.concatenate([
            np.ones(count),
            np.zeros(count)
        ])

        auc = roc_auc_score(true_labels, scores)

        print(
            f"{letter} | "
            f"AUC: {auc:.4f} | "
            f"Real logit mean: {real_logits.mean():.4f} | "
            f"Fake logit mean: {fake_logits.mean():.4f}"
        )

        results.append({
            "epoch": epoch,
            "letter": letter,
            "roc_auc": auc,
            "real_logit_mean": real_logits.mean(),
            "fake_logit_mean": fake_logits.mean()
        })

pd.DataFrame(results).to_csv(
    "cgan/outputs/discriminator_auc.csv",
    index=False
)

print("\nResults saved to discriminator_auc.csv")
