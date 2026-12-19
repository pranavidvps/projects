
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from cgan.model import Generator, Discriminator, NOISE_DIM


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

DEVICE = torch.device("cpu")

BATCH_SIZE = 128
EPOCHS = 50
LEARNING_RATE = 0.0002

os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# PRESERVE MISSING RIGHT-HAND REPRESENTATION
# ============================================================

def apply_hand_mask(generated_coordinates, hand_types):

    generated_coordinates = generated_coordinates.clone()

    # First 63 coordinates = left hand.
    # Last 63 coordinates = right hand.
    one_hand_mask = (hand_types == 0)

    generated_coordinates[one_hand_mask, 63:] = -1.0

    return generated_coordinates


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("Loading training data...")

coordinates = np.load(
    os.path.join(OUTPUT_DIR, "X_train_normalized.npy")
)

features = pd.read_csv(
    os.path.join(OUTPUT_DIR, "X_train.csv")
)

labels = pd.read_csv(
    os.path.join(OUTPUT_DIR, "y_train.csv")
)["target"].to_numpy()

hand_types = features["uses_two_hands"].to_numpy().astype(
    np.int64
)

# The dataset has 126 coordinates per sample.
coordinates = torch.tensor(
    coordinates,
    dtype=torch.float32
)

labels = torch.tensor(
    labels,
    dtype=torch.long
)

hand_types = torch.tensor(
    hand_types,
    dtype=torch.long
)

dataset = TensorDataset(
    coordinates,
    labels,
    hand_types
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True
)

def main():
    # ============================================================
    # INITIALIZE NETWORKS
    # ============================================================

    generator = Generator().to(DEVICE)
    discriminator = Discriminator().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer_G = torch.optim.Adam(
        generator.parameters(),
        lr=LEARNING_RATE,
        betas=(0.5, 0.999)
    )

    optimizer_D = torch.optim.Adam(
        discriminator.parameters(),
        lr=LEARNING_RATE,
        betas=(0.5, 0.999)
    )


    # ============================================================
    # TRAINING LOOP
    # ============================================================

    history = []

    print("\nStarting cGAN training...")
    print("Device:", DEVICE)
    print("Training samples:", len(dataset))
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)

    for epoch in range(EPOCHS):

        generator.train()
        discriminator.train()

        total_d_loss = 0.0
        total_g_loss = 0.0

        for real_data, real_labels, real_hands in loader:

            real_data = real_data.to(DEVICE)
            real_labels = real_labels.to(DEVICE)
            real_hands = real_hands.to(DEVICE)

            batch_size = real_data.size(0)

            real_targets = torch.ones(
                batch_size, 1, device=DEVICE
            )

            fake_targets = torch.zeros(
                batch_size, 1, device=DEVICE
            )

            # ----------------------------------------------------
            # TRAIN DISCRIMINATOR
            # ----------------------------------------------------

            optimizer_D.zero_grad()

            real_output = discriminator(
                real_data,
                real_labels,
                real_hands
            )

            real_loss = criterion(
                real_output,
                real_targets
            )

            noise = torch.randn(
                batch_size, NOISE_DIM, device=DEVICE
            )

            fake_data = generator(
                noise,
                real_labels,
                real_hands
            )

            fake_data = apply_hand_mask(fake_data, real_hands)

            fake_output = discriminator(
                fake_data.detach(),
                real_labels,
                real_hands
            )

            fake_loss = criterion(
                fake_output,
                fake_targets
            )

            d_loss = real_loss + fake_loss

            d_loss.backward()
            optimizer_D.step()

            # ----------------------------------------------------
            # TRAIN GENERATOR
            # ----------------------------------------------------

            optimizer_G.zero_grad()

            noise = torch.randn(
                batch_size, NOISE_DIM, device=DEVICE
            )

            generated_data = generator(
                noise,
                real_labels,
                real_hands
            )

            generated_data = apply_hand_mask(
                generated_data,
                real_hands
            )

            generated_output = discriminator(
                generated_data,
                real_labels,
                real_hands
            )

            g_loss = criterion(
                generated_output,
                real_targets
            )

            g_loss.backward()
            optimizer_G.step()

            total_d_loss += d_loss.item()
            total_g_loss += g_loss.item()

        average_d_loss = total_d_loss / len(loader)
        average_g_loss = total_g_loss / len(loader)

        history.append({
            "epoch": epoch + 1,
            "discriminator_loss": average_d_loss,
            "generator_loss": average_g_loss
        })

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"D Loss: {average_d_loss:.4f} | "
            f"G Loss: {average_g_loss:.4f}"
        )

        # Save checkpoints periodically.
        if (epoch + 1) % 10 == 0:

            torch.save(
                generator.state_dict(),
                os.path.join(
                    OUTPUT_DIR,
                    f"generator_masked_epoch_{epoch + 1}.pth"
                )
            )

            torch.save(
                discriminator.state_dict(),
                os.path.join(
                    OUTPUT_DIR,
                    f"discriminator_masked_epoch_{epoch + 1}.pth"
                )
            )


    # ============================================================
    # SAVE FINAL MODELS
    # ============================================================

    torch.save(
        generator.state_dict(),
        os.path.join(OUTPUT_DIR, "generator_masked_final.pth")
    )

    torch.save(
        discriminator.state_dict(),
        os.path.join(OUTPUT_DIR, "discriminator_masked_final.pth")
    )

    pd.DataFrame(history).to_csv(
        os.path.join(OUTPUT_DIR, "training_history_masked.csv"),
        index=False
    )

    print("\n========== TRAINING COMPLETE ==========")
    print("Generator saved.")
    print("Discriminator saved.")
    print("Training history saved.")

if __name__ == "__main__":
    main()