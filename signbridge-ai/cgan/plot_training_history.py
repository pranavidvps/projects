
import pandas as pd
import matplotlib.pyplot as plt

history = pd.read_csv(
    "cgan/outputs/training_history_masked.csv"
)

plt.figure(figsize=(10, 5))

plt.plot(
    history["epoch"],
    history["discriminator_loss"],
    label="Discriminator Loss"
)

plt.plot(
    history["epoch"],
    history["generator_loss"],
    label="Generator Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("cGAN Training Loss Across 50 Epochs")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "cgan/outputs/training_loss_plot.png",
    dpi=300
)

plt.show()

print("Training loss plot saved successfully.")
