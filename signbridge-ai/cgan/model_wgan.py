
import torch
import torch.nn as nn


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

NOISE_DIM = 64
NUM_CLASSES = 26
NUM_COORDINATES = 126

LABEL_EMBEDDING_DIM = 16
HAND_EMBEDDING_DIM = 4


# --------------------------------------------------
# GENERATOR
# --------------------------------------------------

class Generator(nn.Module):

    def __init__(self):

        super().__init__()

        self.label_embedding = nn.Embedding(
            NUM_CLASSES,
            LABEL_EMBEDDING_DIM
        )

        self.hand_embedding = nn.Embedding(
            2,
            HAND_EMBEDDING_DIM
        )

        input_dim = (
            NOISE_DIM
            + LABEL_EMBEDDING_DIM
            + HAND_EMBEDDING_DIM
        )

        self.network = nn.Sequential(

            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, NUM_COORDINATES),
            nn.Tanh()
        )

    def forward(self, noise, labels, hand_types):

        label_features = self.label_embedding(labels)

        hand_features = self.hand_embedding(hand_types)

        combined = torch.cat(
            [
                noise,
                label_features,
                hand_features
            ],
            dim=1
        )

        generated = self.network(combined)

        return generated


# --------------------------------------------------
# CRITIC
# --------------------------------------------------

class Critic(nn.Module):

    def __init__(self):

        super().__init__()

        self.label_embedding = nn.Embedding(
            NUM_CLASSES,
            LABEL_EMBEDDING_DIM
        )

        self.hand_embedding = nn.Embedding(
            2,
            HAND_EMBEDDING_DIM
        )

        input_dim = (
            NUM_COORDINATES
            + LABEL_EMBEDDING_DIM
            + HAND_EMBEDDING_DIM
        )

        self.network = nn.Sequential(

            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),

            nn.Linear(128, 1)
        )

    def forward(self, coordinates, labels, hand_types):

        label_features = self.label_embedding(labels)

        hand_features = self.hand_embedding(hand_types)

        combined = torch.cat(
            [
                coordinates,
                label_features,
                hand_features
            ],
            dim=1
        )

        score = self.network(combined)

        return score


# --------------------------------------------------
# ARCHITECTURE TEST
# --------------------------------------------------

if __name__ == "__main__":

    batch_size = 8

    generator = Generator()
    critic = Critic()

    noise = torch.randn(
        batch_size,
        NOISE_DIM
    )

    labels = torch.randint(
        0,
        NUM_CLASSES,
        (batch_size,)
    )

    hand_types = torch.randint(
        0,
        2,
        (batch_size,)
    )

    # Generate landmark coordinates
    generated_coordinates = generator(
        noise,
        labels,
        hand_types
    )

    # Score generated coordinates
    critic_scores = critic(
        generated_coordinates,
        labels,
        hand_types
    )

    print("WGAN-GP Architecture Test")
    print("-" * 40)

    print(
        "Generator output:",
        generated_coordinates.shape
    )

    print(
        "Critic output:",
        critic_scores.shape
    )

    print(
        "Generator BatchNorm layers:",
        sum(
            isinstance(layer, nn.BatchNorm1d)
            for layer in generator.modules()
        )
    )

    print(
        "Critic BatchNorm layers:",
        sum(
            isinstance(layer, nn.BatchNorm1d)
            for layer in critic.modules()
        )
    )

    print(
        "Generator output range:",
        generated_coordinates.min().item(),
        "to",
        generated_coordinates.max().item()
    )

    print("\nArchitecture test completed!")
