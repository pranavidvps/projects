
import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

NOISE_DIM = 64
NUM_CLASSES = 26
NUM_COORDINATES = 126

LABEL_EMBED_DIM = 16
HAND_EMBED_DIM = 4


# ============================================================
# GENERATOR
# ============================================================

class Generator(nn.Module):

    def __init__(self):
        super().__init__()

        self.label_embedding = nn.Embedding(
            NUM_CLASSES,
            LABEL_EMBED_DIM
        )

        self.hand_embedding = nn.Embedding(
            2,
            HAND_EMBED_DIM
        )

        input_dim = (
            NOISE_DIM
            + LABEL_EMBED_DIM
            + HAND_EMBED_DIM
        )

        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, NUM_COORDINATES),
            nn.Tanh()
        )

    def forward(self, noise, labels, hand_types):

        label_features = self.label_embedding(labels)
        hand_features = self.hand_embedding(hand_types)

        combined = torch.cat(
            [noise, label_features, hand_features],
            dim=1
        )

        return self.network(combined)


# ============================================================
# DISCRIMINATOR
# ============================================================

class Discriminator(nn.Module):

    def __init__(self):
        super().__init__()

        self.label_embedding = nn.Embedding(
            NUM_CLASSES,
            LABEL_EMBED_DIM
        )

        self.hand_embedding = nn.Embedding(
            2,
            HAND_EMBED_DIM
        )

        input_dim = (
            NUM_COORDINATES
            + LABEL_EMBED_DIM
            + HAND_EMBED_DIM
        )

        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(128, 1)
        )

    def forward(self, coordinates, labels, hand_types):

        label_features = self.label_embedding(labels)
        hand_features = self.hand_embedding(hand_types)

        combined = torch.cat(
            [coordinates, label_features, hand_features],
            dim=1
        )

        return self.network(combined)
