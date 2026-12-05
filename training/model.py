"""PyTorch dataset, seed helper, and MLP architecture for Steam popularity prediction."""

import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


# Fix all random seeds for reproducible training runs.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Wrap NumPy feature and label arrays as a PyTorch Dataset.
class SteamDataset(Dataset):
    # Store features as float32 and class labels as int64 tensors.
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    # Return the number of samples in this split.
    def __len__(self):
        return len(self.y)

    # Return one (features, label) pair by index.
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# Feed-forward Multi-Layer Perceptron with Linear -> ReLU -> Dropout hidden blocks.
class MLP(nn.Module):
    # Build hidden layers of equal width followed by a linear output layer.
    def __init__(self, input_dim, n_layers, hidden_size, dropout, num_classes=3):
        super().__init__()
        layers = []
        in_features = input_dim

        for _ in range(n_layers):
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_features = hidden_size

        # Final linear layer outputs raw logits for the 3 popularity tiers.
        layers.append(nn.Linear(in_features, num_classes))
        self.net = nn.Sequential(*layers)

    # Run a forward pass through the sequential network.
    def forward(self, x):
        return self.net(x)
