"""The plant models' network: GRU encoder over the history + GRU-cell decoder over the planned inputs."""
import torch
import torch.nn as nn

from tmpc.models.gru import GRUEncoder


class DynamicsDecoder(nn.Module):
    """Rolls the encoder state forward under a planned action sequence and the known exogenous
    inputs, predicting the (standardized) targets at each of the next H steps: (B, hidden), (B, H, in_dim) -> (B, H, n_targets)."""

    def __init__(self, hidden=128, in_dim=9, n_targets=8):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh())
        self.cell = nn.GRUCell(hidden, hidden)
        self.out = nn.Linear(hidden, n_targets)

    def forward(self, h, future):
        preds = []
        for j in range(future.shape[1]):
            h = self.cell(self.inp(future[:, j]), h)
            preds.append(self.out(h))
        return torch.stack(preds, dim=1)


class DynamicsModel(nn.Module):
    """(B, K, in_dim) history window, (B, H, dec_in_dim) planned and known future inputs -> (B, H, n_targets)."""

    def __init__(self, in_dim, dec_in_dim, n_targets, hidden=128):
        super().__init__()
        self.encoder = GRUEncoder(in_dim, hidden)
        self.decoder = DynamicsDecoder(hidden, dec_in_dim, n_targets)

    def forward(self, window, future):
        return self.decoder(self.encoder(window), future)
