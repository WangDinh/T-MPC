import torch
import torch.nn as nn


class GRUEncoder(nn.Module):
    """Causal encoder over a history window: (B, K, in_dim) -> (B, hidden).

    Inputs are standardized with buffers set from the training data (set_input_stats).
    """

    def __init__(self, in_dim=15, hidden=128, num_layers=1):
        super().__init__()
        self.in_dim, self.hidden, self.num_layers = in_dim, hidden, num_layers
        self.register_buffer('in_mean', torch.zeros(in_dim))
        self.register_buffer('in_std', torch.ones(in_dim))
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh())
        self.gru = nn.GRU(hidden, hidden, num_layers=num_layers, batch_first=True)

    def set_input_stats(self, mean, std):
        self.in_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.in_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-6))

    def forward(self, x):
        out, _ = self.gru(self.inp((x - self.in_mean) / self.in_std))
        return out[:, -1]
