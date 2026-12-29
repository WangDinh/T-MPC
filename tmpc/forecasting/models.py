"""Direct multi-step forecasters: (B, L, n_feat) history -> (B, H) in one pass."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMModel(nn.Module):
    def __init__(self, n_feat, n_out, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, layers, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden, n_out)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class CNN1DModel(nn.Module):
    def __init__(self, n_feat, n_out, lookback, filters=64, kernel=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_feat, filters, kernel, padding=kernel // 2), nn.ReLU(),
            nn.Conv1d(filters, filters, kernel, padding=kernel // 2), nn.ReLU())
        self.fc = nn.Linear(filters * lookback, n_out)

    def forward(self, x):
        return self.fc(self.conv(x.permute(0, 2, 1)).flatten(1))


class TransformerModel(nn.Module):
    def __init__(self, n_feat, n_out, lookback, d_model=64, nhead=4, layers=2):
        super().__init__()
        self.proj = nn.Linear(n_feat, d_model)
        pos = torch.arange(lookback)[:, None]
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(lookback, d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer('pe', pe)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers)
        self.fc = nn.Linear(d_model, n_out)

    def forward(self, x):
        return self.fc(self.enc(self.proj(x) + self.pe)[:, -1, :])


class RidgeModel(nn.Module):
    """Ridge regression on the flattened history (closed form, fit in train.fit_ridge)."""

    def __init__(self, n_feat, n_out, lookback):
        super().__init__()
        self.register_buffer('W', torch.zeros(lookback * n_feat + 1, n_out))

    def forward(self, x):
        X = torch.cat([x.flatten(1), torch.ones(len(x), 1, device=x.device)], 1)
        return X @ self.W


class QuantileModel(nn.Module):
    """A base model with 2H outputs -> P50 and P90 of each step (P90 = P50 + softplus, so never below P50).
    forward() returns the P50, so evaluation treats it as a point forecast; quantiles() returns both."""
    QUANTILES = (0.5, 0.9)

    def __init__(self, base):
        super().__init__()
        self.base = base

    def quantiles(self, x):
        out = self.base(x)
        p50, raw = out.chunk(2, dim=1)
        return p50, p50 + F.softplus(raw)

    def forward(self, x):
        return self.quantiles(x)[0]


class MultiQuantileModel(nn.Module):
    """As QuantileModel with more levels (the quantile sweep of the plant MPC's temperature check): the base has
    len(QUANTILES) * H outputs; each level is the one below plus a softplus, so they never cross."""
    QUANTILES = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)

    def __init__(self, base):
        super().__init__()
        self.base = base

    def quantiles(self, x):
        parts = self.base(x).chunk(len(self.QUANTILES), dim=1)
        out = [parts[0]]
        for raw in parts[1:]:
            out.append(out[-1] + F.softplus(raw))
        return tuple(out)

    def forward(self, x):
        return self.quantiles(x)[0]


def build(name, L, H, n_feat=1):
    """name: lstm, cnn1d, transformer, ridge; '<name>_q' = the same with P50 + P90 outputs (QuantileModel)."""
    if name.endswith('_q'):
        return QuantileModel(build(name[:-2], L, 2 * H, n_feat))
    if name.endswith('_mq'):                   # P50 ... P99 (MultiQuantileModel)
        return MultiQuantileModel(build(name[:-3], L, len(MultiQuantileModel.QUANTILES) * H, n_feat))
    return {'lstm': lambda: LSTMModel(n_feat, H), 'cnn1d': lambda: CNN1DModel(n_feat, H, L),
            'transformer': lambda: TransformerModel(n_feat, H, L), 'ridge': lambda: RidgeModel(n_feat, H, L)}[name]()
