"""Per-CDU load series and sliding windows.

Series: the Acme traces (tmpc/data/traces.py, read only) at their own 15 s step; a CDU's load is the sum of its
3 blade groups (kW). Splits: train = acme_train (May 16 - Jul 15 2023), val = acme_val (Jul 16-31), test = acme_test
(Aug 1-18). Valves follow each group's power, so a CDU's 3 blades stay within ~0.1 K of each other and its hottest
blade follows the CDU sum, not the split.

Windows are univariate: a sample is one CDU c and a forecast origin t; history = load[t-L:t, c], target =
load[t:t+H, c]. The model sees the history scaled by the train mean/std (one scaler for all CDUs) and predicts the
change from the last history value, scaled by the train std (so predicting zero is persistence). Windows that touch a
gap-filling row (trace 'valid') are left out. `stride` = steps between consecutive origins, from `first` (default L;
evaluation uses the longest lookback, so every lookback is scored on the same windows).
"""
import numpy as np
import torch

from tmpc.utils import device

STEP_S = 15
N_CDU = 5
SPLITS = ('train', 'val', 'test')


def cdu_load(split):
    """-> load (T, 5) kW, valid (T,) bool of acme_<split>."""
    from tmpc.data.traces import load_trace
    tr = load_trace(f'acme_{split}')
    load = tr['trace'][:, :15].reshape(-1, N_CDU, 3).sum(2) / 1e3
    return load.astype(np.float32), np.asarray(tr['valid']).astype(bool)


class Scaler:
    def __init__(self, load):
        self.mean, self.std = float(load.mean()), float(load.std())

    def __repr__(self):
        return f'Scaler(mean={self.mean:.2f} kW, std={self.std:.2f} kW)'


class Windows:
    """All (CDU, origin) samples of one split at a given lookback L, horizon H (steps) and stride."""

    def __init__(self, split, L, H, stride, scaler, splits_load=None, first=None):
        load, valid = splits_load or cdu_load(split)
        T = len(load)
        span = max(first or L, L)                  # history span checked for gaps (the same for every L when first is set)
        t = np.arange(span, T - H + 1, stride)
        bad = np.r_[0, np.cumsum(~valid)]
        t = t[bad[t + H] - bad[t - span] == 0]
        c, t = np.meshgrid(np.arange(N_CDU), t, indexing='ij')
        self.c, self.t = torch.as_tensor(c.ravel(), device=device), torch.as_tensor(t.ravel(), device=device)
        self.load = torch.as_tensor(load, device=device)
        self.x = (self.load - scaler.mean) / scaler.std
        self.ar_l, self.ar_h = torch.arange(-L, 0, device=device), torch.arange(0, H, device=device)
        self.L, self.H, self.std = L, H, scaler.std

    def __len__(self):
        return len(self.t)

    def batch(self, rows):
        """-> history (B, L, 1) scaled, target change (B, H) scaled, last value (B,) kW, true future (B, H) kW."""
        c, t = self.c[rows], self.t[rows]
        hist = self.x[t[:, None] + self.ar_l, c[:, None]]
        last = self.load[t - 1, c]
        fut = self.load[t[:, None] + self.ar_h, c[:, None]]
        return hist[..., None], (fut - last[:, None]) / self.std, last, fut
