"""A trained CDU load forecaster on a running CoolingEnv, for the plant MPC (tmpc/control/plant_mpc.py,
preview=cdu[@<model>_L<minutes>] or cdu90[@<model>_q_L<minutes>]).

At env.row (a minute boundary), each CDU's measured load over the last L steps (trace rows before env.row only, also
from before the episode start: the plant would have logged them) -> forecast of the next H steps per CDU; returned as
per-minute means (H / 4, CDUs) kW (any number of CDUs: the model is per CDU). A quantile model (<name>_q_L<minutes>) also gives its P90: quantiles(env).
"""
import numpy as np
import torch

from tmpc.forecasting import experiments as ex
from tmpc.forecasting.train import splits
from tmpc.utils import device


class OnlineForecaster:
    def __init__(self, stem='cnn1d_L60'):
        name, L_min = stem.rsplit('_L', 1)
        path = ex._ckpt(name, int(L_min))
        assert path.exists(), f'{path} is missing: run scripts/train_load_forecast.py'
        self.model, _ = ex.get_model(name, int(L_min))
        self.L = int(L_min) * ex.STEPS_PER_MIN
        self.scaler = splits()[1]
        self._load = {}

    def __call__(self, env):
        return self.quantiles(env)[0]

    def quantiles(self, env):
        """-> P50, P90 (H / 4, 5) kW each (P90 = P50 for a point forecaster); a multi-quantile model (<name>_mq)
        gives one array per level of its QUANTILES."""
        if env.trace not in self._load:
            from tmpc.envs.cooling_env import exogenous
            raw = exogenous(env.trace)[0]
            self._load[env.trace] = (raw.reshape(len(raw), -1, 3).sum(2) / 1e3).astype(np.float32)
        load = self._load[env.trace]
        n = load.shape[1]
        assert env.row >= self.L, env.row
        hist = load[env.row - self.L:env.row].T                                          # (CDUs, L)
        x = torch.as_tensor((hist - self.scaler.mean) / self.scaler.std, device=device)[..., None]
        with torch.no_grad():
            qs = self.model.quantiles(x) if hasattr(self.model, 'quantiles') else (self.model(x),) * 2
        minute = lambda q: np.maximum((hist[:, -1:] + q.cpu().numpy() * self.scaler.std).T
                                      .reshape(-1, ex.STEPS_PER_MIN, n).mean(1), 0)        # (H / 4, CDUs)
        return tuple(minute(q) for q in qs)
