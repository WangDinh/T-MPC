"""Plant model: the plant split into small models for the plant MPC (tmpc/control/plant_mpc.py), as LC-Opt splits its agents
(one cabinet/CDU agent shared by all CDUs + one cooling-tower agent): the model sizes do not grow with the number of
CDUs. Trained on the whole-plant CoolingEnv rollouts (data/plant_rollouts/, tmpc/data/plant_rollouts.py), 1-min step.

The CDUs couple to the rest of the plant only through the facility water loop:
- CDU model (one, shared by the 5 CDUs; each rollout gives 5 samples per minute):
    window (K, 16)  own state: 3 blade temps, CDU supply / return, facility-side flow, pump power, 3 group loads,
                    facility supply temperature (the coupling input); own previous action: supply, Δp, 3 valves
    future (H, 9)   own planned action (supply, Δp, 3 valves), own 3 group loads, facility supply temperature
    target (H, 5)   change of: 3 blade temps, pump power, facility-side flow
- Tower model (one; sees only plant totals):
    window (K, 9)   fan power, tower leaving, facility supply / return, tower setpoint, wet-bulb, total heat
                    (sum of the loads + pump power, kW), total facility flow; previous tower offset
    future (H, 4)   tower offset, wet-bulb, total heat, total facility flow
    target (H, 3)   change of: facility supply temperature, fan power, facility return temperature
Future inputs at minute t+h are the values at the start of that minute (the facility supply temperature, total heat
and flow come from the data in training; in the MPC from the tower model, the load forecast + pump power held, and
the flow held). GRU encoder + GRU-cell decoder (tmpc/models/dynamics.py), inputs standardized inside the model,
targets scaled by their RMS per horizon step and channel, MSE loss, early stopping on the acme_val rollouts.
"""
import time

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from tmpc.data.plant_rollouts import INPUT, STATE
from tmpc.models.dynamics import DynamicsModel
from tmpc.paths import PLANT_ROLLOUTS_DIR
from tmpc.utils import device

N_CDU = 5
S, I = {n: i for i, n in enumerate(STATE)}, {n: i for i, n in enumerate(INPUT)}
CDU_TARGETS = ['blade0', 'blade1', 'blade2', 'pump_kW', 'facility_flow']
TOWER_TARGETS = ['facility_supply_C', 'fan_kW', 'facility_return_C']
CDU_DIMS, TOWER_DIMS = (16, 9, 5), (9, 4, 3)


def _cdu_state_cols(c, S=S):
    return ([S[f'blade_C_{c}{k}'] for k in range(3)] + [S[f'supply_C_{c}'], S[f'return_C_{c}'], S[f'facility_flow_{c}'],
            S[f'pump_kW_{c}']] + [S[f'power_kW_{c}{k}'] for k in range(3)] + [S['facility_supply_C']])


def _cdu_action_cols(c, I=I):
    return [I[f'a_supply_C_{c}'], I[f'a_dp_psi_{c}']] + [I[f'a_valve_{c}{k}'] for k in range(3)]


def cdu_arrays(state, inputs, c):
    """state (E, M+1, 56), inputs (E, M, 42) -> encoder features (E, M+1, 16), decoder inputs (E, M, 9), targets
    (E, M+1, 5) for CDU c."""
    act = inputs[..., _cdu_action_cols(c)]
    prev = np.concatenate([act[:, :1], act], 1)
    enc = np.concatenate([state[..., _cdu_state_cols(c)], prev], -1)
    dec = np.concatenate([act, inputs[..., [I[f'load_kW_{c}{k}'] for k in range(3)]],
                          state[:, :-1, [S['facility_supply_C']]]], -1)
    targ = state[..., [S[f'blade_C_{c}{k}'] for k in range(3)] + [S[f'pump_kW_{c}'], S[f'facility_flow_{c}']]]
    return enc.astype(np.float32), dec.astype(np.float32), targ.astype(np.float32)


def plant_totals(state):
    """-> total heat (sum of the 15 loads + 5 pump powers, kW), total facility flow (kg/s), (...,) each."""
    load = state[..., [S[f'power_kW_{c}{k}'] for c in range(N_CDU) for k in range(3)]].sum(-1)
    pump = state[..., [S[f'pump_kW_{c}'] for c in range(N_CDU)]].sum(-1)
    flow = state[..., [S[f'facility_flow_{c}'] for c in range(N_CDU)]].sum(-1)
    return load + pump, flow


def tower_arrays(state, inputs):
    heat, flow = plant_totals(state)
    off = inputs[..., [I['a_tower_offset_K']]]
    prev = np.concatenate([off[:, :1], off], 1)
    enc = np.concatenate([state[..., [S['fan_kW'], S['tower_leaving_C'], S['facility_supply_C'], S['facility_return_C'],
                                      S['tower_set_C'], S['wetbulb_C']]], heat[..., None], flow[..., None], prev], -1)
    load_next = inputs[..., [I[f'load_kW_{c}{k}'] for c in range(N_CDU) for k in range(3)]].sum(-1)
    pump_now = state[:, :-1, [S[f'pump_kW_{c}'] for c in range(N_CDU)]].sum(-1)
    dec = np.concatenate([off, inputs[..., [I['wetbulb_mean_C']]], (load_next + pump_now)[..., None],
                          flow[:, :-1, None]], -1)
    targ = state[..., [S[n] for n in TOWER_TARGETS]]
    return enc.astype(np.float32), dec.astype(np.float32), targ.astype(np.float32)


def build_arrays(kind, split):
    state, inputs = load_split(split)
    if kind == 'tower':
        return tower_arrays(state, inputs)
    parts = [cdu_arrays(state, inputs, c) for c in range(N_CDU)]
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))


def load_split(split):
    with np.load(PLANT_ROLLOUTS_DIR / f'{split}.npz') as f:
        assert list(f['state_names']) == STATE and list(f['input_names']) == INPUT
        return f['state'], f['inputs']


class PlantModel(nn.Module):
    def __init__(self, in_dim, dec_dim, n_targets, hidden=128, horizon=60):
        super().__init__()
        self.wm = DynamicsModel(in_dim, dec_dim, n_targets, hidden)
        self.register_buffer('dec_mean', torch.zeros(dec_dim))
        self.register_buffer('dec_std', torch.ones(dec_dim))
        self.register_buffer('t_std', torch.ones(horizon, n_targets))

    def forward(self, window, future):
        return self.wm(window, (future - self.dec_mean) / self.dec_std)

    def predict(self, window, future):
        """-> predicted change since now in physical units (B, H', T)."""
        return self(window, future) * self.t_std[:future.shape[1]]


class Windows:
    def __init__(self, enc, dec, targ, K, H):
        E, M1, _ = enc.shape
        e_i, t_i = np.meshgrid(np.arange(E), np.arange(K - 1, M1 - H), indexing='ij')
        self.idx = torch.as_tensor(np.stack([e_i.ravel(), t_i.ravel()], 1), device=device)
        self.enc, self.dec, self.targ = (torch.as_tensor(a, device=device) for a in (enc, dec, targ))
        self.ar_k, self.ar_h = torch.arange(-K + 1, 1, device=device), torch.arange(0, H, device=device)
        self.K, self.H = K, H

    def __len__(self):
        return len(self.idx)

    def batch(self, rows):
        e, t = self.idx[rows].T
        win = self.enc[e[:, None], t[:, None] + self.ar_k]
        fut = self.dec[e[:, None], t[:, None] + self.ar_h]
        target = self.targ[e[:, None], t[:, None] + 1 + self.ar_h] - self.targ[e, t][:, None]
        return win, fut, target


def train_plant_model(kind, K=30, H=60, hidden=128, batch_size=512, lr=1e-3, weight_decay=1e-4, steps_per_epoch=400,
                    max_epochs=80, patience=8, seed=0, log=print):
    torch.manual_seed(seed)
    train, val = (Windows(*build_arrays(kind, s), K, H) for s in ('train', 'val'))
    log(f'{kind}: train windows {len(train):,}  val windows {len(val):,}')
    model = PlantModel(*(CDU_DIMS if kind == 'cdu' else TOWER_DIMS), hidden=hidden, horizon=H).to(device)
    g = torch.Generator(device='cpu').manual_seed(0)
    rows = torch.randperm(len(train), generator=g)[:100_000].to(device)
    win, fut, target = train.batch(rows)
    model.wm.encoder.set_input_stats(win.reshape(-1, win.shape[-1]).mean(0), win.reshape(-1, win.shape[-1]).std(0))
    model.dec_mean.copy_(fut.reshape(-1, fut.shape[-1]).mean(0))
    model.dec_std.copy_(fut.reshape(-1, fut.shape[-1]).std(0).clamp_min(1e-3))
    model.t_std.copy_(target.pow(2).mean(0).sqrt().clamp_min(1e-4))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)

    def loss_fn(d, r):
        win, fut, target = d.batch(r)
        return F.mse_loss(model(win, fut), target / model.t_std)

    val_rows = torch.randperm(len(val), generator=g)[:30_000].to(device)
    best, best_state, bad, history = float('inf'), None, 0, []
    for epoch in range(max_epochs):
        t0 = time.time()
        model.train()
        tr = 0.0
        for _ in range(steps_per_epoch):
            loss = loss_fn(train, torch.randint(0, len(train), (batch_size,), device=device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr += loss.item()
        model.eval()
        with torch.no_grad():
            v = np.mean([loss_fn(val, val_rows[i:i + 4096]).item() for i in range(0, len(val_rows), 4096)])
        sched.step(v)
        history.append({'epoch': epoch, 'train': tr / steps_per_epoch, 'val': v})
        better = v < best - 1e-4
        if better:
            best, bad, best_state = v, 0, {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
        log(f'{kind} epoch {epoch:3d}  train {tr / steps_per_epoch:.4f}  val {v:.4f}  {time.time() - t0:.0f}s{"  *" if better else ""}')
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, dict(config=dict(kind=kind, K=K, H=H, hidden=hidden, seed=seed), history=pd.DataFrame(history))


class LinearPlantModel(nn.Module):
    """Classical baseline for the plant MPC: the same windows, inputs and targets as
    PlantModel, but a linear direct multi-step predictor (ridge least squares): the standardized K-step history and the
    H planned inputs, flattened, -> the H-step change of every target. Same predict() interface, so the plant MPC
    runs unchanged with it (plantmpc@linear)."""

    def __init__(self, in_dim, dec_dim, n_targets, K=30, horizon=60):
        super().__init__()
        self.K, self.H, self.T = K, horizon, n_targets
        for n, d in (('in_mean', in_dim), ('dec_mean', dec_dim)):
            self.register_buffer(n, torch.zeros(d))
        for n, d in (('in_std', in_dim), ('dec_std', dec_dim)):
            self.register_buffer(n, torch.ones(d))
        self.register_buffer('t_std', torch.ones(horizon, n_targets))
        self.register_buffer('W', torch.zeros(K * in_dim + horizon * dec_dim + 1, horizon * n_targets))

    def features(self, window, future):
        if future.shape[1] < self.H:                       # shorter plan: hold its last input
            future = torch.cat([future, future[:, -1:].expand(-1, self.H - future.shape[1], -1)], 1)
        x = [((window - self.in_mean) / self.in_std).flatten(1), ((future - self.dec_mean) / self.dec_std).flatten(1),
             torch.ones(len(window), 1, device=window.device)]
        return torch.cat(x, 1)

    def predict(self, window, future):
        """-> predicted change since now in physical units (B, H', T)."""
        y = (self.features(window, future) @ self.W).view(-1, self.H, self.T) * self.t_std
        return y[:, :future.shape[1]]


@torch.no_grad()
def fit_linear_plant_model(kind, K=30, H=60, lambdas=(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0), chunk=16384, log=print):
    """Ridge fit on every train window (normal equations, float64); the ridge weight is picked on the val windows
    by the same scaled MSE as the GRU's early stopping."""
    train, val = (Windows(*build_arrays(kind, s), K, H) for s in ('train', 'val'))
    log(f'{kind} (linear): train windows {len(train):,}  val windows {len(val):,}')
    model = LinearPlantModel(*(CDU_DIMS if kind == 'cdu' else TOWER_DIMS), K=K, horizon=H).to(device)
    g = torch.Generator(device='cpu').manual_seed(0)
    win, fut, target = train.batch(torch.randperm(len(train), generator=g)[:100_000].to(device))
    model.in_mean.copy_(win.reshape(-1, win.shape[-1]).mean(0))
    model.in_std.copy_(win.reshape(-1, win.shape[-1]).std(0).clamp_min(1e-3))
    model.dec_mean.copy_(fut.reshape(-1, fut.shape[-1]).mean(0))
    model.dec_std.copy_(fut.reshape(-1, fut.shape[-1]).std(0).clamp_min(1e-3))
    model.t_std.copy_(target.pow(2).mean(0).sqrt().clamp_min(1e-4))
    F_ = model.W.shape[0]
    xtx = torch.zeros(F_, F_, dtype=torch.float64, device=device)
    xty = torch.zeros(F_, H * model.T, dtype=torch.float64, device=device)
    for s in range(0, len(train), chunk):
        w, f, t = train.batch(torch.arange(s, min(s + chunk, len(train)), device=device))
        x = model.features(w, f).double()
        xtx += x.T @ x
        xty += x.T @ (t / model.t_std).flatten(1).double()
    val_rows = torch.randperm(len(val), generator=g)[:30_000].to(device)
    vw, vf, vt = val.batch(val_rows)
    vx, vy = model.features(vw, vf).double(), (vt / model.t_std).flatten(1).double()
    eye = torch.eye(F_, dtype=torch.float64, device=device)
    eye[-1, -1] = 0                                        # no penalty on the intercept
    n = float(len(train))
    rows, best = [], None
    for lam in lambdas:
        W = torch.linalg.solve(xtx / n + lam * eye, xty / n)       # per-sample ridge weight
        v = (vx @ W - vy).pow(2).mean().item()
        rows.append({'lambda': lam, 'val': v})
        log(f'{kind} (linear) lambda {lam:g}  val {v:.4f}')
        if best is None or v < best[0]:
            best = (v, lam, W)
    model.W.copy_(best[2].float())
    model.eval()
    return model, dict(config=dict(kind=kind, K=K, H=H, model='linear', hidden=0, **{'lambda': best[1]}),
                       history=pd.DataFrame(rows))


def save_plant_model(model, info, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'config': info['config'], 'state_dict': model.state_dict()}, path)


def load_plant_model(path):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt['config']
    dims = CDU_DIMS if cfg['kind'] == 'cdu' else TOWER_DIMS
    if cfg.get('model') == 'linear':
        model = LinearPlantModel(*dims, K=cfg['K'], horizon=cfg['H']).to(device)
    else:
        model = PlantModel(*dims, hidden=cfg['hidden'], horizon=cfg['H']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, cfg


@torch.no_grad()
def evaluate_chained(cdu, tower, split='val', K=30, minutes=(5, 15, 30, 60), batch=1024):
    """Hottest blade per CDU, the facility supply temperature and the fan power over the horizon, with the CDU model fed
    the TOWER MODEL's facility supply prediction (not the data's) and the tower model fed the data's total heat / flow:
    the split plant as the MPC uses it. RMSE vs persistence."""
    state, inputs = load_split(split)
    H = tower.t_std.shape[0]
    tw = Windows(*tower_arrays(state, inputs), K, H)
    cw = [Windows(*cdu_arrays(state, inputs, c), K, H) for c in range(N_CDU)]
    se = {k: torch.zeros(H, device=device) for k in ('hot', 'hot_p', 'fs', 'fs_p', 'fan', 'fan_p')}
    n = 0
    for s in range(0, len(tw), batch):
        r = torch.arange(s, min(s + batch, len(tw)), device=device)
        win, fut, target = tw.batch(r)
        pt = tower.predict(win, fut)
        fs_now = win[:, -1, 2]
        fs_traj = torch.cat([fs_now[:, None], fs_now[:, None] + pt[:, :-1, 0]], 1)    # start of each minute
        se['fs'] += (pt[..., 0] - target[..., 0]).pow(2).sum(0)
        se['fs_p'] += target[..., 0].pow(2).sum(0)
        se['fan'] += (pt[..., 1] - target[..., 1]).pow(2).sum(0)
        se['fan_p'] += target[..., 1].pow(2).sum(0)
        for c in range(N_CDU):
            w, f, t = cw[c].batch(r)
            f = f.clone()
            f[..., 8] = fs_traj
            p = cdu.predict(w, f)
            now = w[:, -1, :3]
            true_hot = (now[:, None] + t[..., :3]).amax(-1)
            se['hot'] += ((now[:, None] + p[..., :3]).amax(-1) - true_hot).pow(2).sum(0)
            se['hot_p'] += (now.amax(-1)[:, None] - true_hot).pow(2).sum(0)
        n += len(r)
    rows = []
    for m in minutes:
        for name, k, cnt in (('hottest blade per CDU (°C)', 'hot', n * N_CDU), ('facility supply (°C)', 'fs', n),
                             ('fan (kW)', 'fan', n)):
            rm, rp = (se[k][m - 1] / cnt).sqrt().item(), (se[k + '_p'][m - 1] / cnt).sqrt().item()
            rows.append({'minutes': m, 'target': name, 'model RMSE': rm, 'persistence RMSE': rp, 'skill': 1 - rm / rp})
    return pd.DataFrame(rows)
