"""Training and evaluation of the CDU load forecasters.

Neural models: Adam, lr 1e-3, batch 256, MSE, up to 30 epochs, early stopping on acme_val with patience 5, shuffled
training windows. Ridge: closed form from the accumulated normal equations, alpha picked on acme_val.
Evaluation: on non-overlapping windows (stride = H) of a split; model and persistence (the last value held).
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tmpc.forecasting.data import Scaler, Windows, cdu_load
from tmpc.forecasting.models import build
from tmpc.utils import device

_cache = {}
SMOOTH_STEPS = 4                 # 'persistence 1 min': mean of the last 4 steps


def splits():
    """-> {split: (load, valid)}, Scaler fitted on train (cached)."""
    if not _cache:
        _cache['data'] = {s: cdu_load(s) for s in ('train', 'val', 'test')}
        _cache['scaler'] = Scaler(_cache['data']['train'][0])
    return _cache['data'], _cache['scaler']


EVAL_FIRST = 480 * 4             # evaluation origins start after the longest lookback swept (480 min)


def windows(split, L, H, stride, first=None):
    data, scaler = splits()
    return Windows(split, L, H, stride, scaler, data[split], first)


@torch.no_grad()
def predict(model, d, rows, batch=2048):
    """-> predicted future load (N, H) kW for the window rows."""
    out = []
    for i in range(0, len(rows), batch):
        x, _, last, _ = d.batch(rows[i:i + batch])
        out.append(last[:, None] + model(x) * d.std)
    return torch.cat(out)


def pinball(pred, y, q):
    e = y - pred
    return torch.maximum(q * e, (q - 1) * e)


def loss_sum(model, x, y):
    """Summed training loss: MSE, or for a QuantileModel the pinball loss of each quantile (summed)."""
    if hasattr(model, 'quantiles'):
        return sum(pinball(p, y, q).sum() for p, q in zip(model.quantiles(x), model.QUANTILES))
    return F.mse_loss(model(x), y, reduction='sum')


@torch.no_grad()
def val_mse(model, d):
    """Validation loss per value (MSE, or the pinball sum for a QuantileModel)."""
    model.eval()
    r = torch.arange(len(d), device=device)
    tot = 0.0
    for i in range(0, len(d), 4096):
        x, y, _, _ = d.batch(r[i:i + 4096])
        tot += loss_sum(model, x, y).item()
    return tot / (len(d) * d.H)


def save(model, path, **info):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': model.state_dict(), **{k: float(v) for k, v in info.items()}}, path)


def load(name, L, H, path):
    model = build(name, L, H).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)['state_dict'])
    return model.eval()


def train_dl(name, L, H, stride=1, epochs=30, patience=5, lr=1e-3, batch=256, batches_per_epoch=None, seed=0,
             log=print):
    """batches_per_epoch=None: an epoch is one pass over the shuffled training windows; else that many random
    batches. -> model (best on val), history DataFrame."""
    torch.manual_seed(seed)
    tr, va = windows('train', L, H, stride), windows('val', L, H, H, EVAL_FIRST)
    model = build(name, L, H).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, wait, hist = float('inf'), None, 0, []
    n_b = batches_per_epoch or int(np.ceil(len(tr) / batch))
    log(f'{name} L={L} stride={stride}: {len(tr):,} train windows, {len(va):,} val windows, {n_b} batches/epoch')
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(tr), device=device) if batches_per_epoch is None else None
        tot = 0.0
        for b in range(n_b):
            rows = (order[b * batch:(b + 1) * batch] if order is not None
                    else torch.randint(0, len(tr), (batch,), device=device))
            x, y, _, _ = tr.batch(rows)
            loss = loss_sum(model, x, y) / y.numel()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        v = val_mse(model, va)
        hist.append({'epoch': ep + 1, 'train_mse': tot / n_b, 'val_mse': v, 'seconds': time.time() - t0})
        if v < best:
            best, wait, best_state = v, 0, {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            wait += 1
        log(f'  epoch {ep + 1:2d}  train {tot / n_b:.4f}  val {v:.4f}  {time.time() - t0:.0f}s{"  *" if wait == 0 else ""}')
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(hist)


@torch.no_grad()
def fit_ridge(L, H, stride=1, alphas=(1e-1, 1, 10, 100, 1000), log=print):
    tr, va = windows('train', L, H, stride), windows('val', L, H, H, EVAL_FIRST)
    model = build('ridge', L, H).to(device)
    D = L + 1
    XtX = torch.zeros(D, D, device=device, dtype=torch.float64)
    XtY = torch.zeros(D, H, device=device, dtype=torch.float64)
    r = torch.arange(len(tr), device=device)
    for i in range(0, len(tr), 8192):
        x, y, _, _ = tr.batch(r[i:i + 8192])
        X = torch.cat([x.flatten(1), torch.ones(len(x), 1, device=device)], 1).double()
        XtX += X.T @ X
        XtY += X.T @ y.double()
    best = None
    for a in alphas:
        model.W.copy_(torch.linalg.solve(XtX + a * torch.eye(D, device=device, dtype=XtX.dtype), XtY).float())
        v = val_mse(model, va)
        log(f'ridge L={L} alpha={a:g}: val {v:.4f}')
        if best is None or v < best[0]:
            best = (v, a, model.W.clone())
    model.W.copy_(best[2])
    return model, best[1]


@torch.no_grad()
def evaluate(model, split, L, H, rise_kw=10.0):
    """Non-overlapping windows of `split`. -> (summary dict: MAE, RMSE (kW), MAPE (%), R2 for the model,
    persistence (last 15 s value held) and 'persistence 1 min' (mean of the last minute held: at 15 s the last value
    is noisy, so this is the fairer baseline), skill = 1 - MAE / persistence MAE (and vs the 1-min one), MAE on rises (future load > last + rise_kw) for both;
    per-horizon-step DataFrame of MAE for both)."""
    d = windows(split, L, H, H, EVAL_FIRST)
    rows = torch.arange(len(d), device=device)
    pred = predict(model, d, rows)
    _, _, last, fut = d.batch(rows)
    pers = last[:, None].expand_as(fut)
    c, t = d.c[rows], d.t[rows]
    smooth = d.load[t[:, None] + torch.arange(-SMOOTH_STEPS, 0, device=device), c[:, None]].mean(1)
    pers_smooth = smooth[:, None].expand_as(fut)
    rise = fut > last[:, None] + rise_kw
    out = {'windows': len(d)}
    for k, p in (('model', pred), ('persistence', pers), ('persistence 1 min', pers_smooth)):
        e = p - fut
        out[f'MAE {k}'] = e.abs().mean().item()
        out[f'RMSE {k}'] = e.pow(2).mean().sqrt().item()
        out[f'MAPE {k}'] = 100 * (e.abs() / fut).mean().item()
        out[f'R2 {k}'] = 1 - e.pow(2).sum().item() / (fut - fut.mean()).pow(2).sum().item()
        out[f'MAE rises {k}'] = e.abs()[rise].mean().item()
    if hasattr(model, 'quantiles'):             # P90: share of true values at or below it, mean margin above P50
        p90 = torch.cat([last[i:i + 2048, None] + model.quantiles(d.batch(rows[i:i + 2048])[0])[1] * d.std
                         for i in range(0, len(rows), 2048)])
        out['P90 coverage'] = (fut <= p90).float().mean().item()
        out['P90 coverage rises'] = (fut <= p90)[rise].float().mean().item()
        out['P90 margin kW'] = (p90 - pred).mean().item()
        out['MAE rises P90'] = (p90 - fut).abs()[rise].mean().item()
    out['skill'] = 1 - out['MAE model'] / out['MAE persistence']
    out['skill vs 1 min'] = 1 - out['MAE model'] / out['MAE persistence 1 min']
    per = pd.DataFrame({'model': (pred - fut).abs().mean(0).cpu().numpy(),
                        'persistence': (pers - fut).abs().mean(0).cpu().numpy(),
                        'persistence 1 min': (pers_smooth - fut).abs().mean(0).cpu().numpy()},
                       index=pd.Index(np.arange(1, H + 1), name='step'))
    return out, per
