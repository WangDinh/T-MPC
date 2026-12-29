"""The forecasting experiments, cached on disk (run by scripts/train_load_forecast.py).

lookback_sweep  1D-CNN at each lookback (minutes), horizon 60 min, train stride 1 -> val/test metrics per lookback
compare         ridge, LSTM, 1D-CNN, Transformer at one lookback -> val/test metrics, per-step MAE on test
Checkpoints: models/forecast/<model>_L<minutes>.pt; results: results/forecast/.
"""
import re

import pandas as pd
import torch

from tmpc.forecasting.data import STEP_S
from tmpc.forecasting.train import evaluate, fit_ridge, load, save, train_dl
from tmpc.paths import FORECAST_CHECKPOINTS_DIR, FORECAST_RESULTS_DIR

STEPS_PER_MIN = 60 // STEP_S
HORIZON_MIN = 60
LOOKBACKS_MIN = (15, 30, 60, 120, 240, 480)
MODELS = ('ridge', 'lstm', 'cnn1d', 'transformer')


def _ckpt(name, L_min):
    return FORECAST_CHECKPOINTS_DIR / f'{name}_L{L_min}.pt'


def get_model(name, L_min, log=print):
    """Load the trained model, or train and save it. -> model, info dict. A name ending in _s<N> (e.g. cnn1d_q_s1)
    is that model trained with seed N (its own checkpoint)."""
    L, H = L_min * STEPS_PER_MIN, HORIZON_MIN * STEPS_PER_MIN
    path = _ckpt(name, L_min)
    m = re.fullmatch(r'(.+)_s(\d+)', name)
    base, seed = (m[1], int(m[2])) if m else (name, 0)
    if path.exists():
        info = {k: v for k, v in torch.load(path, map_location='cpu', weights_only=False).items() if k != 'state_dict'}
        return load(base, L, H, path), info
    if base == 'ridge':
        model, alpha = fit_ridge(L, H, log=log)
        info = {'alpha': alpha}
    else:
        model, hist = train_dl(base, L, H, seed=seed, log=log)
        FORECAST_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        hist.to_csv(FORECAST_RESULTS_DIR / f'history_{name}_L{L_min}.csv', index=False)
        info = {'epochs': len(hist), 'train_s': hist.seconds.sum()}
    save(model, path, **info)
    return model, info


def _row(name, L_min, model, info):
    L, H = L_min * STEPS_PER_MIN, HORIZON_MIN * STEPS_PER_MIN
    rows, per = [], None
    for split in ('val', 'test'):
        m, p = evaluate(model, split, L, H)
        rows.append({'model': name, 'lookback_min': L_min, 'split': split, **info, **m})
        if split == 'test':
            per = p
    return rows, per


def lookback_sweep(lookbacks=LOOKBACKS_MIN, name='cnn1d', log=print):
    out = FORECAST_RESULTS_DIR / f'sweep_{name}.csv'
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    for L_min in lookbacks:
        if len(done) and (done.lookback_min == L_min).any():
            continue
        model, info = get_model(name, L_min, log)
        rows, _ = _row(name, L_min, model, info)
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        FORECAST_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        done.to_csv(out, index=False)
        log(f'{name} L={L_min} min: val MAE {rows[0]["MAE model"]:.2f} kW (skill {rows[0]["skill vs 1 min"]:+.3f} vs 1-min persistence)')
    return done


def best_lookback(name='cnn1d'):
    s = pd.read_csv(FORECAST_RESULTS_DIR / f'sweep_{name}.csv')
    v = s[s.split == 'val']
    return int(v.loc[v['MAE model'].idxmin(), 'lookback_min'])


def compare(L_min, models=MODELS, log=print):
    out, out_per = FORECAST_RESULTS_DIR / f'compare_L{L_min}.csv', FORECAST_RESULTS_DIR / f'compare_L{L_min}_per_step.csv'
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    per = pd.read_csv(out_per, index_col=0) if out_per.exists() else pd.DataFrame()
    for name in models:
        if len(done) and (done.model == name).any():
            continue
        model, info = get_model(name, L_min, log)
        rows, p = _row(name, L_min, model, info)
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        per[name] = p['model']
        per['persistence'], per['persistence 1 min'] = p['persistence'], p['persistence 1 min']
        done.to_csv(out, index=False)
        per.to_csv(out_per)
        log(f'{name} L={L_min} min: test MAE {rows[1]["MAE model"]:.2f} kW (skill {rows[1]["skill vs 1 min"]:+.3f} vs 1-min persistence)')
    return done, per
