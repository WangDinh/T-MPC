"""Load forecaster of the T-MPC (deployed checkpoint cnn1d_q_L60): verification, quantile evaluation and the two
figures of Section 3.5. Reads the saved checkpoints only (no training, no plant simulation).

- Spec check: parameter count, the checkpoint's validation loss vs the training history (which epoch was kept).
- Evaluation on the independent Seren test days (acme_test) and on Kalos (ood_kalos, same model, nothing tuned):
  two window protocols, both univariate per CDU with a 60 min lookback and a 60 min horizon at 15 s:
    'nonoverlap': origins every 60 min (stride = horizon), the protocol of tab:forecaster_accuracy;
    'minute':     origins every minute (stride 4), the points at which the MPC queries the forecaster.
  Windows whose 8 h history span or horizon touches a gap-filled row are left out (as in tmpc/forecasting/train.py).
  Rise targets: horizon points whose actual load exceeds the load at the origin (last 15 s value) by more than RISE kW.
- Figure A (load_forecast_examples.pdf): 3 test windows picked by fixed rules (EXAMPLE RULES below).
- Figure B (load_forecast_accuracy.pdf): MAE and P90 coverage per 5-minute horizon bin.
Usage: python scripts/forecast_figures.py
-> figures/load_forecast_{examples,accuracy}.pdf, results/forecast/forecast_eval_*.csv
"""
import numpy as np
import pandas as pd
import torch

import tmpc  # noqa: F401
import paper_figures as pf                     # the paper's figure style and save()
import matplotlib.pyplot as plt
from tmpc.data.traces import load_trace
from tmpc.forecasting import experiments as ex
from tmpc.forecasting.data import Windows
from tmpc.forecasting.train import EVAL_FIRST, SMOOTH_STEPS, splits, val_mse, windows as train_windows
from tmpc.paths import FORECAST_CHECKPOINTS_DIR, FORECAST_RESULTS_DIR
from tmpc.utils import device

L = H = 60 * ex.STEPS_PER_MIN                  # 240 steps of 15 s
RISE = 10.0                                    # kW above the origin load
BIN = 5 * ex.STEPS_PER_MIN                     # horizon bins of 5 min (20 steps)
TRACES = {'Seren test': 'acme_test', 'Kalos': 'ood_kalos'}
STRIDES = {'nonoverlap': H, 'minute': ex.STEPS_PER_MIN}
OUT = FORECAST_RESULTS_DIR
C_P50, C_P90, C_MSE, C_PERS, C_ACT = pf.COL['mpc'], pf.COL['oracle'], pf.COL['linear'], pf.COL['grey'], '#222222'


def models():
    q, _ = ex.get_model('cnn1d_q', 60)
    m, _ = ex.get_model('cnn1d', 60)
    return q, m


def series(trace):
    """-> (load (T, 5) kW, valid (T,)), time stamps of a trace, as tmpc/forecasting/data.cdu_load."""
    d = load_trace(trace)
    load = (d['trace'][:, :15].reshape(-1, 5, 3).sum(2) / 1e3).astype(np.float32)
    return (load, np.asarray(d['valid']).astype(bool)), pd.to_datetime(d['time'])


@torch.no_grad()
def forecast(q, m, d, rows):
    """-> dict of (B, H) kW tensors: actual, P50, P90, MSE-CNN, persistence (last 1-min mean, last value); history."""
    x, _, last, fut = d.batch(rows)
    p50, p90 = (last[:, None] + o * d.std for o in q.quantiles(x))
    mse = last[:, None] + m(x) * d.std
    c, t = d.c[rows], d.t[rows]
    smooth = d.load[t[:, None] + torch.arange(-SMOOTH_STEPS, 0, device=device), c[:, None]].mean(1)
    hist = d.load[t[:, None] + d.ar_l, c[:, None]]
    return {'actual': fut, 'P50': p50, 'P90': p90, 'MSE CNN': mse, 'persistence': smooth[:, None].expand_as(fut),
            'persistence last': last[:, None].expand_as(fut), 'last': last, 'hist': hist}


def pinball(pred, y, q):
    e = y - pred
    return torch.maximum(q * e, (q - 1) * e)


def evaluate(q, m, d):
    """Sums per horizon step over all windows of d -> per-step DataFrame (sums and counts) and the windows' per-window
    arrays (CPU numpy) when d has at most 5000 windows (for the examples)."""
    acc, keep = {}, []

    def add(k, v):
        acc[k] = acc.get(k, 0) + v.sum(0).double().cpu()
    for i in range(0, len(d), 4096):
        f = forecast(q, m, d, torch.arange(i, min(i + 4096, len(d)), device=device))
        y, rise = f['actual'], f['actual'] > f['last'][:, None] + RISE
        add('n', torch.ones_like(y))
        add('n rise', rise.float())
        for k in ('P50', 'P90', 'MSE CNN', 'persistence', 'persistence last'):
            e = (f[k] - y).abs()
            add(f'AE {k}', e)
            add(f'AE rise {k}', e * rise)
        for k in ('P50', 'P90'):
            cov = (y <= f[k]).float()
            add(f'cov {k}', cov)
            add(f'cov rise {k}', cov * rise)
        add('pinball P50', pinball(f['P50'], y, 0.5))
        add('pinball P90', pinball(f['P90'], y, 0.9))
        add('pinball rise P50', pinball(f['P50'], y, 0.5) * rise)
        add('pinball rise P90', pinball(f['P90'], y, 0.9) * rise)
        add('gap', f['P90'] - f['P50'])
        mn = lambda a: a.reshape(len(a), -1, ex.STEPS_PER_MIN).mean(2)        # the MPC's per-minute means
        add('AE1min P50', (mn(f['P50']) - mn(y)).abs().repeat_interleave(ex.STEPS_PER_MIN, 1))
        if len(d) <= 5000:
            keep.append({k: v.cpu().numpy() for k, v in f.items()})
    per = pd.DataFrame({k: v.numpy() for k, v in acc.items()})
    per.index = pd.Index(np.arange(1, H + 1), name='step')
    arrs = {k: np.concatenate([b[k] for b in keep]) for k in keep[0]} if keep else None
    return per, arrs


def summary(per, n_windows, rise_windows):
    s = per.sum()
    r = {'windows': n_windows, 'target points': int(s['n']), 'rise points': int(s['n rise']),
         'windows with a rise point': rise_windows}
    for k in ('P50', 'P90', 'MSE CNN', 'persistence', 'persistence last'):
        r[f'MAE {k}'] = s[f'AE {k}'] / s['n']
        r[f'MAE rise {k}'] = s[f'AE rise {k}'] / s['n rise']
    for k in ('P50', 'P90'):
        r[f'coverage {k}'] = s[f'cov {k}'] / s['n']
        r[f'coverage rise {k}'] = s[f'cov rise {k}'] / s['n rise']
        r[f'pinball {k}'] = s[f'pinball {k}'] / s['n']
        r[f'pinball rise {k}'] = s[f'pinball rise {k}'] / s['n rise']
    r['mean gap P90-P50'] = s['gap'] / s['n']
    r['MAE P50 1-min means'] = s['AE1min P50'] / s['n']
    return r


def by_bin(per):
    g = per.groupby((per.index - 1) // BIN).sum()
    out = pd.DataFrame({'horizon_min_lo': g.index * BIN / ex.STEPS_PER_MIN,
                        'horizon_min_hi': (g.index + 1) * BIN / ex.STEPS_PER_MIN,
                        'points': g['n'], 'rise points': g['n rise']})
    for k in ('P50', 'P90', 'MSE CNN', 'persistence'):
        out[f'MAE {k}'] = g[f'AE {k}'] / g['n']
        out[f'MAE rise {k}'] = g[f'AE rise {k}'] / g['n rise']
    for k in ('P50', 'P90'):
        out[f'coverage {k}'] = g[f'cov {k}'] / g['n']
        out[f'coverage rise {k}'] = g[f'cov rise {k}'] / g['n rise']
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- EXAMPLE RULES
# On the non-overlapping Seren test windows; groups are defined from 1-min means of the actual load, the pick within a
# group from the P50 MAE (the group's median, so the chosen window is typical of its group, not its best one):
#   (a) stable:     range (max - min) of both the past and the future 1-min means in the lowest 20 % of windows;
#   (b) transition: a sustained level change: the mean of the last 30 min of the future differs from the last 1-min
#                   mean AND from the mean of the past 60 min, each in the highest 10 % of windows; excluding group
#                   (c); "reasonably captured": P50 MAE below persistence MAE in that window (the share of level
#                   changes that pass is reported);
#   (c) abrupt rise: largest rise of the 1-min means within the first 15 min above the origin's 1-min mean in the
#                   highest 5 %, with a flat recent history (range of the last 30 min of 1-min means at or below the
#                   median of all windows).
# The three picks must come from different days; otherwise the next window in the group's MAE order is taken.
# Revision note: the first version took (a) from the future range alone (lowest 10 %) and (b) as the 25th MAE
# percentile of all sustained changes without the persistence condition; that (b) was a spiky window where P50 was no
# better than persistence, i.e. not a captured transition, so (a) and (b) were redefined; the second version of (b)
# (change vs the origin only) picked an oscillating load whose origin sat in a trough, so the change vs the past
# hour's mean was added. (c) is unchanged from the first version.
def pick_examples(a, t_idx, times):
    mn = lambda x: x.reshape(len(x), -1, ex.STEPS_PER_MIN).mean(2)
    fut, hist = mn(a['actual']), mn(a['hist'])
    mae = np.abs(a['P50'] - a['actual']).mean(1)
    pers_mae = np.abs(a['persistence'] - a['actual']).mean(1)
    last1 = a['persistence'][:, 0]
    frange, hrange = fut.max(1) - fut.min(1), hist.max(1) - hist.min(1)
    shift = np.abs(fut[:, -30:].mean(1) - last1)
    shift_h = np.abs(fut[:, -30:].mean(1) - hist.mean(1))
    jump = fut[:, :15].max(1) - last1
    flat = (hist[:, -30:].max(1) - hist[:, -30:].min(1)) <= np.median(hist[:, -30:].max(1) - hist[:, -30:].min(1))
    groups = {}
    groups['(c) abrupt rise'] = np.flatnonzero((jump >= np.quantile(jump, 0.95)) & flat)
    in_c = np.zeros(len(mae), bool)
    in_c[groups['(c) abrupt rise']] = True
    trans = np.flatnonzero((shift >= np.quantile(shift, 0.9)) & (shift_h >= np.quantile(shift_h, 0.9)) & ~in_c)
    groups['(b) level change'] = trans[mae[trans] < pers_mae[trans]]
    groups['(a) stable'] = np.flatnonzero((frange <= np.quantile(frange, 0.2)) & (hrange <= np.quantile(hrange, 0.2)))
    target = {'(a) stable': 0.5, '(b) level change': 0.5, '(c) abrupt rise': 0.5}
    picks, days, rows = {}, set(), []
    for name in ('(a) stable', '(b) level change', '(c) abrupt rise'):
        g = groups[name]
        order = g[np.argsort(mae[g])]
        k0 = int(round(target[name] * (len(order) - 1)))
        for k in [k0 + j * s for j in range(len(order)) for s in (1, -1) if 0 <= k0 + j * s < len(order)]:
            day = times[t_idx[order[k]]].date()
            if day not in days:
                picks[name], days = order[k], days | {day}
                break
        i = picks[name]
        rows.append({'example': name, 'group size': len(g),
                     'candidates before the captured condition': len(trans) if name == '(b) level change' else len(g),
                     'group median MAE P50': np.median(mae[g]),
                     'group mean P90 coverage': (a['actual'][g] <= a['P90'][g]).mean(),
                     'chosen window': int(i), 'origin time': times[t_idx[i]], 'MAE P50': mae[i],
                     'MAE persistence': np.abs(a['persistence'][i] - a['actual'][i]).mean(),
                     'P90 coverage': (a['actual'][i] <= a['P90'][i]).mean(), 'MAE rank in group': f'{k + 1}/{len(g)}'})
    return picks, pd.DataFrame(rows)


def fig_examples(a, picks):
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.15), sharey=False)
    ht, ft = np.arange(-L, 0) / ex.STEPS_PER_MIN, np.arange(1, H + 1) / ex.STEPS_PER_MIN
    span = max(max(a['hist'][i].max(), a['actual'][i].max(), a['P90'][i].max()) -
               min(a['hist'][i].min(), a['actual'][i].min(), a['P50'][i].min()) for i in picks.values()) * 1.08
    long = []
    for ax, (name, i) in zip(axs, picks.items()):
        ax.plot(ht, a['hist'][i], color=C_ACT, lw=0.8, label='Actual load')
        ax.plot(ft, a['actual'][i], color=C_ACT, lw=0.8)
        ax.fill_between(ft, a['P50'][i], a['P90'][i], color=C_P90, alpha=0.18, lw=0)
        ax.plot(ft, a['P90'][i], color=C_P90, lw=1.2, ls='--', label='P90 forecast')
        ax.plot(ft, a['P50'][i], color=C_P50, lw=1.4, label='P50 forecast')
        ax.plot(ft, a['persistence'][i], color=C_PERS, lw=1.0, ls=':', label='Persistence')
        ax.axvline(0, color='#999999', lw=0.8)
        lo = min(a['hist'][i].min(), a['actual'][i].min(), a['P50'][i].min())
        hi = max(a['hist'][i].max(), a['actual'][i].max(), a['P90'][i].max())
        mid = (lo + hi) / 2
        ax.set_ylim(mid - span / 2, mid + span / 2)            # the same kW span in every panel
        ax.set_xlim(-60, 60)
        ax.set_xticks([-60, -30, 0, 30, 60])
        ax.set_title(name[:4] + name[4:].capitalize(), loc='left')
        ax.set_xlabel('Minutes from forecast origin')
        for k in ('hist', 'actual', 'P50', 'P90', 'persistence'):
            tt = ht if k == 'hist' else ft
            long.append(pd.DataFrame({'example': name, 'series': k, 'minute': tt, 'kW': a[k][i]}))
    axs[0].set_ylabel('CDU IT power (kW)')
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    pf.save(fig, 'load_forecast_examples')
    return pd.concat(long, ignore_index=True)


def fig_accuracy(bins):
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.4))
    for trace, ls, alpha in (('Seren test', '-', 1.0), ('Kalos', '--', 0.75)):
        b = bins[(bins.trace == trace) & (bins.protocol == 'minute')]
        x = (b.horizon_min_lo + b.horizon_min_hi) / 2
        mk = dict(ls=ls, alpha=alpha, marker='o', ms=2.5)
        sfx = '' if trace == 'Seren test' else '_'          # Kalos lines: no legend entry (style legend on top)
        ax[0].plot(x, b['MAE P50'], color=C_P50, label=sfx + 'P50 (quantile CNN)', **mk)
        ax[0].plot(x, b['MAE MSE CNN'], color=C_MSE, label=sfx + 'MSE-trained CNN', **mk)
        ax[0].plot(x, b['MAE persistence'], color=C_PERS, label=sfx + 'Persistence (1-min mean)', **mk)
        ax[1].plot(x, 100 * b['coverage P90'], color=C_P90, label=sfx + 'All targets', **mk)
        ax[1].plot(x, 100 * b['coverage rise P90'], color=pf.COL['pid'],
                   label=sfx + f'Targets > {RISE:.0f} kW above origin load', **mk)
    ax[1].axhline(90, color='#999999', lw=0.8, ls=':')
    ax[1].text(59, 93, 'Nominal 90%', fontsize=6.5, color='#666666', ha='right')
    ax[0].set_ylabel('MAE (kW)')
    ax[1].set_ylabel('P90 coverage (%)')
    ax[1].set_ylim(0, 100)
    ax[0].set_ylim(bottom=0)
    for a_, t in zip(ax, ('(a) Mean absolute error', '(b) Empirical P90 coverage')):
        a_.set_xlabel('Forecast horizon (min)')
        a_.set_xlim(0, 60)
        a_.set_xticks(range(0, 61, 10))
        a_.set_title(t, loc='left')
        a_.legend(ncol=1, fontsize=6.5, loc='center right' if a_ is ax[1] else 'lower right')
    from matplotlib.lines import Line2D
    style = [Line2D([], [], color='#555555', ls='-', marker='o', ms=2.5),
             Line2D([], [], color='#555555', ls='--', marker='o', ms=2.5, alpha=0.75)]
    fig.legend(style, ['Seren test (independent)', 'Kalos (other cluster, no retuning)'], loc='upper center', ncol=2,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    pf.save(fig, 'load_forecast_accuracy')


def main():
    torch.manual_seed(0)
    q, m = models()
    data, scaler = splits()
    # --- spec check
    n_par = sum(p.numel() for p in q.parameters())
    va = train_windows('val', L, H, H, EVAL_FIRST)
    hist = pd.read_csv(FORECAST_RESULTS_DIR / 'history_cnn1d_q_L60.csv')
    ck = torch.load(FORECAST_CHECKPOINTS_DIR / 'cnn1d_q_L60.pt', map_location='cpu', weights_only=False)
    v = val_mse(q, va)
    spec = {'parameters (quantile CNN)': n_par, 'parameters (MSE CNN)': sum(p.numel() for p in m.parameters()),
            'scaler mean kW': scaler.mean, 'scaler std kW': scaler.std,
            'train windows (stride 1)': len(train_windows('train', L, H, 1)), 'val windows': len(va),
            'checkpoint val loss (recomputed)': v, 'history best val loss': hist.val_mse.min(),
            'kept epoch': int(hist.val_mse.idxmin() + 1), 'epochs run': int(ck['epochs']),
            'train seconds (recorded)': float(ck['train_s'])}
    print('\n'.join(f'{k}: {x}' for k, x in spec.items()))
    pd.Series(spec).to_csv(OUT / 'forecast_eval_spec.csv', header=['value'])
    # --- evaluation
    rows, bins, ex_arrays = [], [], None
    for label, trace in TRACES.items():
        (sl, t_times) = series(trace)
        for proto, stride in STRIDES.items():
            d = Windows(None, L, H, stride, scaler, sl, EVAL_FIRST)
            per, arrs = evaluate(q, m, d)
            # windows with at least one rise point
            rise_w = 0
            for i in range(0, len(d), 8192):
                _, _, last, fut = d.batch(torch.arange(i, min(i + 8192, len(d)), device=device))
                rise_w += int((fut > last[:, None] + RISE).any(1).sum())
            rows.append({'trace': label, 'protocol': proto, **summary(per, len(d), rise_w)})
            b = by_bin(per)
            b.insert(0, 'protocol', proto)
            b.insert(0, 'trace', label)
            bins.append(b)
            if label == 'Seren test' and proto == 'nonoverlap':
                ex_arrays, ex_t, ex_times = arrs, d.t.cpu().numpy(), t_times
    summ, bins = pd.DataFrame(rows), pd.concat(bins, ignore_index=True)
    summ.to_csv(OUT / 'forecast_eval_summary.csv', index=False)
    bins.to_csv(OUT / 'forecast_eval_horizon.csv', index=False)
    with pd.option_context('display.width', 200):
        print(summ.set_index(['trace', 'protocol']).T.round(4).to_string())
    picks, sel = pick_examples(ex_arrays, ex_t, ex_times)
    sel.to_csv(OUT / 'forecast_eval_example_selection.csv', index=False)
    print(sel.round(3).to_string(index=False))
    fig_examples(ex_arrays, picks).to_csv(OUT / 'forecast_eval_examples.csv', index=False)
    fig_accuracy(bins)


if __name__ == '__main__':
    main()
