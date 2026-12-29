"""Forecast value at matched thermal safety (reanalysis, no new simulation).

Each forecast type of the plant MPC (no forecast = load held, mean forecast, P50 + P90, true future load) was run at
planning limits 38, 38.5, 39, 39.5 °C on the unseen days (curves_unseen.csv, forecast_unseen.csv, oracle_unseen.csv),
which gives one energy-vs-safety curve per type. The no-forecast curve never gets as safe as the forecast ones, so
curves are not interpolated; instead each forecast setting is paired with the no-forecast setting closest in time
with the hottest blade >= 40 °C that is at least as unsafe (dominance test): if the forecast is also cheaper, its
saving is not bought by running more conservatively. PID 38 / kp 4 is added as a reference pair.

Confidence intervals: paired moving-block bootstrap over days (blocks of BLOCK consecutive days within each trace, so
correlation between neighbouring days is kept).
The test days are the primary result (the validation days were used for the learned models' early stopping and
lookback). Also: P50 + P90 vs mean forecast and vs true future load at their safest settings.
Usage: python scripts/matched_safety.py [--traces test|val|val+test|kalos] [--boot 10000]
-> results/daily/matched_safety_<traces>.csv
"""
import argparse

import numpy as np
import pandas as pd

import tmpc  # noqa: F401
from tmpc.paths import DAILY_DIR
import paper_figures as pf          # the same paired block bootstrap as every number of the paper

EVAL = DAILY_DIR
LIMITS = (38, 38.5, 39, 39.5)
KINDS = {'Mean forecast': 'plantmpc:limit={},w=200,preview=cdu',
         'P50 + P90 forecast': 'plantmpc:limit={},w=200,preview=cdu90',
         'True future load': 'plantmpc:limit={},w=200,preview=oracle'}
HOLD = 'plantmpc:limit={},w=200,preview=hold'
TRACES = {'test': ['acme_test'], 'val': ['acme_val'], 'val+test': ['acme_val', 'acme_test'], 'kalos': ['ood_kalos']}
PID = 'pid_tp:set=38,kp=4'


def load(traces):
    d = pf.load('curves_unseen.csv', 'forecast_unseen.csv', 'oracle_unseen.csv')
    d = d[d.trace.isin(traces)].drop_duplicates(['controller', 'trace', 'start_hour'])
    kwh = d.pivot_table(index=['trace', 'start_hour'], columns='controller', values='total_kWh')
    m40 = d.pivot_table(index=['trace', 'start_hour'], columns='controller', values='min40')
    return d, kwh, m40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traces', default='test', choices=list(TRACES))
    ap.add_argument('--boot', type=int, default=10000)
    a = ap.parse_args()
    d, kwh, m40 = load(TRACES[a.traces])
    holds = [HOLD.format(L) for L in LIMITS]
    pairs = []
    for k, pat in KINDS.items():
        for L in LIMITS:
            c = pat.format(L)
            worse = [h for h in holds if m40[h].mean() >= m40[c].mean()]
            if worse:          # the safest no-forecast setting not safer than c (the cheapest one on a tie)
                pairs.append((f'{k}, limit {L}', c, min(worse, key=lambda h: (round(m40[h].mean(), 2), kwh[h].mean()))))
    p90 = KINDS['P50 + P90 forecast'].format(38.5)
    pairs.append(('P50 + P90 forecast, limit 38.5 vs PID', p90, PID))
    for k in ('Mean forecast', 'True future load'):     # vs the default MPC: same limit, and at least as safe
        pairs.append((f'{k}, limit 38.5 vs P50 + P90, limit 38.5', KINDS[k].format(38.5), p90))
        safe = [KINDS[k].format(L) for L in LIMITS if m40[KINDS[k].format(L)].mean() <= m40[p90].mean()]
        if safe:                                         # the cheapest setting at least as safe as the default
            c = min(safe, key=lambda c: kwh[c].mean())
            pairs.append((f'{k}, cheapest at least as safe vs P50 + P90, limit 38.5', c, p90))
    idx = pf.block_idx(kwh.index.get_level_values(0).to_numpy(), a.boot, np.random.default_rng(0))
    rows = []
    for label, c, h in pairs:
        A, B, Am, Bm = (x.to_numpy() for x in (kwh[c], kwh[h], m40[c], m40[h]))
        p = pf.paired(d, c, h, TRACES[a.traces], a.boot)
        dm = Am[idx].mean(1) - Bm[idx].mean(1)
        rows.append({'setting': label, 'vs': h.replace('plantmpc:', '').replace(',w=200', ''),
                     'kWh/day': A.mean(), 'vs kWh/day': B.mean(), 'energy (%)': p['energy %'],
                     'lo': p['lo'], 'hi': p['hi'],
                     'min/day': Am.mean(), 'vs min/day': Bm.mean(),
                     'min diff lo': np.percentile(dm, 2.5), 'min diff hi': np.percentile(dm, 97.5),
                     'cheaper days': f'{(A < B).sum()}/{len(A)}'})
    out = pd.DataFrame(rows)
    out.to_csv(EVAL / f'matched_safety_{a.traces.replace("+", "_")}.csv', index=False)
    print(f'{a.traces}: {len(kwh)} days; paired moving-block bootstrap ({pf.BLOCK}-day blocks, {a.boot} samples)')
    print(out.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
