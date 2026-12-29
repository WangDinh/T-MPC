"""Delay test: each timing setting vs the same controller without delays, paired by
day over the 41 unseen days (acme_val, acme_test, ood_kalos pooled; 95 % intervals bootstrapped over days), and the
pre-set rule for the MPC. Input: every results/daily/delay_test/delay_*.csv (scripts/evaluate.py with delay:... controllers): delay_test (T-MPC and PID),
delay_aware (T-MPC told about the delay), delay_ppo, delay_pid_extra.
Writes results/daily/delay_test/summary.csv.
Usage: python scripts/delay_test.py
"""
import numpy as np
import pandas as pd

import tmpc  # noqa: F401
from tmpc.paths import DAILY_DIR

DIR = DAILY_DIR / 'delay_test'
MPC, PID, PPO = 'plantmpc:limit=38.5,w=200,preview=cdu90', 'pid_tp:set=38,kp=4', 'ppo@mlp_lcopt-cooling_env-lcopt-trainsel/seed1'
REALISTIC_S, REALISTIC_EVERY = 120, 10          # delays <= 2 min, tower interval <= 10 min


def bootstrap(stat, n_days, n=10_000, seed=0):
    """95 % percentile interval of stat(idx) over day resamples."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n_days, n_days)) for _ in range(n)])
    return np.percentile(vals, [2.5, 97.5])


def setting(name):
    """-> (base controller, obs s, cdu s, tower s, tower interval min, delay-aware options, the same without them)."""
    d, prefix = {'obs': 0, 'cdu': 0, 'tower': 0}, ''
    if name.startswith('delay:'):
        prefix, _, name = name.partition('/')
        d.update({k: int(float(v)) for k, v in (kv.split('=') for kv in prefix[6:].split(',') if kv)})
        prefix += '/'
    ctrl, _, spec = name.partition(':')
    opts = dict(kv.split('=', 1) for kv in spec.split(',') if kv)
    every = int(opts.pop('tower_every', 1))
    aware = {k: opts.pop(k) for k in ('delay', 'tower_delay', 'margin') if k in opts}
    if ctrl == 'plantmpc' and opts.get('limit', '38.5') != '38.5':        # margin only: a lower planning limit
        aware['limit'], opts['limit'] = opts['limit'], '38.5'
    base = ctrl + (':' + ','.join(f'{k}={v}' for k, v in opts.items()) if opts else '')
    plain = prefix + base + (f',tower_every={every}' if every > 1 else '')
    return base, d['obs'], d['cdu'], d['tower'], every, ','.join(f'{k}={v}' for k, v in aware.items()), plain


def main():
    df = pd.concat([pd.read_csv(f) for f in sorted(DIR.glob('delay_*.csv'))])
    df['min40'] = df.pct_time_ge40 * 14.4
    df['moves'] = df.dp_moves + df.tower_moves
    key = ['trace', 'start_hour']
    by = {c: g.set_index(key) for c, g in df.groupby('controller', sort=False)}
    rows = []
    for c, g in by.items():
        base, obs, cdu, tower, every, aware, plain = setting(c)
        r = by[base]
        g = g.loc[r.index]
        e, er, m, mr = g.total_kWh.to_numpy(), r.total_kWh.to_numpy(), g.min40.to_numpy(), r.min40.to_numpy()
        n = len(e)
        pct = lambda i: 100 * (e[i].sum() / er[i].sum() - 1)
        dmin = lambda i: (m[i] - mr[i]).mean()
        lo, hi = bootstrap(pct, n)
        mlo, mhi = bootstrap(dmin, n)
        moves = 100 * (g.moves.sum() / r.moves.sum() - 1)
        realistic = max(obs, cdu, tower) <= REALISTIC_S and every <= REALISTIC_EVERY
        row = {'controller': {MPC: 'MPC', PID: 'PID', PPO: 'PPO'}.get(base, base), 'aware': aware,
               'obs_s': obs, 'cdu_s': cdu, 'tower_s': tower, 'tower_every_min': every, 'realistic': realistic,
               'days': n, 'kWh/day': e.mean(), 'energy %': pct(np.arange(n)), 'energy lo': lo, 'energy hi': hi,
               'min>=40/day': m.mean(), 'min diff': dmin(np.arange(n)), 'min lo': mlo, 'min hi': mhi,
               'peak C': g.hottest_max_C.max(), 'moves/day': g.moves.mean(), 'moves %': moves,
               'dp moves/day': g.dp_moves.mean(), 'tower moves/day': g.tower_moves.mean()}
        if aware:                                    # vs the same delays without delay awareness
            u = by[plain].loc[r.index]
            row['vs plain energy %'] = 100 * (e.sum() / u.total_kWh.sum() - 1)
            row['vs plain min'] = (m - u.min40.to_numpy()).mean()
        rows.append(row)
    out = pd.DataFrame(rows)
    mpc = out[(out.controller == 'MPC') & out.realistic & ((out[['obs_s', 'cdu_s', 'tower_s']].sum(1) > 0)
                                                           | (out.tower_every_min > 1))]
    out['fails rule'] = False
    fail = (mpc['min diff'] > 1) | ((mpc['energy %'] > 2) & (mpc['energy lo'] > 0)) | (mpc['moves %'] > 50)
    out.loc[mpc.index, 'fails rule'] = fail
    out.round(3).to_csv(DIR / 'summary.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(out.drop(columns=['dp moves/day', 'tower moves/day']).round(2).to_string(index=False))
    plain = ~out.loc[mpc.index, 'aware'].astype(bool)
    print('\nRule (realistic MPC settings: +1 min/day >= 40 °C, +2 % energy with CI > 0, or +50 % set-point changes):',
          'TIMING IS A PROBLEM' if fail[plain].any() else 'not met: the MPC is robust to realistic timing',
          f'({int(fail[plain].sum())} of {int(plain.sum())} realistic settings fail)')
    if (~plain).any():
        print(f'Delay-aware: {int(fail[~plain].sum())} of {int((~plain).sum())} realistic settings fail')


if __name__ == '__main__':
    main()
