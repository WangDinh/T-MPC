"""Site power at 15 s for the 27 test days (16 Seren + 11 Kalos), one row per step, for studies that need the data
center's electrical load (for example battery sizing). Writes examples/power/<controller>_<trace>.csv.gz and checks each
day's cooling energy against the paper's results (results/daily/curves_unseen.csv).
Usage: python examples/export_power.py [--controllers T-MPC PID] [--traces acme_test ood_kalos] [--days N] [--workers 4]
       (~4 min per T-MPC day and ~1 min per PID day on one CPU core)
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import multiprocessing as mp

import pandas as pd

from tmpc.paths import DAILY_DIR, REPO_ROOT

OUT = REPO_ROOT / 'examples' / 'power'


def job(args):
    label, trace, start = args
    from tmpc.data.traces import load_trace
    from tmpc.envs.cooling_env import CoolingEnv, STEPS_PER_HOUR, site_power
    from tmpc.evaluation.controllers import make_controller
    env, policy = CoolingEnv(trace, pairings=[0]), make_controller(label)
    if hasattr(policy, 'reset'):
        policy.reset()
    obs, _ = env.reset(options={'start_hour': start, 'pairing': 0})
    time, rows, done = load_trace(trace)['time'][start * STEPS_PER_HOUR:], [], False
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs, env))
        done = terminated or truncated
        rows.append({'time': time[len(rows)], 'start_hour': start, **site_power(env, obs, info),
                     'hottest_C': info['hottest_C'], 'wetbulb_C': float(obs['wetbulb_C'][0]),
                     'tower_offset_K': float(info['action']['tower_offset_K'][0]),
                     'pump_dp_psi': float(info['action']['dp_psi'].mean())})
    return label, trace, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--controllers', nargs='+', default=['T-MPC', 'PID'])
    ap.add_argument('--traces', nargs='+', default=['acme_test', 'ood_kalos'])
    ap.add_argument('--days', type=int)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    from tmpc.envs.cooling_env import eval_starts
    from tmpc.evaluation.controllers import PAPER
    jobs = [(c, t, h) for c in a.controllers for t in a.traces for h in eval_starts(t)[:a.days]]
    parts = {}
    with mp.get_context('spawn').Pool(a.workers) as pool:
        for c, t, df in pool.imap(job, jobs, chunksize=1):
            parts.setdefault((c, t), []).append(df)
            print(f'{c} {t} hour {df.start_hour[0]}: IT {df.it_kW.mean():.0f} kW, total {df.total_kW.mean():.0f} kW', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ref = pd.read_csv(DAILY_DIR / 'curves_unseen.csv').set_index(['controller', 'trace', 'start_hour']).sort_index()
    for (c, t), dfs in parts.items():
        df = pd.concat(dfs, ignore_index=True)
        if a.days is None:
            df.round(3).to_csv(OUT / f"{c.lower()}_{t}.csv.gz", index=False, compression={'method': 'gzip', 'mtime': 0})
        g = df.groupby('start_hour')
        kwh = (df.cdu_pumps_kW + df.tower_fans_kW).groupby(df.start_hour).sum() * 15 / 3600
        r = ref.loc[(PAPER.get(c, c), t)].loc[kwh.index]
        m40 = g.hottest_C.apply(lambda s: (s >= 40).mean() * 1440)
        print(f'{c} {t}: {kwh.mean():.3f} kWh/day (paper {r.total_kWh.mean():.3f}), {m40.mean():.3f} min/day >= 40 °C '
              f'(paper {r.pct_time_ge40.mean() * 14.4:.3f}); largest difference on a day '
              f'{(kwh - r.total_kWh).abs().max():.2e} kWh, {(m40 - r.pct_time_ge40 * 14.4).abs().max():.2e} min')


if __name__ == '__main__':
    main()
