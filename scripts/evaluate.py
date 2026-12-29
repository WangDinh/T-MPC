"""Evaluate controllers on CoolingEnv's fixed scenarios (tmpc/envs/cooling_env.py, Python plant): every 24 h block
of each test trace from hour 12 (eval_starts), each from the saved warm plant, the same for every controller.
Writes results/daily/<out> (one row per controller x trace x day) and prints per trace and controller: energy per
day (pump, fan, total kWh), violation (hottest blade's K·h above 40 °C per day, days with any), p99 / peak.
Controllers: tmpc/evaluation/controllers.py make_controller names.
Usage: python scripts/evaluate.py --controllers T-MPC PID ... [--traces acme_test ...] [--days N]
       [--workers 4] [--out eval.csv] [--gpu]
Finished days go to results/daily/<out>.partial as they come; after a crash the same command resumes from it.
--gpu: the learned controllers (plant MPC, forecaster) run on the GPU, one CUDA context per worker (~1 min per MPC day
instead of ~4-6 on a CPU thread); results match the CPU to float rounding. Without it the GPU is hidden.
"""
import os
import sys
if '--gpu' not in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse
import multiprocessing as mp
import time

import pandas as pd

TRACES = ('acme_test', 'ood_kalos')


def job(args):
    controller, trace, start = args
    import tmpc  # noqa: F401
    from tmpc.evaluation.controllers import make_controller
    from tmpc.evaluation.rollout import run_env_episode
    df = run_env_episode(make_controller(controller), trace, start)
    dt_h = 15 / 3600
    hot = df['hottest_C']
    return dict(controller=controller, trace=trace, start_hour=start, pump_kWh=df.pump_kW.sum() * dt_h,
                fan_kWh=df.fan_kW.sum() * dt_h, total_kWh=(df.pump_kW + df.fan_kW).sum() * dt_h,
                violation_Kh=df.cost_Kh.sum(), pct_time_ge40=100 * (hot >= 40).mean(), hottest_p99_C=hot.quantile(0.99),
                hottest_max_C=hot.max(), tower_offset_mean_K=df.tower_offset_K.mean(), dp_mean_psi=df.dp_psi.mean(),
                dp_moves=df.dp_moves.sum(), dp_tv_psi=df.dp_tv_psi.sum(), tower_moves=df.tower_moves.sum(),
                tower_tv_K=df.tower_tv_K.sum())


def summarize(df):
    g = df.groupby(['trace', 'controller'], sort=False)
    return pd.DataFrame({'days': g.size(), 'pump_kWh': g.pump_kWh.mean(), 'fan_kWh': g.fan_kWh.mean(),
                         'total_kWh': g.total_kWh.mean(), 'viol_Kh': g.violation_Kh.mean(),
                         'days_ge40': g.hottest_max_C.apply(lambda s: int((s >= 40).sum())),
                         'p99_C': g.hottest_p99_C.mean(), 'peak_C': g.hottest_max_C.max()}).round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--controllers', nargs='+', required=True)
    ap.add_argument('--traces', nargs='*', default=list(TRACES))
    ap.add_argument('--days', type=int, help='only the first N days of each trace')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default='eval.csv', help='file name under results/daily/')
    ap.add_argument('--gpu', action='store_true', help='run learned controllers on the GPU (see the docstring)')
    args = ap.parse_args()
    import tmpc  # noqa: F401
    from tmpc.envs.cooling_env import eval_starts
    from tmpc.evaluation.controllers import PAPER
    from tmpc.paths import DAILY_DIR
    args.controllers = [PAPER.get(c, c) for c in args.controllers]
    jobs = [(c, t, h) for t in args.traces for h in eval_starts(t)[:args.days] for c in args.controllers]
    out = DAILY_DIR
    out.mkdir(parents=True, exist_ok=True)
    partial = out / f'{args.out}.partial'               # one row per finished day: a crash loses nothing, rerun resumes
    done = set()
    if partial.exists() and partial.stat().st_size:
        p = pd.read_csv(partial)
        done = set(zip(p.controller, p.trace, p.start_hour))
    todo = [j for j in jobs if j not in done]
    print(f'{len(args.controllers)} controllers, {len(jobs)} day-episodes ({len(jobs) - len(todo)} already done)',
          flush=True)
    t0 = time.time()
    with mp.get_context('spawn').Pool(args.workers) as pool, open(partial, 'a') as f:
        for i, row in enumerate(pool.imap_unordered(job, todo, chunksize=1)):
            pd.DataFrame([row]).to_csv(f, header=f.tell() == 0, index=False)
            f.flush()
            if (i + 1) % 50 == 0:
                print(f'{i + 1}/{len(todo)} days, {time.time() - t0:.0f} s', flush=True)
    order = {j: i for i, j in enumerate(jobs)}
    df = pd.read_csv(partial)
    df = df.iloc[sorted(range(len(df)), key=lambda i: order[(df.controller[i], df.trace[i], df.start_hour[i])])]
    df.to_csv(out / args.out, index=False)
    partial.unlink()
    pd.set_option('display.width', 250)
    print(summarize(df).to_string())
    print(f'finished in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
