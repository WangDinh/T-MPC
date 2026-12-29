"""Collect CoolingEnv rollouts for the plant model (tmpc/data/plant_rollouts.py): random behaviours, 6 h episodes from
random warm states. train: acme_train (all weather pairings); val: acme_val (model selection and checks).
-> data/plant_rollouts/<split>.npz (state, inputs, column names). ~10 min on 24 workers for the defaults.
Usage: python scripts/collect_plant_rollouts.py [--train 1200] [--val 150] [--minutes 360] [--workers 8]
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse
import multiprocessing as mp
import time

import numpy as np


def job(args):
    import tmpc  # noqa: F401
    from tmpc.data.plant_rollouts import collect_episode
    return collect_episode(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', type=int, default=1200)
    ap.add_argument('--val', type=int, default=150)
    ap.add_argument('--minutes', type=int, default=360)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    import tmpc  # noqa: F401
    from tmpc.envs.cooling_env import CoolingEnv
    from tmpc.data.plant_rollouts import STATE, INPUT
    from tmpc.paths import PLANT_ROLLOUTS_DIR
    PLANT_ROLLOUTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    hours = int(np.ceil(args.minutes / 60))
    for split, trace, n in (('train', 'acme_train', args.train), ('val', 'acme_val', args.val)):
        env = CoolingEnv(trace, hours=hours)
        pairings = env.pairings
        starts = {p: env.start_hours(p) for p in pairings}
        jobs = []
        for i in range(n):
            p = int(rng.choice(pairings))
            jobs.append((trace, p, int(rng.choice(starts[p])), args.minutes, int(rng.integers(2**31))))
        t0 = time.time()
        with mp.get_context('spawn').Pool(args.workers) as pool:
            eps = pool.map(job, jobs, chunksize=1)
        np.savez_compressed(PLANT_ROLLOUTS_DIR / f'{split}.npz', state=np.stack([e[0] for e in eps]),
                            inputs=np.stack([e[1] for e in eps]), state_names=np.array(STATE), input_names=np.array(INPUT),
                            episodes=np.array(jobs, dtype=object)[:, :3].astype(str))
        print(f'{split}: {n} episodes x {args.minutes} min in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
