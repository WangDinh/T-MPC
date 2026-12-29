"""Build CoolingEnv's warm-state library (tmpc/envs/cooling_env.py): for each trace (and, for acme_train, each weather
pairing), one max-cooling run over the whole trace on the Python plant, with the plant state saved at the start of
every hour from hour 12. Runs in chunks of CHUNK_HOURS in parallel, each with its own 12 h warm-up from the hot start.
-> data/plant_states/<trace>_p<pairing>.pkl (~15 min on 24 workers).
Usage: python scripts/build_plant_states.py [--traces acme_test ...] [--workers 8]
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse
import multiprocessing as mp
import pickle
import time

import numpy as np

TRACES = ('acme_train', 'acme_val', 'acme_test', 'ood_kalos')
CHUNK_HOURS = 120


def job(args):
    import tmpc  # noqa: F401
    from tmpc.envs.cooling_env import build_states
    return args, build_states(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traces', nargs='*', default=list(TRACES))
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    import tmpc  # noqa: F401
    from tmpc.envs.cooling_env import N_PAIRINGS, STEPS_PER_HOUR, TRAIN_TRACE, WARM_HOURS, exogenous, states_path
    jobs = []
    for trace in args.traces:
        n_h = len(exogenous(trace)[0]) // STEPS_PER_HOUR
        for pairing in range(N_PAIRINGS if trace == TRAIN_TRACE else 1):
            jobs += [(trace, pairing, h, min(h + CHUNK_HOURS, n_h)) for h in range(WARM_HOURS, n_h, CHUNK_HOURS)]
    print(f'{len(jobs)} chunks', flush=True)
    t0 = time.time()
    out = {}
    with mp.get_context('spawn').Pool(args.workers) as pool:
        for (trace, pairing, _, _), (hours, states) in pool.imap_unordered(job, jobs):
            out.setdefault((trace, pairing), []).append((hours, states))
    for (trace, pairing), parts in out.items():
        parts.sort(key=lambda p: p[0][0])
        hours = np.concatenate([p[0] for p in parts])
        states = [s for p in parts for s in p[1]]
        path = states_path(trace, pairing)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({'trace': trace, 'pairing': pairing, 'hours': hours, 'states': states}, f)
        print(f'{path.name}: {len(hours)} states, hours {hours[0]}-{hours[-1]}')
    print(f'finished in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
