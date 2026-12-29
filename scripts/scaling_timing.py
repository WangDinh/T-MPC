"""Compute time vs the number of CDUs: one plant MPC decision (load forecast + tower
and CDU search, tmpc/control/plant_mpc.py) and one 15 s step of the Python plant (tmpc/plant/plant.py), for N CDUs.

The MPC is fed a real warm 5-CDU state (acme_val, first evaluation day, after 1 h of the MPC) copied N / 5 times, so
the numbers are the cost of the search, not of a particular plant state. Timing on one CPU thread (as in the
evaluations; CUDA hidden) and, with --gpu, on the GPU.
Writes results/daily/scaling_timing.csv.
Usage: python scripts/scaling_timing.py [--cdus 5 10 25 50 100] [--gpu]
"""
import os
import sys

if '--gpu' not in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse
import time

import numpy as np
import pandas as pd

import tmpc  # noqa: F401


def tile_obs(obs, k):
    out = {}
    for key, v in obs.items():
        if key in ('blade_C', 'power_kW', 'supply_C', 'return_C', 'facility_flow_kgs', 'pump_kW'):
            out[key] = np.concatenate([v] * k, axis=0)
        elif key == 'fan_kW':
            out[key] = v * k
        else:
            out[key] = v
    return out


class FakeEnv:
    """What the MPC's forecaster reads from the env: trace name and row."""
    def __init__(self, trace, row):
        self.trace, self.row = trace, row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cdus', nargs='+', type=int, default=[5, 10, 25, 50, 100])
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--plant-steps', type=int, default=20)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    from tmpc.control.plant_mpc import make_plant_mpc
    from tmpc.envs.cooling_env import CoolingEnv, eval_starts, exogenous, plant_inputs, WETBULB_IN, TOWER_IN
    from tmpc.plant import PythonPlant
    from tmpc.utils import device

    name = 'plantmpc:limit=38.5,w=200,preview=cdu90'
    env = CoolingEnv('acme_val')
    obs, _ = env.reset(options={'start_hour': eval_starts('acme_val')[0], 'pairing': 0})
    mpc = make_plant_mpc(name)
    hist = []
    for _ in range(240):                                   # 1 h of the MPC: a realistic 5-CDU history
        obs, *_ = env.step(mpc(obs, env))
        hist.append(obs)
    load5 = exogenous('acme_val')[0]
    rows = []
    for n in a.cdus:
        assert n % 5 == 0, n
        k = n // 5
        m = make_plant_mpc(name)
        fake = FakeEnv(f'tiled_{n}', env.row)
        m.forecaster._load[fake.trace] = np.tile(load5.reshape(len(load5), 5, 3).sum(2) / 1e3, (1, k)).astype(np.float32)
        for o in hist[-4 * m.K::4]:                        # fill the encoder window (one decision per minute)
            m.k = 0
            m(tile_obs(o, k), fake)
        times = []
        for _ in range(a.repeats):
            m.k = 0
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            m(tile_obs(hist[-1], k), fake)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        # plant: 15 s steps (15 substeps each; sparse solve above 10 CDUs) from the hot start, with the tiled load
        p = PythonPlant(n_cdu=n)
        P, V, Su, D = plant_inputs(n)
        p.set(P, np.tile(load5[env.row], k)); p.set(WETBULB_IN, 298.0); p.set(Su, np.full(n, 20.0))
        p.set(D, np.full(n, 31.0)); p.set(V, np.full(3 * n, 1 / 3)); p.set(TOWER_IN, 298.0 + 5.56)
        p.do_step(step_size=15.0)
        t0 = time.perf_counter()
        for _ in range(a.plant_steps):
            p.do_step(step_size=15.0)
        plant_ms = (time.perf_counter() - t0) / a.plant_steps * 1e3
        rows.append({'cdus': n, 'device': device.type, 'candidates': n * 10 * 5 * 2,
                     'mpc_ms_median': 1e3 * np.median(times), 'mpc_ms_p90': 1e3 * np.percentile(times, 90),
                     'plant_ms_per_step': plant_ms, 'plant_volumes': len(p.tp.VOLS)})
        print(rows[-1], flush=True)
    from tmpc.paths import DAILY_DIR
    out = DAILY_DIR / 'scaling_timing.csv'
    df = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[old.device != df.device.iloc[0]], df], ignore_index=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
