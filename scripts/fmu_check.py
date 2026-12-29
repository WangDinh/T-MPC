"""Final controllers on the FMU, closed loop: CoolingEnv with the FMU in place of the
Python plant. Each day: hot start, 12 h of max cooling, then the controller for 24 h (the same day as the evaluation's
scenario), on the FMU and, with the same procedure, on the Python plant. The controllers and their models were built on
the Python plant only.
Writes results/daily/fmu_check.csv (one row per controller x trace x day x plant) and, per run, the per-step series
in results/daily/fmu_check/<plant>_<trace>_<hour>_<controller>.csv.
Usage: python scripts/fmu_check.py [--traces acme_test ood_kalos] [--days 2] [--workers 4] [--controllers ...]
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse
import multiprocessing as mp
import re
import sys
from contextlib import contextmanager

import pandas as pd

CONTROLLERS = ('plantmpc:limit=38.5,w=200,preview=cdu90', 'pid_tp:set=38,kp=4')


class FMUStepError(RuntimeError):
    """The FMU solver could not take a step."""


@contextmanager
def fmu_quiet():
    """Hide the FMU solver's messages, which go to the C-level stdout."""
    sys.stdout.flush()
    saved, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    try:
        yield
    finally:
        os.dup2(saved, 1)
        os.close(saved)
        os.close(null)


class FMUPlant:
    """The FMU behind the Python plant's get / set / do_step / reset interface."""

    def __init__(self):
        import pyfmi
        from tmpc.paths import FMU_PATH, RESULTS_DIR
        (RESULTS_DIR / 'fmu_logs').mkdir(parents=True, exist_ok=True)
        self.fmu = pyfmi.load_fmu(str(FMU_PATH), kind='CS', log_level=0,
                                  log_file_name=str(RESULTS_DIR / 'fmu_logs' / f'fmu_check_{os.getpid()}_log.txt'))
        self._start()

    def reset(self):
        self.fmu.reset()
        self._start()

    def _start(self):
        self.fmu.setup_experiment(start_time=0, stop_time=10 * 86400)
        self.fmu.initialize()
        self.t = 0.0

    def get(self, names):
        return self.fmu.get(names)

    def set(self, names, values):
        self.fmu.set(names, values)

    def do_step(self, step_size=15.0):
        status = self.fmu.do_step(current_t=self.t, step_size=step_size)
        if status not in (0, 1):
            raise FMUStepError(f'fmu.do_step returned status {status} at FMU time {self.t:.0f} s')
        self.t += step_size


def job(args):
    controller, trace, start, plant = args
    import tmpc  # noqa: F401
    from tmpc.envs.cooling_env import CoolingEnv, STEPS_PER_HOUR, WARM_HOURS, rule_action
    from tmpc.evaluation.controllers import make_controller
    from tmpc.paths import DAILY_DIR
    env = CoolingEnv(trace, pairings=[0])
    env.pairing = 0
    if plant == 'fmu':
        with fmu_quiet():
            env.plant = FMUPlant()
    else:
        env.plant.reset()
    env.row = (start - WARM_HOURS) * STEPS_PER_HOUR
    policy = make_controller(controller)
    if hasattr(policy, 'reset'):
        policy.reset()
    obs, rows, failed = env._observe(), [], ''
    try:
        with fmu_quiet():
            while env.row < start * STEPS_PER_HOUR:                # warm-up: max cooling, as the state library
                env._advance(rule_action(obs))
                obs = env._observe()
            env.obs = obs
            for _ in range(24 * STEPS_PER_HOUR):
                obs, _, _, _, info = env.step(policy(obs, env))
                rows.append({'hottest_C': info['hottest_C'], 'pump_kW': info['pump_kW'], 'fan_kW': info['fan_kW'],
                             'tower_offset_K': info['action']['tower_offset_K'][0],
                             'dp_psi': info['action']['dp_psi'].mean()})
    except FMUStepError as e:
        failed = str(e)
    df = pd.DataFrame(rows)
    out = DAILY_DIR / 'fmu_check'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{plant}_{trace}_{start}_{re.sub(r'[^A-Za-z0-9.]+', '_', controller)}.csv", index=False)
    dt_h = 15 / 3600
    hot = df.hottest_C
    return dict(controller=controller, trace=trace, start_hour=start, plant=plant, steps=len(df), failed=failed,
                pump_kWh=df.pump_kW.sum() * dt_h, fan_kWh=df.fan_kW.sum() * dt_h,
                total_kWh=(df.pump_kW + df.fan_kW).sum() * dt_h, pct_time_ge40=100 * (hot >= 40).mean(),
                hottest_p99_C=hot.quantile(0.99), hottest_max_C=hot.max(), tower_offset_mean_K=df.tower_offset_K.mean(),
                dp_mean_psi=df.dp_psi.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--controllers', nargs='+', default=list(CONTROLLERS))
    ap.add_argument('--traces', nargs='+', default=['acme_test', 'ood_kalos'])
    ap.add_argument('--days', type=int, default=2)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    import tmpc  # noqa: F401
    from tmpc.envs.cooling_env import eval_starts
    from tmpc.paths import DAILY_DIR
    jobs = [(c, t, h, p) for t in a.traces for h in eval_starts(t)[:a.days] for c in a.controllers
            for p in ('fmu', 'python')]
    print(f'{len(jobs)} runs', flush=True)
    with mp.get_context('spawn').Pool(a.workers) as pool:
        df = pd.DataFrame(pool.map(job, jobs, chunksize=1))
    df.to_csv(DAILY_DIR / 'fmu_check.csv', index=False)
    pd.set_option('display.width', 250)
    print(df.drop(columns=['failed']).round(3).to_string(index=False))
    print(df[df.failed != ''][['controller', 'trace', 'start_hour', 'failed']].to_string(index=False))


if __name__ == '__main__':
    main()
