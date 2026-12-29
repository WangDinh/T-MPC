"""Reference controllers on the PPO runs' checkpoint-selection blocks (tmpc/training/ppo.py: val_blocks
of acme_train, 3 blocks of 8 h, the hottest window of 3 training days), scored as the runs' own evaluate(): energy per
block and violation summed over the blocks. Lets the PPO evaluation curves (results/ppo/<run>/evals.csv) be read
against the MPC and PID on exactly the same blocks.
Usage: python scripts/selection_blocks_ref.py [--gpu] -> results/daily/selection_blocks_ref.csv
"""
import os
import sys
if '--gpu' not in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import pandas as pd

import tmpc  # noqa: F401
from tmpc.paths import DAILY_DIR
from tmpc.evaluation.controllers import make_controller
from tmpc.evaluation.rollout import run_env_episode
from tmpc.training.ppo import EVAL_HOURS, LIMIT_C, val_blocks

CONTROLLERS = ['plantmpc:limit=38.5,w=200,preview=cdu90', 'pid_tp:set=38,kp=4', 'fixed:dp=38,tower=-2']   # MPC, PID, max cooling (paper_figures.MAXC)
DT_H = 15 / 3600


def main():
    rows = []
    for c in CONTROLLERS:
        for h in val_blocks('acme_train'):
            df = run_env_episode(make_controller(c), 'acme_train', h, hours=EVAL_HOURS)
            rows.append(dict(controller=c, start_hour=h, pump_kWh=df.pump_kW.sum() * DT_H, fan_kWh=df.fan_kW.sum() * DT_H,
                             total_kWh=(df.pump_kW + df.fan_kW).sum() * DT_H, violation_Kh=df.cost_Kh.sum(),
                             pct_time_ge40=100 * (df.hottest_C >= LIMIT_C).mean(), hottest_max_C=df.hottest_C.max()))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(DAILY_DIR / 'selection_blocks_ref.csv', index=False)


if __name__ == '__main__':
    main()
