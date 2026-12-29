"""Run the CDU load forecasting experiments (tmpc/forecasting/experiments.py); results and
checkpoints are cached: delete a checkpoint in models/forecast/ to retrain it.
Usage: python scripts/train_load_forecast.py sweep            # 1D-CNN lookback sweep (15-480 min)
       python scripts/train_load_forecast.py compare [--lookback MIN]   # 4 models at the best (or given) lookback
       python scripts/train_load_forecast.py quantile [--lookback MIN] [--seed N]  # 1D-CNN with P50 + P90 (plantmpc:preview=cdu90)
       python scripts/train_load_forecast.py multiquantile   # P50 ... P99, for the quantile sweep (not in the repo, 103 MB)
"""
import argparse

import tmpc  # noqa: F401  (libstdc++ preload)
from tmpc.forecasting import experiments as ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['sweep', 'compare', 'quantile', 'multiquantile'])
    ap.add_argument('--lookback', type=int, default=None, help='minutes (compare; default: best of the sweep on val)')
    ap.add_argument('--seed', type=int, default=0, help='quantile: seed N > 0 -> cnn1d_q_sN_L<min> (preview=cdu90@cnn1d_q_sN_L60)')
    args = ap.parse_args()
    log = lambda m: print(m, flush=True)
    if args.stage == 'sweep':
        ex.lookback_sweep(log=log)
    elif args.stage == 'quantile':
        ex.get_model('cnn1d_q' + (f'_s{args.seed}' if args.seed else ''), args.lookback or 60, log)
    elif args.stage == 'multiquantile':        # P50 ... P99, for the quantile sweep (plantmpc:preview=cdu90@cnn1d_mq_L60,q=95)
        ex.get_model('cnn1d_mq', args.lookback or 60, log)
    else:
        ex.compare(args.lookback or ex.best_lookback(), log=log)


if __name__ == '__main__':
    main()
