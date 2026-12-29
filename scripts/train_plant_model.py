"""Train the plant model for the plant MPC (tmpc/training/plant_model.py): the CDU model (shared
by the 5 CDUs) and the tower model, on data/plant_rollouts/, and evaluate them chained (the CDU model fed the tower
model's facility supply temperature) on the acme_val rollouts.
-> models/plant/{cdu,tower}_model.pt, results/plant_model/{cdu,tower}_history.csv, chained_eval.csv
(--seed N > 0: the same files with suffix _sN, used by plantmpc@sN; seed 0 is the default model;
--linear: the classical baseline, a linear ridge model on the same data, suffix _linear, used by plantmpc@linear).
Usage: python scripts/train_plant_model.py [--models cdu tower] [--seed N | --linear]
"""
import argparse

import tmpc  # noqa: F401  (libstdc++ preload)
from tmpc.paths import PLANT_CHECKPOINTS_DIR, PLANT_RESULTS_DIR
from tmpc.training.plant_model import (evaluate_chained, fit_linear_plant_model, load_plant_model,
                                              save_plant_model, train_plant_model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['cdu', 'tower'])
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--linear', action='store_true', help='fit the linear (ridge) baseline instead of the GRU')
    args = ap.parse_args()
    out = PLANT_RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    sfx = '_linear' if args.linear else f'_s{args.seed}' if args.seed else ''
    log = lambda m: print(m, flush=True)  # noqa: E731
    for kind in args.models:
        model, info = (fit_linear_plant_model(kind, log=log) if args.linear else
                       train_plant_model(kind, hidden=args.hidden, seed=args.seed, log=log))
        save_plant_model(model, info, PLANT_CHECKPOINTS_DIR / f'{kind}_model{sfx}.pt')
        info['history'].to_csv(out / f'{kind}_history{sfx}.csv', index=False)
    cdu, _ = load_plant_model(PLANT_CHECKPOINTS_DIR / f'cdu_model{sfx}.pt')
    tower, _ = load_plant_model(PLANT_CHECKPOINTS_DIR / f'tower_model{sfx}.pt')
    ev = evaluate_chained(cdu, tower)
    ev.to_csv(out / f'chained_eval{sfx}.csv', index=False)
    print(ev.round(3).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
