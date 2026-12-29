"""LC-Opt's multi-head PPO baseline (LC-Opt's MLP cabinet agent + discrete tower agent) on CoolingEnv, the Python
plant's 24 h warm-start episodes (tmpc/training/ppo.py: wide tower actions, energy + limit reward,
evaluation on fixed acme_val blocks). Runs on CPU.
--quick: 100k steps max, evaluation every 10k, patience 4. Default: 2M steps, evaluation every 100k, patience 8.
Usage: python scripts/train_ppo.py [--quick] [--seed 1] [--max-steps N] [--eval-every N] [--patience N]
       [--gamma 0.99] [--action-std 0.6] [--select-trace acme_val] [--threads 2] [--run-name NAME]
       [--reward energy|lcopt] [--actions full|tp]
Protocol of the paper: --eval-every 20000 --patience 40 --select-trace acme_train
--run-name mlp-cooling_env-energy-trainsel, seeds 1-3.
Settings of the paper (seeds 1-3 each):
  LC-Opt's own setup:    --reward lcopt --actions lcopt --gamma 0.8 --run-name mlp_lcopt-cooling_env-lcopt-trainsel
  Energy reward:         --run-name mlp-cooling_env-energy-trainsel
  Tower + pump only:     --actions tp --run-name mlp_tp-cooling_env-energy-trainsel
Selection always uses energy and violation.
Outputs: results/ppo/<name>/seed<N>/ (config.json, train.log, evals.csv, episodes.csv) and
models/ppo/<name>/seed<N>/best_agent_{CDUCAB,CT}.pth; the name defaults to mlp-cooling_env-energy
(-quick with --quick). Evaluate it with scripts/evaluate.py
--controllers ppo@<name>/seed<N>."""
import argparse
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import tmpc  # noqa: F401  (libstdc++ preload before torch)
import torch
from tmpc.training.ppo import train, run_label

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-name')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--max-steps', type=int, default=2_000_000)
    ap.add_argument('--eval-every', type=int, default=100_000)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--action-std', type=float, default=0.6)
    ap.add_argument('--select-trace', default='acme_val',
                    help='trace of the checkpoint-selection blocks (acme_train keeps every test day unseen)')
    ap.add_argument('--reward', choices=('energy', 'lcopt'), default='energy',
                    help="training reward: energy + limit, or LC-Opt's reward_shaping_v2")
    ap.add_argument('--actions', choices=('full', 'tp', 'lcopt'), default='full',
                    help='full: supply, Δp, valves, tower (-2..+4 K); tp: tower + Δp only (supply 20 °C, valves by power); '
                         "lcopt: LC-Opt's original action set (tower ±0.2 K)")
    ap.add_argument('--threads', type=int, default=2, help='torch CPU threads (keep small: runs share the machine)')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.quick:
        a.max_steps, a.eval_every, a.patience = 100_000, 10_000, 4
    train(a.run_name or run_label('quick' if a.quick else None, a.reward, a.actions), a.max_steps, a.eval_every,
          a.patience, a.seed, gamma=a.gamma, action_std=a.action_std, select_trace=a.select_trace, reward=a.reward,
          actions=a.actions, log=lambda m: print(m, flush=True))
