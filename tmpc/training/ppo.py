"""LC-Opt's RL baseline on CoolingEnv (tmpc/envs/cooling_env.py, Python plant): the paper's multi-head setup
(MultiHead_CA_PPO cabinet agent with LC-Opt's 64-64 MLP, shared by the 5 CDUs, + discrete CA_PPO cooling-tower agent,
via multiagent_ppo_dtde), trained on 24 h CoolingEnv episodes.

Observations: LC-Opt's scaled batch ({'CDUCAB': (5, 6), 'CT': (1, 4)}, LCOptAdapter.batch). Actions: decoded as in LCOptAdapter
(top-level [-1, 1] -> supply 20-40 °C, Δp 25-38 psi; valve-level = the Dirichlet openings), except the tower: the CT
agent keeps its 9 discrete actions, but they are offsets over CoolingEnv's wide range (TOWER_OFFSETS, -2..+4 K from
wet-bulb + 5.56 K) instead of LC-Opt's ±0.2 K.

Reward (energy + limit, CoolingEnv's own reward is unused):
  cabinet c: 1 - pump_c / PUMP_REF_KW - WARN_WEIGHT * sum over its 3 blades of (T - 38 °C)+^2 - LIMIT_PENALTY [any blade >= 40 °C]
  tower:     1 - (pump total + fan) / (5 PUMP_REF_KW) - mean over cabinets of their warning terms - LIMIT_PENALTY [same]
The cabinets get no fan share: at a fixed tower setpoint their actions hardly change the fan power (supply 20 -> 30 °C
and Δp 38 -> 25 psi: 16.3 vs 16.0 kW), so it would only add noise to their returns. The tower agent pays for the
whole plant's energy, since its setpoint moves the fan power (0-115 kW) and, through the blades, the pumps.
No termination: a breach costs LIMIT_PENALTY per step and the episode goes on.

Truncation: episodes always last 5760 steps (24 h) and the PPO update runs every UPDATE_TIMESTEP = 480 steps, which
divides 5760, so every episode end falls on the end of a rollout buffer. is_terminal stays False throughout, so the
return of a buffer's last step is bootstrapped from the critic's value of `next_state`, which at an episode end is
the truncated episode's final observation: truncation is bootstrapped exactly, not treated as a terminal state.

PPO (K_epochs 50, clip 0.2, lr 3e-4 / 1e-3, action std 0.6 decayed 0.05 per 250k steps to 0.1),
gamma 0.99 (as the energy runs). Training episodes: random acme_train pairing and start hour (env.reset(seed=...)).

Evaluation / early stopping: every `eval_every` steps the greedy policy runs EVAL_DAYS fixed blocks of EVAL_HOURS h
of `select_trace` (default acme_val; acme_train keeps all val/test/Kalos days unseen, as for the MPC and PID tuning)
(val_blocks(): days spread over eval_starts(select_trace), each block the EVAL_HOURS window of that day with
the highest mean wet-bulb, i.e. the hardest part of the day for the tower). The best checkpoint is the one with the
lowest total energy among evaluations with violation <= VIOL_TOL_KH (K·h above 40 °C over all blocks); while no
evaluation meets that, the one with the least violation is kept (eval_key()). Training stops after `patience`
evaluations without a better key.

Settings of the paper (appendix on PPO training; scripts/train_ppo.py has the commands):
- reward='lcopt' (--reward lcopt; run name mlp-cooling_env-lcopt-*): LC-Opt's own reward_shaping_v2
  (its SmallFrontierModel, with the multi-head env's valve scaling) instead of energy + limit,
  lcopt_rewards():
    cabinet c: 1.0 * (6 - sum_k |(2 v_ck - 1) - s(P_ck)|) + 3.0 * (3 - sum_k s(T_ck)) / 3
    tower:     (2 - sum over the 2 cells of s(fan_i)) / 2
  with LC-Opt's observation scaling s(T) = 2 (T - 273.15 K) / 100 K - 1 (blade_C = the FMU's boundary_k.port.T),
  s(P) = 2 P / 0.34 MW - 1 (blade-group power), s(fan) = 2 PFan / (0.55 * 149.14 kW) - 1 (CT_nominal_power_per_cell),
  v_ck the valve opening sent to the plant (the Dirichlet sample in [0, 1]; MH_SmallFrontierModel maps it to 2v - 1
  before the base env's reward reads it). Same constants (6.0, w1 = 1, w2 = 3), no energy term for the cabinets, no
  limit penalty, no termination. Adaptations: (1) s(P_ck) is the blade-group power of the observation the action was
  chosen from (LC-Opt's previous_state); in SmallFrontierModel that observation already holds the load applied during
  the step, CoolingEnv observes the load of the step just simulated, so here it lags the applied load by one 15 s
  step. (2) The tower reward reads CoolingEnv's fan_kW (the same two cells' CT.PFan, in kW) instead of the scaled FMU
  observation. Gamma stays 0.99 as the energy runs (LC-Opt's own trainers use 0.8). Checkpoint selection is unchanged:
  eval_key() on energy and violation, not on this reward.
- actions='tp' (--actions tp; run name mlp_tp-cooling_env-*): the agents set only the tower offset (the same 9
  discrete TOWER_OFFSETS) and pump Δp per CDU, as the MPC, PID and bang-bang. TowerPumpAdapter overwrites the decoded
  supply set-point with 20 °C and the valves with the blade-group power split (power_kW + 1e-3, normalized per CDU:
  rule_action / classic._plant_action). The network is unchanged (LC-Opt's 2 + 3 cabinet outputs) and PPO stores and
  scores the sampled actions as before; the ignored supply and valve samples have no effect on the plant, so they only
  add zero-mean noise to the PPO ratio (their log-probs stay in it). Applied at evaluation too
  (load_cooling_env_policy reads `actions` from the run's config.json).
"""
import json
import time

import numpy as np
import pandas as pd
import torch

from tmpc.paths import PPO_CHECKPOINTS_DIR, PPO_RESULTS_DIR
from tmpc.envs.cooling_env import CoolingEnv, LCOptAdapter, STEPS_PER_HOUR, STEP_S, eval_starts, exogenous
from tmpc.algorithms.multiagent import multiagent_ppo_dtde
from tmpc.evaluation.rollout import run_env_episode
from tmpc.utils import device

TOWER_OFFSETS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0)   # K from wet-bulb + 5.56 K; index 3 = default
PUMP_REF_KW = 6.5              # one CDU's two pumps at maximum Δp
WARN_C, LIMIT_C = 38.0, 40.0
WARN_WEIGHT, LIMIT_PENALTY = 0.1, 10.0
UPDATE_TIMESTEP = 480          # divides the 5760-step episode (see the module docstring)
EVAL_DAYS, EVAL_HOURS = 3, 8
VIOL_TOL_KH = 0.01
DT_H = STEP_S / 3600


class WideTowerAdapter(LCOptAdapter):
    """LC-Opt adapter with the CT agent's 9 actions spread over CoolingEnv's tower range."""
    TOWER_OFFSETS = TOWER_OFFSETS


class TowerPumpAdapter(WideTowerAdapter):
    """actions='tp': as WideTowerAdapter, but only the tower offset and the pump Δp come from the policy; supply 20 °C
    and valves split by blade-group power (the rule of the MPC, PID and bang-bang)."""

    def __call__(self, obs, env=None):
        a = super().__call__(obs, env)
        p = obs['power_kW'] + 1e-3
        a['supply_C'] = np.full(len(p), 20.0)
        a['valves'] = p / p.sum(axis=1, keepdims=True)
        return a


# actions='lcopt': LC-Opt's original action set, incl. its small tower steps (±0.2 K around the default)
ADAPTERS = {'full': WideTowerAdapter, 'tp': TowerPumpAdapter, 'lcopt': LCOptAdapter}
REWARDS = ('energy', 'lcopt')


def build_agents(lr_actor=3e-4, lr_critic=1e-3, gamma=0.80, K_epochs=50, eps_clip=0.2, action_std=0.6):
    """LC-Opt's agents: one multi-head cabinet agent shared by the 5 CDUs, one discrete tower agent."""
    ppo = dict(lr_actor=lr_actor, lr_critic=lr_critic, gamma=gamma, K_epochs=K_epochs, eps_clip=eps_clip, action_std_init=action_std)
    return multiagent_ppo_dtde({
        'CDUCAB': dict(state_dim=6, action_dim={'top-level': 2, 'valve-level': 3}, num_centralized_actions=5, **ppo),
        'CT': dict(state_dim=4, action_dim=9, num_centralized_actions=1, has_continuous_action_space=False, **ppo)},
        agent_type='MultiHead_CA_PPO')


def greedy_policy(agents):
    """The mean action of the cabinet agent and the most likely choice of the tower agent."""
    cab, tower = agents.agents['CDUCAB'], agents.agents['CT']

    @torch.no_grad()
    def act(batch, env):
        ct = int(tower.policy_old.actor(torch.FloatTensor(batch['CT']).to(device)).argmax(-1).item())
        top, valves = cab.policy_old.mean_action(torch.FloatTensor(batch['CDUCAB']).to(device))
        return {'top-level': top.cpu().numpy(), 'valve-level': valves.cpu().numpy(), 'tower': ct}
    return act


def rewards(obs, fan_kW):
    """-> (5 cabinet rewards, tower reward, breach)."""
    blade, pump = obs['blade_C'], obs['pump_kW']
    breach = bool(blade.max() >= LIMIT_C)
    warn = WARN_WEIGHT * (np.maximum(blade - WARN_C, 0) ** 2).sum(axis=1)
    cab = 1 - pump / PUMP_REF_KW - warn - LIMIT_PENALTY * breach
    ct = 1 - (pump.sum() + fan_kW) / (5 * PUMP_REF_KW) - warn.mean() - LIMIT_PENALTY * breach
    return cab, ct, breach


LCOPT_W1, LCOPT_W2 = 1.0, 3.0                 # reward_shaping_v2's weights
LCOPT_POWER_REF_W = 0.34e6                     # SmallFrontierModel.variable_ranges: ComputePowerBlade [0, 0.34 MW]
LCOPT_FAN_REF_W = 0.55 * 149140                # SmallFrontierModel.CT_nominal_power_per_cell


def lcopt_rewards(prev_obs, obs, valves):
    """LC-Opt's reward_shaping_v2 on CoolingEnv signals (module docstring) -> (5 cabinet rewards, tower reward).
    prev_obs: the observation the action was chosen from; obs: the one after the step; valves (5, 3) the applied
    openings in [0, 1]."""
    s_power = 2 * prev_obs['power_kW'] * 1e3 / LCOPT_POWER_REF_W - 1
    s_temp = 2 * obs['blade_C'] / 100 - 1
    comp1 = 6.0 - np.abs((2 * np.asarray(valves) - 1) - s_power).sum(axis=1)
    comp2 = (3 - s_temp.sum(axis=1)) / 3
    s_fan = 2 * obs['fan_kW'] * 1e3 / LCOPT_FAN_REF_W - 1
    return LCOPT_W1 * comp1 + LCOPT_W2 * comp2, (2 - s_fan[:2].sum()) / 2


def val_blocks(trace='acme_val', days=EVAL_DAYS, hours=EVAL_HOURS):
    """Fixed selection blocks (start hours on `trace`): `days` days spread over eval_starts(trace), in each the
    `hours`-long window with the highest mean wet-bulb."""
    starts = eval_starts(trace)
    _, wb, _ = exogenous(trace)
    blocks = []
    for d in np.linspace(0, len(starts) - 1, days).round().astype(int):
        cand = range(starts[d], starts[d] + 24 - hours + 1)
        blocks.append(max(cand, key=lambda h: wb[h * STEPS_PER_HOUR:(h + hours) * STEPS_PER_HOUR].mean()))
    return blocks


def eval_key(e):
    """Smaller is better: first meet the violation tolerance, then the least energy."""
    return (0, e['eval total kWh']) if e['eval violation Kh'] <= VIOL_TOL_KH else (1, e['eval violation Kh'])


def run_label(tag=None, reward='energy', actions='full'):
    return ('mlp' if actions == 'full' else f'mlp_{actions}') + f'-cooling_env-{reward}' + (f'-{tag}' if tag else '')


def train(run_name=None, max_steps=2_000_000, eval_every=100_000, patience=8, seed=1, gamma=0.99, action_std=0.6,
          select_trace='acme_val', reward='energy', actions='full', log=print):
    assert reward in REWARDS and actions in ADAPTERS, (reward, actions)
    Adapter = ADAPTERS[actions]
    config = dict(variant='mlp', env='CoolingEnv', reward=reward, actions=actions, max_steps=max_steps,
                  eval_every=eval_every, patience=patience, seed=seed, gamma=gamma, action_std=action_std, update_timestep=UPDATE_TIMESTEP,
                  tower_offsets=TOWER_OFFSETS, pump_ref_kW=PUMP_REF_KW, warn_C=WARN_C, limit_C=LIMIT_C,
                  warn_weight=WARN_WEIGHT, limit_penalty=LIMIT_PENALTY, select_trace=select_trace, val_blocks=val_blocks(select_trace),
                  eval_hours=EVAL_HOURS, viol_tol_Kh=VIOL_TOL_KH, threads=torch.get_num_threads())
    run_name = f'{run_name or run_label(reward=reward, actions=actions)}/seed{seed}'
    out_dir = PPO_RESULTS_DIR / run_name
    ckpt_dir = PPO_CHECKPOINTS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'config.json').write_text(json.dumps(config, indent=1))
    log_file, print_log = open(out_dir / 'train.log', 'a'), log

    def log(msg):
        print_log(msg)
        log_file.write(f'{msg}\n')
        log_file.flush()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    action_std_decay_rate, min_action_std, action_std_decay_freq = 0.05, 0.1, 250_000
    agents = build_agents(gamma=gamma, action_std=action_std)
    env = CoolingEnv('acme_train')
    ep_len = env.hours * STEPS_PER_HOUR
    assert ep_len % UPDATE_TIMESTEP == 0
    no_done = {**{f'cdu-cabinet-{c}': False for c in range(1, 6)}, 'cooling-tower-1': False}

    def sample(batch, _):                     # stochastic actions; select_action fills the rollout buffers
        top, valves = agents.select_action(batch['CDUCAB'], 'CDUCAB')
        ct = agents.select_action(batch['CT'], 'CT')
        return {'top-level': top, 'valve-level': valves, 'tower': ct}
    actor = Adapter(sample)

    def evaluate():
        dfs = [run_env_episode(Adapter(greedy_policy(agents)), select_trace, h, hours=EVAL_HOURS)
               for h in config['val_blocks']]
        df = pd.concat(dfs, ignore_index=True)
        n = len(dfs)
        return {'eval pump kWh': df.pump_kW.sum() * DT_H / n, 'eval fan kWh': df.fan_kW.sum() * DT_H / n,
                'eval total kWh': (df.pump_kW + df.fan_kW).sum() * DT_H / n, 'eval violation Kh': df.cost_Kh.sum(),
                'eval % time >= 40': 100 * (df.hottest_C >= LIMIT_C).mean(),
                'eval p99 hottest blade': df.hottest_C.quantile(0.99), 'eval peak hottest blade': df.hottest_C.max(),
                'eval tower offset K': df.tower_offset_K.mean(), 'eval dp psi': df.dp_psi.mean()}

    episodes, evals = [], []
    best, bad, t, t0, stop = None, 0, 0, time.time(), None
    while stop is None:
        obs, info0 = env.reset(seed=int(rng.integers(2**31)))
        ep = dict(cab=0.0, ct=0.0, pump=0.0, fan=0.0, viol=0.0, peak=-np.inf, breach_steps=0, offset=0.0)
        n = 0
        for n in range(1, ep_len + 1):
            prev_obs = obs
            obs, _, _, truncated, info = env.step(actor(obs))
            r_cab, r_ct, breach = rewards(obs, info['fan_kW'])
            if reward == 'lcopt':
                r_cab, r_ct = lcopt_rewards(prev_obs, obs, info['action']['valves'])
            batch = actor.batch(obs)
            agents.agents['CDUCAB'].next_state = batch['CDUCAB']
            agents.agents['CT'].next_state = batch['CT']
            agents.collect_rewards_and_terminals(
                {**{f'cdu-cabinet-{c + 1}': r_cab[c] for c in range(5)}, 'cooling-tower-1': r_ct}, no_done)
            ep['cab'] += r_cab.mean()
            ep['ct'] += r_ct
            ep['pump'] += info['pump_kW'] * DT_H
            ep['fan'] += info['fan_kW'] * DT_H
            ep['viol'] += info['cost']
            ep['peak'] = max(ep['peak'], info['hottest_C'])
            ep['breach_steps'] += breach
            ep['offset'] += info['action']['tower_offset_K'][0]
            t += 1

            if t % UPDATE_TIMESTEP == 0:
                agents.update('CDUCAB')
                agents.update('CT')
            if t % action_std_decay_freq == 0:
                agents.decay_action_std(action_std_decay_rate, min_action_std, 'CDUCAB')
            if t % eval_every == 0:
                e = {'step': t, **evaluate(), 'minutes': (time.time() - t0) / 60}
                evals.append(e)
                if best is None or eval_key(e) < eval_key(best):
                    best, bad = e, 0
                    for agent_id in ('CDUCAB', 'CT'):
                        agents.save(ckpt_dir / f'best_agent_{agent_id}.pth', agent_id)
                else:
                    bad += 1
                log(f'[{run_name}] step {t:,}  eval {e["eval total kWh"]:.1f} kWh/block (pump {e["eval pump kWh"]:.1f}, '
                    f'fan {e["eval fan kWh"]:.1f})  violation {e["eval violation Kh"]:.3f} K·h  '
                    f'p99 {e["eval p99 hottest blade"]:.2f} °C  peak {e["eval peak hottest blade"]:.2f} °C  '
                    f'tower {e["eval tower offset K"]:+.2f} K  ({e["minutes"]:.0f} min){"  *" if bad == 0 else ""}')
                pd.DataFrame(evals).to_csv(out_dir / 'evals.csv', index=False)
                if bad >= patience:
                    stop = f'early stop: no improvement in {patience} evaluations'
            if t >= max_steps and stop is None:
                stop = 'reached max_steps'
            if stop or truncated:
                break
        episodes.append({'episode': len(episodes), 'step': t, 'pairing': info0['pairing'],
                         'start_hour': info0['start_hour'], 'steps': n, 'reward_CDUCAB': ep['cab'], 'reward_CT': ep['ct'],
                         'pump_kWh': ep['pump'], 'fan_kWh': ep['fan'], 'violation_Kh': ep['viol'],
                         'peak_C': ep['peak'], 'breach_steps': ep['breach_steps'], 'tower_offset_K': ep['offset'] / n})
        pd.DataFrame(episodes).to_csv(out_dir / 'episodes.csv', index=False)
        log(f'[{run_name}] episode {len(episodes)} (pairing {info0["pairing"]}, hour {info0["start_hour"]}): step {t:,}, '
            f'pump {ep["pump"]:.0f} + fan {ep["fan"]:.0f} kWh, violation {ep["viol"]:.2f} K·h, peak {ep["peak"]:.1f} °C, '
            f'tower {ep["offset"] / n:+.2f} K, {(time.time() - t0) / t * 1e3:.1f} ms/step, {(time.time() - t0) / 60:.1f} min')
    log(f'[{run_name}] {stop} at step {t:,}; best eval at step {best["step"] if best else None}: '
        f'{best["eval total kWh"]:.1f} kWh/block, violation {best["eval violation Kh"]:.3f} K·h' if best else
        f'[{run_name}] {stop} at step {t:,}; no evaluation')
    (out_dir / 'done.txt').write_text(f'{stop} at step {t}\n')
    return pd.DataFrame(evals)


def load_cooling_env_policy(run_id):
    """Greedy CoolingEnv policy `policy(obs, env) -> action dict` (with reset()) of a run's best checkpoint
    (run id <name>/seed<N>), with the run's action adapter (config.json 'actions'; runs without it: 'full')."""
    cfg = PPO_RESULTS_DIR / run_id / 'config.json'
    actions = json.loads(cfg.read_text()).get('actions', 'full') if cfg.exists() else 'full'
    agents = build_agents()
    for agent_id in ('CDUCAB', 'CT'):
        agents.load(PPO_CHECKPOINTS_DIR / run_id / f'best_agent_{agent_id}.pth', agent_id)
    return ADAPTERS[actions](greedy_policy(agents))
