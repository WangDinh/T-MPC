"""Rollouts on CoolingEnv (tmpc/envs/cooling_env.py) for the plant model (tmpc/training/plant_model.py).

One record per minute (4 env steps, actions held for the minute), for the whole plant:
  state  (M+1, S)  at each minute boundary: STATE columns (blade, CDU and facility temperatures, pump/fan power, flows,
                   tower setpoint, wet-bulb, the last minute's mean load)
  inputs (M, I)    applied during each minute: INPUT columns (actions: supply, Δp, valves, tower offset; mean load and
                   wet-bulb, which the controller knows or forecasts)
Behaviours (per episode, scripts/collect_plant_rollouts.py) cover the region a plant-wide controller explores: per-CDU Δp
held at random levels / drifting / switched by a random-threshold bang-bang; the tower offset held at random levels
in -2…+4 K (10-120 min); valves by power^w with noise; sometimes a random supply setpoint. A guard switches to max
cooling for 15 min when a blade passes 44 °C, so the data stays near the operating region.
"""
import numpy as np

from tmpc.envs.cooling_env import CoolingEnv, N_CDU, TOWER_RANGE_K

STEPS_PER_MIN = 4
GUARD_C, GUARD_MIN = 44.0, 15



def columns(n=N_CDU):
    """STATE and INPUT column names for a plant with n CDUs (state_vector / input_vector order)."""
    cdus = range(n)
    state = ([f'blade_C_{c}{k}' for c in cdus for k in range(3)] + [f'supply_C_{c}' for c in cdus]
             + [f'return_C_{c}' for c in cdus] + [f'facility_flow_{c}' for c in cdus]
             + [f'pump_kW_{c}' for c in cdus] + ['fan_kW', 'tower_leaving_C', 'facility_supply_C',
                                                  'facility_return_C', 'tower_set_C', 'wetbulb_C']
             + [f'power_kW_{c}{k}' for c in cdus for k in range(3)])
    inputs = ([f'a_supply_C_{c}' for c in cdus] + [f'a_dp_psi_{c}' for c in cdus]
              + [f'a_valve_{c}{k}' for c in cdus for k in range(3)] + ['a_tower_offset_K']
              + [f'load_kW_{c}{k}' for c in cdus for k in range(3)] + ['wetbulb_mean_C'])
    return state, inputs


STATE, INPUT = columns()


def state_vector(obs):
    return np.concatenate([obs['blade_C'].ravel(), obs['supply_C'], obs['return_C'], obs['facility_flow_kgs'],
                           obs['pump_kW'], [obs['fan_kW'].sum(), obs['tower_leaving_C'].mean()],
                           obs['facility_supply_C'], obs['facility_return_C'], obs['tower_set_C'], obs['wetbulb_C'],
                           obs['power_kW'].ravel()])


def input_vector(action, load_kw, wetbulb_c):
    return np.concatenate([action['supply_C'], action['dp_psi'], np.asarray(action['valves']).ravel(),
                           action['tower_offset_K'], np.asarray(load_kw).ravel(), [wetbulb_c]])


class Behaviour:
    """Random exploration policy, one call per minute: obs -> action dict."""

    def __init__(self, rng):
        self.rng = rng
        self.dp_mode = rng.choice(['held', 'drift', 'bangbang', 'held'])
        self.random_supply = rng.random() < 0.2
        self.on = rng.uniform(37.0, 39.5, N_CDU)
        self.band = rng.uniform(0.3, 1.5, N_CDU)
        self.dp = rng.uniform(25, 38, N_CDU)
        self.dp_left = np.zeros(N_CDU, int)
        self.high = np.ones(N_CDU, bool)
        self.tower, self.tower_left = 0.0, 0
        self.supply, self.supply_left = np.full(N_CDU, 20.0), 0
        self.w, self.w_left = 1.0, 0
        self.guard = 0

    def _dp(self, hot):
        r = self.rng
        if self.dp_mode == 'held':
            new = self.dp_left <= 0
            self.dp = np.where(new, r.choice([25.0, 38.0, -1.0], N_CDU, p=[0.3, 0.2, 0.5]), self.dp)
            self.dp = np.where(self.dp < 0, r.uniform(25, 38, N_CDU), self.dp)
            self.dp_left = np.where(new, r.integers(5, 60, N_CDU), self.dp_left - 1)
        elif self.dp_mode == 'drift':
            self.dp = np.clip(self.dp + 0.1 * (31.5 - self.dp) + r.normal(0, 1.5, N_CDU), 25, 38)
        else:
            self.high = np.where(hot >= self.on, True, np.where(hot <= self.on - self.band, False, self.high))
            self.dp = np.where(self.high, 38.0, 25.0)
        return self.dp

    def __call__(self, obs):
        r = self.rng
        hot = obs['blade_C'].max(axis=1)
        if hot.max() >= GUARD_C:
            self.guard = GUARD_MIN
        if self.tower_left <= 0:
            self.tower = 0.0 if r.random() < 0.25 else float(r.uniform(*TOWER_RANGE_K))
            self.tower_left = int(r.integers(10, 120))
        self.tower_left -= 1
        if self.w_left <= 0:
            self.w, self.w_left = (0.0 if r.random() < 0.1 else float(r.uniform(0.5, 1.5))), int(r.integers(10, 60))
        self.w_left -= 1
        if self.random_supply:
            if self.supply_left <= 0:
                self.supply = np.where(r.random(N_CDU) < 0.5, 20.0, r.uniform(20, 35, N_CDU))
                self.supply_left = int(r.integers(10, 60))
            self.supply_left -= 1
        p = (obs['power_kW'] + 1e-3) ** self.w
        valves = np.stack([r.dirichlet(50 * p[c] / p[c].sum() + 0.5) for c in range(N_CDU)])
        dp = self._dp(hot)
        if self.guard > 0:
            self.guard -= 1
            return {'supply_C': np.full(N_CDU, 20.0), 'dp_psi': np.full(N_CDU, 38.0),
                    'valves': (obs['power_kW'] + 1e-3) / (obs['power_kW'] + 1e-3).sum(1, keepdims=True),
                    'tower_offset_K': np.array([TOWER_RANGE_K[0]])}
        return {'supply_C': self.supply.copy(), 'dp_psi': dp.copy(), 'valves': valves,
                'tower_offset_K': np.array([self.tower])}


def collect_episode(trace, pairing, start_hour, minutes, seed, policy=None):
    """One episode of `minutes` from a saved warm state. policy: obs -> action (default: a random Behaviour).
    Returns state (minutes + 1, S), inputs (minutes, I) float32."""
    env = CoolingEnv(trace, pairings=[pairing], hours=int(np.ceil(minutes / 60)))
    obs, _ = env.reset(options={'start_hour': start_hour, 'pairing': pairing})
    policy = policy or Behaviour(np.random.default_rng(seed))
    states, inputs = [state_vector(obs)], []
    for _ in range(minutes):
        action = policy(obs)
        load, wb = env.preview(STEPS_PER_MIN)
        for _ in range(STEPS_PER_MIN):
            obs, _, _, _, info = env.step(action)
        inputs.append(input_vector(info['action'], load.mean(axis=0), wb.mean()))
        states.append(state_vector(obs))
    return np.asarray(states, np.float32), np.asarray(inputs, np.float32)
