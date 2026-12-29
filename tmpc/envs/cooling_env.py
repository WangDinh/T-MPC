"""CoolingEnv: the Gymnasium environment on the Python plant.

- gymnasium API: reset(seed, options) -> (obs, info); step(action) -> (obs, reward, terminated, truncated, info).
- Episodes start from a warm plant: a library of plant states saved every hour of one long max-cooling run over the
  trace (scripts/build_plant_states.py, data/plant_states/). Reset loads one, so there is no hot start and no warm-up.
- An episode lasts `hours` (default 24 h = 5760 steps of 15 s) and ends by time limit (truncated). Breaching the blade
  limit does not end it: info['cost'] is the hottest blade's K·h above `limit_C` in the step (a constraint signal),
  and the reward is -(pump + fan energy in kWh) - violation_weight * cost.
- Load and weather: the trace's 15 blade-group powers; wet-bulb from the trace (pairing 0, as in data/traces/) or,
  for acme_train, from the training weather months at another offset (pairings 1-3: N_PAIRINGS pairings spread over
  Sep-Dec, so Nov-Dec, unused by the trace file, are used too). The trace files are not changed.
- Observations and actions are dicts of arrays in physical units (°C, kW, psi, kg/s); a policy that wants [-1, 1]
  scales them itself. Actions: per CDU supply setpoint (20-40 °C), pump Δp setpoint (25-38 psi), 3 valve openings
  (0-1, applied as given); tower setpoint as an offset from the default wet-bulb + 5.56 K (TOWER_RANGE_K;
  LC-Opt allows only ±0.2 K).
- obs['power_kW'] is the load during the step just simulated.
  env.preview(n) returns the next n steps' load and wet-bulb (an oracle forecast, for load-preview experiments).

- Number of CDUs: from the trace (3 blade-group columns per CDU; 5 for every trace but the *_c<N> scaling traces,
  scripts/build_traces.py --cdus N); the plant is PythonPlant(n_cdu=N), its facility sized to N (tmpc/plant/plant.py).

LCOptAdapter(policy) lets a policy with LC-Opt's observation and action format (the PPO baseline) run here.
"""
import pickle

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from tmpc.paths import PLANT_STATES_DIR

STEP_S = 15.0
STEPS_PER_HOUR = int(3600 / STEP_S)
N_CDU = 5                            # the FMU's; a CoolingEnv's own count is env.n_cdu (from its trace)
N_PAIRINGS = 4                       # acme_train only; other traces use their own wet-bulb column (pairing 0)
TRAIN_TRACE = 'acme_train'
TOWER_DEFAULT_K = 10.0 * 5 / 9       # default tower setpoint = wet-bulb + 5.56 K (as LC-Opt)
TOWER_RANGE_K = (-2.0, 4.0)          # below -2 K the fans cost ~100 kW per K gained
WARM_HOURS = 12                      # library: warm-up from the plant's hot start before the first saved state
MAX_INVALID = 0.05                   # skip episodes with more than 5 % of rows filling gaps in the load data

_IN = 'simulator_1_datacenter_1_computeBlock_{c}_'


def plant_inputs(n=N_CDU):
    """-> power, valve, supply, Δp input names for n CDUs."""
    cdus = range(1, n + 1)
    return ([_IN.format(c=c) + f'cabinet_1_sources_ComputePowerBlade{k}' for c in cdus for k in range(1, 4)],
            [_IN.format(c=c) + f'cabinet_1_sources_Valve_Stpts[{k}]' for c in cdus for k in range(1, 4)],
            [_IN.format(c=c) + 'cdu_1_sources_Tsec_supply_nom_RL' for c in cdus],
            [_IN.format(c=c) + 'cdu_1_sources_dp_nom_RL' for c in cdus])


POWER_IN, VALVE_IN, SUPPLY_IN, DP_IN = plant_inputs()
WETBULB_IN = 'simulator_1_centralEnergyPlant_1_coolingTowerLoop_1_sources_Towb'
TOWER_IN = 'simulator_1_centralEnergyPlant_1_coolingTowerLoop_1_sources_CT_RL_stpt'

_CB = 'simulator[1].datacenter[1].computeBlock[{c}].'
_CT = 'simulator[1].centralEnergyPlant[1].coolingTowerLoop[1].coolingTower[1].'
_HW = 'simulator[1].centralEnergyPlant[1].hotWaterLoop[1].'


def plant_outputs(n=N_CDU):
    """obs key -> (plant output names, scale, offset): value = raw * scale + offset, for n CDUs."""
    cdus = range(1, n + 1)
    return {
        'blade_C': ([_CB.format(c=c) + f'cabinet[1].boundary_{k}.port.T' for c in cdus for k in range(1, 4)], 1, -273.15),
        'supply_C': ([_CB.format(c=c) + 'cdu[1].CabSup_pT.T' for c in cdus], 1, -273.15),
        'return_C': ([_CB.format(c=c) + 'cdu[1].CabRet_pT.T' for c in cdus], 1, -273.15),
        'facility_flow_kgs': ([_CB.format(c=c) + 'cdu[1].valveCDU.m_flow' for c in cdus], 1, 0),
        'pump_kW': ([_CB.format(c=c) + 'cdu[1].CDUP.W' for c in cdus], 2e-3, 0),    # 2 pumps per CDU
        'fan_kW': ([_CT + f'cell[{i}].CT.PFan' for i in (1, 2)], 1e-3, 0),
        'tower_leaving_C': ([_CT + f'cell[{i}].CT.TLvg' for i in (1, 2)], 1, -273.15),
        'facility_supply_C': ([_HW + 'TP_HTWS.T'], 1, -273.15),
        'facility_return_C': ([_HW + 'TP_HTWR.T'], 1, -273.15),
    }


OUTPUTS = plant_outputs()


def states_path(trace, pairing=0):
    return PLANT_STATES_DIR / f'{trace}_p{pairing}.pkl'


def exogenous(trace, pairing=0):
    """(load (n, 3 x CDUs) W, wet-bulb (n,) K, valid (n,)) of a trace and weather pairing."""
    from tmpc.data.traces import load_trace
    tr = load_trace(trace)
    load, wb = tr['trace'][:, :-1].astype(np.float64), tr['trace'][:, -1].astype(np.float64)
    if pairing:
        assert trace.split('_c')[0] == TRAIN_TRACE and 0 < pairing < N_PAIRINGS, (trace, pairing)
        from tmpc.data.acme_traces import split_weather
        w = split_weather('train')
        wb = w[(np.arange(len(load)) + pairing * (len(w) // N_PAIRINGS)) % len(w)].astype(np.float64)
    return load, wb, tr['valid']


def eval_starts(trace, hours=24):
    """Fixed evaluation episodes: consecutive `hours` blocks from hour WARM_HOURS, skipping those with too many
    gap-filling rows (e.g. the 24 h days of acme_test)."""
    _, _, valid = exogenous(trace)
    n_h = len(valid) // STEPS_PER_HOUR
    starts = range(WARM_HOURS, n_h - hours + 1, hours)
    return [h for h in starts if (~valid[h * STEPS_PER_HOUR:(h + hours) * STEPS_PER_HOUR]).mean() <= MAX_INVALID]


def rule_action(obs, tower_offset=0.0):
    """Max cooling (the library's warm-up rule): coldest supply, max Δp, valves by power, default tower."""
    p = obs['power_kW'] + 1e-3
    n = len(p)
    return {'supply_C': np.full(n, 20.0), 'dp_psi': np.full(n, 38.0),
            'valves': p / p.sum(axis=1, keepdims=True), 'tower_offset_K': np.array([tower_offset])}


class CoolingEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, trace=TRAIN_TRACE, pairings=None, hours=24, limit_C=40.0, violation_weight=100.0,
                 tower_range=TOWER_RANGE_K):
        from tmpc.plant import PythonPlant
        self.trace, self.hours, self.limit_C, self.violation_weight = trace, hours, limit_C, violation_weight
        self.tower_range = tower_range
        self.pairings = list(pairings if pairings is not None else
                             (range(N_PAIRINGS) if trace.split('_c')[0] == TRAIN_TRACE else [0]))
        self._exo, self._lib = {}, {}
        n = self.n_cdu = self._exogenous(0)[0].shape[1] // 3
        self.plant = PythonPlant(n_cdu=n)
        self.outputs = plant_outputs(n)
        self.inputs = plant_inputs(n)
        self.shapes = {'blade_C': (n, 3), 'power_kW': (n, 3)}
        self._names = [nm for names, _, _ in self.outputs.values() for nm in names]
        box = lambda shape, lo=-np.inf, hi=np.inf: spaces.Box(lo, hi, shape=shape, dtype=np.float64)
        self.observation_space = spaces.Dict({
            **{k: box(self.shapes.get(k, (len(v[0]),))) for k, v in self.outputs.items()},
            'power_kW': box((n, 3), 0), 'tower_set_C': box((1,)), 'wetbulb_C': box((1,)), 'hour_of_day': box((1,), 0, 24)})
        self.action_space = spaces.Dict({
            'supply_C': box((n,), 20.0, 40.0), 'dp_psi': box((n,), 25.0, 38.0),
            'valves': box((n, 3), 0.0, 1.0), 'tower_offset_K': box((1,), *tower_range)})
        self.row = self.end = 0
        self.pairing = 0

    # ------------------------------------------------------------ data
    def _exogenous(self, pairing):
        if pairing not in self._exo:
            self._exo[pairing] = exogenous(self.trace, pairing)
        return self._exo[pairing]

    def _library(self, pairing):
        if pairing not in self._lib:
            path = states_path(self.trace, pairing)
            if not path.exists():
                raise FileNotFoundError(f'{path} is missing: run scripts/build_plant_states.py')
            with open(path, 'rb') as f:
                self._lib[pairing] = pickle.load(f)
        return self._lib[pairing]

    def start_hours(self, pairing=0):
        """Hours at which an episode can start (a saved state, a full episode of data, few gap-filling rows)."""
        lib, (_, _, valid) = self._library(pairing), self._exogenous(pairing)
        n = self.hours * STEPS_PER_HOUR
        return [h for h in lib['hours'] if h * STEPS_PER_HOUR + n <= len(valid)
                and (~valid[h * STEPS_PER_HOUR:h * STEPS_PER_HOUR + n]).mean() <= MAX_INVALID]

    def preview(self, n):
        """The next n steps' load (n, CDUs, 3) kW and wet-bulb (n,) °C (an oracle forecast; repeats the last row at the
        end of the data)."""
        load, wb, _ = self._exogenous(self.pairing)
        rows = np.minimum(np.arange(self.row, self.row + n), len(load) - 1)
        return load[rows].reshape(n, self.n_cdu, 3) / 1e3, wb[rows] - 273.15

    # ------------------------------------------------------------ plant
    def _observe(self):
        vals = np.array([v[0] for v in self.plant.get(self._names)])
        obs, i = {}, 0
        for k, (names, scale, offset) in self.outputs.items():
            obs[k] = (vals[i:i + len(names)] * scale + offset).reshape(self.shapes.get(k, (len(names),)))
            i += len(names)
        load, wb, _ = self._exogenous(self.pairing)
        last = max(self.row - 1, 0)                        # the load during the step just simulated
        obs['power_kW'] = load[last].reshape(self.n_cdu, 3) / 1e3
        obs['wetbulb_C'] = np.array([wb[last] - 273.15])
        obs['tower_set_C'] = np.array([self.plant.get(TOWER_IN)[0] - 273.15])
        obs['hour_of_day'] = np.array([(self.row * STEP_S / 3600) % 24])
        return obs

    def _advance(self, action):
        """Apply `action` and the current row's load and wet-bulb for one 15 s step. Returns the applied action."""
        a = {k: np.clip(np.asarray(action[k], np.float64).reshape(self.action_space[k].shape),
                        self.action_space[k].low, self.action_space[k].high) for k in self.action_space}
        load, wb, _ = self._exogenous(self.pairing)
        p = self.plant
        power_in, valve_in, supply_in, dp_in = self.inputs
        p.set(power_in, load[self.row])
        p.set(WETBULB_IN, wb[self.row])
        p.set(supply_in, a['supply_C'])
        p.set(dp_in, a['dp_psi'])
        p.set(valve_in, a['valves'].ravel())
        p.set(TOWER_IN, wb[self.row] + TOWER_DEFAULT_K + a['tower_offset_K'][0])
        p.do_step(step_size=STEP_S)
        self.row += 1
        return a

    # ------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        """options: 'pairing' and 'start_hour' (an hour in start_hours()); random when not given."""
        super().reset(seed=seed)
        options = options or {}
        self.pairing = options.get('pairing', int(self.np_random.choice(self.pairings)))
        start = options.get('start_hour')
        if start is None:
            start = int(self.np_random.choice(self.start_hours(self.pairing)))
        lib = self._library(self.pairing)
        self.plant.set_fmu_state(lib['states'][int(np.searchsorted(lib['hours'], start))])
        assert lib['hours'][np.searchsorted(lib['hours'], start)] == start, f'no saved state at hour {start}'
        self.row = start * STEPS_PER_HOUR
        self.end = self.row + self.hours * STEPS_PER_HOUR
        self.obs = self._observe()
        return self.obs, {'row': self.row, 'pairing': self.pairing, 'start_hour': start}

    def step(self, action):
        a = self._advance(action)
        self.obs = obs = self._observe()
        dt_h = STEP_S / 3600
        hottest = float(obs['blade_C'].max())
        pump, fan = float(obs['pump_kW'].sum()), float(obs['fan_kW'].sum())
        cost = max(0.0, hottest - self.limit_C) * dt_h
        energy = (pump + fan) * dt_h
        info = {'row': self.row, 'hottest_C': hottest, 'pump_kW': pump, 'fan_kW': fan, 'energy_kWh': energy,
                'cost': cost, 'action': a}
        return obs, -(energy + self.violation_weight * cost), False, self.row >= self.end, info


# ---------------------------------------------------------------- warm-state library
def build_states(trace, pairing, first_hour, last_hour):
    """Max-cooling run from the plant's hot start: WARM_HOURS (at least) of warm-up, then the plant state at the start
    of every hour in [first_hour, last_hour). Returns (hours, states)."""
    env = CoolingEnv(trace, pairings=[pairing])
    env.pairing = pairing
    env.plant.reset()
    first_hour = max(first_hour, WARM_HOURS)
    env.row = (first_hour - WARM_HOURS) * STEPS_PER_HOUR
    n_rows = len(env._exogenous(pairing)[0])
    last_hour = min(last_hour, n_rows // STEPS_PER_HOUR)
    obs = env._observe()
    hours, states = [], []
    while env.row < last_hour * STEPS_PER_HOUR:
        if env.row % STEPS_PER_HOUR == 0 and env.row >= first_hour * STEPS_PER_HOUR:
            hours.append(env.row // STEPS_PER_HOUR)
            states.append(env.plant.get_fmu_state())
        env._advance(rule_action(obs))
        obs = env._observe()
    return hours, states


# ---------------------------------------------------------------- LC-Opt's observation and action format
class LCOptAdapter:
    """Wraps a `policy(batch, env) -> {'top-level': (5, 2), 'valve-level': (5, 3), 'tower': index}` for CoolingEnv: builds
    LC-Opt's scaled observations and decodes the action (top-level [-1, 1] -> supply 20-40 °C, Δp 25-38 psi; tower
    index -> LC-Opt's ±0.2 K offsets)."""
    TOWER_OFFSETS = (-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20)
    FAN_REF_W = 0.55 * 149140

    def __init__(self, policy):
        self.policy = policy

    def reset(self):
        if hasattr(self.policy, 'reset'):
            self.policy.reset()

    def batch(self, obs):
        t_k, p_w = obs['blade_C'] + 273.15, obs['power_kW'] * 1e3
        cab = np.concatenate([2 * (t_k - 273.15) / 100 - 1, 2 * p_w / 0.34e6 - 1], axis=1)
        ct = np.r_[2 * obs['fan_kW'] * 1e3 / self.FAN_REF_W - 1, 2 * obs['tower_set_C'] / 100 - 1,
                   2 * (obs['wetbulb_C'] + 273.15 - 270.15) / 103 - 1]
        return {'CDUCAB': cab, 'CT': ct[None]}

    def __call__(self, obs, env=None):
        a = self.policy(self.batch(obs), self)
        top = np.clip(np.asarray(a['top-level'], np.float64), -1, 1)
        ct = int(np.asarray(a['tower']).ravel()[0])
        return {'supply_C': 20 + 10 * (top[:, 0] + 1), 'dp_psi': 25 + 6.5 * (top[:, 1] + 1),
                'valves': np.asarray(a['valve-level'], np.float64), 'tower_offset_K': np.array([self.TOWER_OFFSETS[ct]])}


# ---------------------------------------------------------------- electrical power of the whole site
RACKS_PER_CDU = 3                    # one of the 3 identical racks per CDU is simulated; pumps and fans are already full size
_CEP = 'simulator[1].centralEnergyPlant[1].'
FIXED_PUMPS = [_CEP + f'hotWaterLoop[1].pumpTrain[{i}].pump.W' for i in range(1, 5)] + \
              [_CEP + 'coolingTowerLoop[1].pumpTrain[1].pump.W']


def site_power(env, obs, info):
    """Electrical power (kW) of the step just simulated: IT load of all racks, CDU pumps, tower fans, and the facility and
    tower water pumps, which no controller here changes (the paper's cooling energy is CDU pumps + tower fans)."""
    p = {'it_kW': RACKS_PER_CDU * float(obs['power_kW'].sum()), 'cdu_pumps_kW': float(info['pump_kW']),
         'tower_fans_kW': float(info['fan_kW']),
         'fixed_pumps_kW': sum(float(v[0]) for v in env.plant.get(FIXED_PUMPS)) / 1e3}
    return {**p, 'total_kW': sum(p.values())}
