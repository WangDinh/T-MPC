"""T-MPC: a hierarchical MPC on the split plant model (tmpc/training/plant_model.py), for CoolingEnv: one
tower controller + one controller per CDU (the same CDU model for all), so nothing grows with the number of CDUs except the
batch. Every minute:

1. Tower controller: for each tower offset in TOWER_LEVELS, the tower model predicts the facility supply temperature
   and the fan power over the horizon, from the total heat (sum of the load forecast + pump power held) and the
   wet-bulb (held). It sends the candidate facility-supply trajectories to the CDUs.
2. CDU controllers (in parallel): for each trajectory, each CDU tries every Δp level in DP_LEVELS with its own model
   and load forecast, and answers with its best cost (mean pump power + `w` kW per K of its hottest blade above
   `limit`, averaged over the horizon) and the Δp that gives it.
3. The tower controller picks the offset with the lowest fan power + sum of the CDUs' answers; each CDU applies its
   answer for that offset.
Correction from measurements: each blade's prediction error at each horizon step, smoothed (alpha), is added to later
predictions. Fallback: a blade >= `fallback` sets its CDU's Δp to the maximum and caps the tower offset at 0. Valves
follow each group's power every step; the CDU supply setpoint is 20 °C. Defaults `limit=38.5, w=200`: picked on
acme_val with preview=cdu90 (results/daily/tune_plantmpc_val.csv: the cheapest setting not less safe than PID).
Load preview: 'hold', 'oracle' (env.preview) or 'cdu[@<model>_L<minutes>]' (the CDU load
forecaster, tmpc/forecasting/online.py, split over each CDU's 3 groups by their current shares) or
'cdu90[@<model>_q_L<minutes>]' (a quantile forecaster: its P50 for the energy and the tower's heat, and each CDU also
checks its blades at its P90 load; the cost uses the hotter of the two runs: the best forecast setting).
Any number of CDUs (CoolingEnv on a *_c<N> trace): the CDU model is shared, so only
the batch grows; the facility is sized to N (k = N / 5 copies of the 5-CDU facility, tmpc/plant/plant.py), so the tower
model, trained at 5 CDUs, sees the total heat, total facility flow and fan power divided by k and its fan power is
multiplied back.
Analysis options: q=<level in %> with preview=cdu90@cnn1d_mq_L60 picks the quantile of the temperature check
(50 ... 99); err=<%> with preview=oracle scales the true future load (a biased forecast).
Timing (tmpc/control/timing.py): tower_every=<minutes> lets the tower pick its offset only every that many
minutes; the CDUs still choose their Δp every minute, given the committed offset. Delay-aware: delay=<min> (tower_delay=
<min>, default the same) is the known dead time from the observed state to a decision reaching the CDUs (tower):
measurement + action delay. The plan keeps the decisions already sent (in flight) for those first minutes, scores only
the minutes the choice can change, and pairs the history with the actions the plant ran; margin=<K/min> lowers the
planning limit by margin x delay.
Name for make_env_policy: plantmpc[@s<seed>][:limit=38.5,w=200,fallback=39.5,preview=hold,horizon=60,tower_every=1]
"""
import numpy as np
import torch

from tmpc.data.plant_rollouts import STEPS_PER_MIN, columns, input_vector, state_vector
from tmpc.training.plant_model import N_CDU as N_FMU, _cdu_action_cols, _cdu_state_cols, load_plant_model
from tmpc.utils import device

TOWER_LEVELS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
DP_LEVELS = (25.0, 28.0, 31.0, 34.5, 38.0)
OPTIONS = {'limit': float, 'w': float, 'fallback': float, 'preview': str, 'horizon': int, 'alpha': float, 'correct': int,
           'q': float, 'err': float, 'tower_every': int, 'delay': int, 'tower_delay': int, 'margin': float}


class PlantMPC:
    def __init__(self, cdu_path, tower_path, limit=38.5, w=200.0, fallback=39.5, preview='hold', horizon=None,
                 alpha=0.2, correct=1, q=None, err=0.0, tower_every=1, delay=0, tower_delay=None, margin=0.0):
        self.cdu, cfg = load_plant_model(cdu_path)
        self.tower, _ = load_plant_model(tower_path)
        self.K, self.H = cfg['K'], min(horizon or cfg['H'], cfg['H'])
        self.limit, self.w, self.fallback, self.preview, self.alpha, self.correct = limit, w, fallback, preview, alpha, correct
        self.tower_every = tower_every           # minutes between tower decisions (delay test); CDUs: every minute
        # delay-aware (delay test): known dead time in minutes from the observed state to a decision reaching the plant
        # (measurement + action delay), CDUs and tower; margin: K of planning limit per minute of CDU dead time
        self.dc, self.dt = delay, delay if tower_delay is None else tower_delay
        self.limit = limit - margin * delay
        self.q, self.err = q, err                # q: quantile level (%) of the temperature check; err: % error added
        self.forecaster = None                   # to the true future load (preview=oracle only)
        if preview.startswith('cdu'):
            from tmpc.forecasting.online import OnlineForecaster
            default = ['cnn1d_q_L60'] if preview.startswith('cdu90') else []
            self.forecaster = OnlineForecaster(*(preview.split('@')[1:] or default))
        self.reset()

    def reset(self):
        self.hist, self.k, self.action = [], 0, None
        self.n = None                                              # number of CDUs, set from the first observation
        self.tower_i, self.minute = None, 0                        # committed tower offset index, minutes planned
        self.past = []
        self.sent = []                                             # decisions sent: (dp (N,), tower offset)

    def _setup(self, n):
        """Column indices for n CDUs and the facility scale (n / 5)."""
        state, inputs = columns(n)
        S, I = {c: i for i, c in enumerate(state)}, {c: i for i, c in enumerate(inputs)}
        self.n, self.S, self.I, self.scale = n, S, I, n / N_FMU
        self.LOADS = [S[f'power_kW_{c}{k}'] for c in range(n) for k in range(3)]
        self.PUMPS = [S[f'pump_kW_{c}'] for c in range(n)]
        self.FLOWS = [S[f'facility_flow_{c}'] for c in range(n)]
        self.bias = np.zeros((self.H, 3 * n))

    # ------------------------------------------------------------ inputs
    def _exogenous(self, obs, env):
        """-> load (H, 3N) kW per blade group, wet-bulb (H,) °C over the horizon, pessimistic load (H, 3N) or None."""
        H, wb, G = self.H, np.full(self.H, obs['wetbulb_C'][0]), 3 * self.n
        p = obs['power_kW'] + 1e-3
        if self.preview == 'hold':
            return np.repeat(obs['power_kW'].reshape(1, G), H, 0), wb, None
        if self.forecaster is not None:
            split = lambda cdu: (cdu[:H, :, None] * (p / p.sum(1, keepdims=True))[None]).reshape(H, G)
            qs = self.forecaster.quantiles(env)
            hi = qs[1]
            if self.q is not None:               # multi-quantile forecaster: the level used for the temperature check
                levels = [round(100 * x) for x in self.forecaster.model.QUANTILES]
                hi = qs[levels.index(round(self.q))]
            return split(qs[0]), wb, (split(hi) if self.preview.startswith('cdu90') else None)
        load, w = env.preview(H * STEPS_PER_MIN)
        load = load.reshape(H, STEPS_PER_MIN, G).mean(1) * (1 + self.err / 100)
        return load, w.reshape(H, STEPS_PER_MIN).mean(1), None

    def _windows(self):
        """Encoder windows from the last K minutes: CDU (N, K, 16), tower (1, K, 9) in per-5-CDU units."""
        S, I, k = self.S, self.I, self.scale
        st = np.array([h[0] for h in self.hist])                   # (K, state columns)
        pv = np.array([h[1] for h in self.hist])                   # (K, input columns) previous minute's action (+ load)
        cdu = np.stack([np.concatenate([st[:, _cdu_state_cols(c, S)], pv[:, _cdu_action_cols(c, I)]], 1)
                        for c in range(self.n)])
        heat = st[:, self.LOADS].sum(1) + st[:, self.PUMPS].sum(1)
        tower = np.concatenate([st[:, [S['fan_kW']]] / k, st[:, [S['tower_leaving_C'], S['facility_supply_C'],
                                S['facility_return_C'], S['tower_set_C'], S['wetbulb_C']]], heat[:, None] / k,
                                st[:, self.FLOWS].sum(1)[:, None] / k, pv[:, [I['a_tower_offset_K']]]], 1)
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
        return t(cdu), t(tower[None])

    # ------------------------------------------------------------ planning
    @torch.no_grad()
    def _plan(self, obs, env):
        H, s, S, N, k = self.H, self.state, self.S, self.n, self.scale
        G = 3 * N
        load, wb, pess = self._exogenous(obs, env)
        cw, tw = self._windows()
        nT, nD = len(TOWER_LEVELS), len(DP_LEVELS)
        # 1. tower: facility supply + fan per offset (tower model in per-5-CDU units)
        heat = load.sum(1) + s[self.PUMPS].sum()
        fut = np.stack([np.c_[np.full(H, o), wb, heat / k, np.full(H, s[self.FLOWS].sum() / k)] for o in TOWER_LEVELS])
        dc, dt = self.dc, self.dt                    # in flight: the first dc / dt minutes run decisions already sent
        if dt:
            fut[:, :dt, 0] = [self._sent(dt - j)[1] for j in range(dt)]
        pt = self.tower.predict(tw.expand(nT, -1, -1), torch.as_tensor(fut, dtype=torch.float32, device=device)).cpu().numpy()
        fs_now = s[S['facility_supply_C']]
        fs = np.concatenate([np.full((nT, 1), fs_now), fs_now + pt[:, :-1, 0]], 1)           # (T, H) start of each minute
        fan = s[S['fan_kW']] + k * pt[:, :, 1]                                              # (T, H)
        fan = fan[:, dt:]                                                                   # what the choice can change
        # 2. CDUs: every (CDU, offset, Δp) in one batch
        p = obs['power_kW'] + 1e-3
        valves = p / p.sum(1, keepdims=True)
        dec = np.zeros((N, nT, nD, H, 9), np.float32)
        dec[..., 0] = 20.0
        dec[..., 1] = np.array(DP_LEVELS)[None, None, :, None]
        dec[..., 2:5] = valves[:, None, None, None, :]
        dec[..., 8] = fs[None, :, None]
        if dc:
            dec[..., :dc, 1] = np.stack([self._sent(dc - j)[0] for j in range(dc)], 1)[:, None, None]
        win = cw[:, None, None].expand(-1, nT, nD, -1, -1).reshape(-1, self.K, cw.shape[-1])
        bias = self.bias.reshape(H, N, 3).transpose(1, 0, 2)[:, None, None] if self.correct else 0

        def run(l):                                                                        # CDU model at load l (H, 3N)
            dec[..., 5:8] = l.reshape(H, N, 3).transpose(1, 0, 2)[:, None, None]
            pc = self.cdu.predict(win, torch.as_tensor(dec.reshape(-1, H, 9), device=device)).cpu().numpy()
            return pc.reshape(N, nT, nD, H, -1)
        pc = run(load)
        blades = s[:G].reshape(N, 1, 1, 1, 3) + pc[..., :3] + bias                         # (C, T, D, H, 3)
        if pess is not None:                                                               # blades at the P90 load
            blades = np.maximum(blades, s[:G].reshape(N, 1, 1, 1, 3) + run(pess)[..., :3] + bias)
        pump = s[self.PUMPS].reshape(N, 1, 1, 1) + pc[..., 3]                              # (C, T, D, H)
        cost = (pump[..., dc:].mean(-1)                                                     # (C, T, D)
                + self.w * np.maximum(blades[..., dc:, :].max(-1) - self.limit, 0).mean(-1))
        best_d = cost.argmin(2)                                                            # (C, T) each CDU's answer
        answer = cost.min(2)
        # 3. tower picks the offset (every tower_every minutes; in between the CDUs plan against the committed one)
        if self.tower_i is None or self.minute % self.tower_every == 0:
            self.tower_i = int(np.argmin(fan.mean(1) + answer.sum(0)))
        i = self.tower_i
        self.minute += 1
        d = best_d[:, i]
        change = pc[np.arange(N), i, d, :, :3]                                             # (C, H, 3)
        self.past.append((s[:G].copy(), change.transpose(1, 0, 2).reshape(H, G)))
        self.past = self.past[-H:]
        return {'supply_C': np.full(N, 20.0), 'dp_psi': np.array(DP_LEVELS)[d], 'valves': valves,
                'tower_offset_K': np.array([TOWER_LEVELS[i]])}

    def _sent(self, back):
        """The decision sent `back` minutes ago (1 = last minute's); before the first one, the warm-up's (38 psi, 0 K)."""
        return self.sent[-back] if back <= len(self.sent) else (np.full(self.n, 38.0), 0.0)

    def _update_bias(self):
        now = self.state[:3 * self.n]
        for tau, (then, change) in enumerate(reversed(self.past), start=1):
            if tau > self.H:
                break
            self.bias[tau - 1] = (1 - self.alpha) * self.bias[tau - 1] + self.alpha * (now - (then + change[tau - 1]))

    # ------------------------------------------------------------ policy
    def __call__(self, obs, env):
        if self.n is None:
            self._setup(len(obs['blade_C']))
        if self.k % STEPS_PER_MIN == 0:
            s = state_vector(obs)
            p = obs['power_kW'] + 1e-3
            prev = (input_vector(self.action, obs['power_kW'], obs['wetbulb_C'][0]) if self.action is not None else
                    input_vector({'supply_C': np.full(self.n, 20.0), 'dp_psi': np.full(self.n, 38.0),
                                  'valves': p / p.sum(1, keepdims=True), 'tower_offset_K': np.array([0.0])},
                                 obs['power_kW'], obs['wetbulb_C'][0]))
            if self.dc or self.dt:                   # the action the plant ran in the observed minute
                dp, off = self._sent(1 + self.dc)[0], self._sent(1 + self.dt)[1]
                prev = input_vector({'supply_C': np.full(self.n, 20.0), 'dp_psi': dp, 'valves': p / p.sum(1, keepdims=True),
                                     'tower_offset_K': np.array([off])}, obs['power_kW'], obs['wetbulb_C'][0])
            self.hist = (self.hist or [(s, prev)] * self.K)[1:] + [(s, prev)]
            self.state = s
            if self.past:
                self._update_bias()
            self.action = self._plan(obs, env)
            hot = obs['blade_C'].max(1)
            if hot.max() >= self.fallback:
                self.action = {**self.action, 'dp_psi': np.where(hot >= self.fallback - 0.5, 38.0, self.action['dp_psi']),
                               'tower_offset_K': np.minimum(self.action['tower_offset_K'], 0.0)}
            self.sent = (self.sent + [(self.action['dp_psi'].copy(), float(self.action['tower_offset_K'][0]))])[-self.H:]
        self.k += 1
        p = obs['power_kW'] + 1e-3
        return {**self.action, 'valves': p / p.sum(1, keepdims=True)}


def make_plant_mpc(name):
    """'plantmpc', 'plantmpc:limit=38.5,w=200,preview=cdu90'; 'plantmpc@s1:...' uses the plant model of seed 1
    ({cdu,tower}_model_s1.pt, scripts/train_plant_model.py --seed 1)."""
    from tmpc.paths import PLANT_CHECKPOINTS_DIR
    torch.set_num_threads(1)
    head, _, spec = name.partition(':')
    sfx = '_' + head.split('@')[1] if '@' in head else ''
    kw = {k: OPTIONS[k](v) for k, v in (kv.split('=', 1) for kv in spec.split(',') if kv)}
    return PlantMPC(PLANT_CHECKPOINTS_DIR / f'cdu_model{sfx}.pt', PLANT_CHECKPOINTS_DIR / f'tower_model{sfx}.pt', **kw)
