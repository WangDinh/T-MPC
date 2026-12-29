"""Conventional baselines for CoolingEnv, with the same decisions as T-MPC (one tower offset for the plant, one pump Δp per
CDU): PID with split range, bang-bang with hysteresis, and fixed settings. All keep the CDU supply at 20 °C and split the
valves by blade-group power. Each is a `policy(obs, env) -> action dict`.

The split range spends cooling in order of cost (step tests on the plant):
  v 0 -> 4:     tower offset +4 -> 0 K (raising the tower above its default saves ~6 kW of fan per K given up)
  v 4 -> 4.5:   pump Δp 25 -> 38 psi (~36 kW per K, only ~0.5 K available)
  v 4.5 -> 5.7: tower offset 0 -> -2 K (100+ kW per K)
Each segment is as wide as its effect on the blades in K, so the loop gain is about 1 K per unit everywhere.
"""
import numpy as np

STEP_S = 15.0
SEGMENTS = (4.0, 4.5, 5.7)


def _plant_action(obs, dp, tower):
    p = obs['power_kW'] + 1e-3
    return {'supply_C': np.full(len(p), 20.0), 'dp_psi': np.asarray(dp, float), 'valves': p / p.sum(1, keepdims=True),
            'tower_offset_K': np.array([tower])}


class PIDTowerPump:
    """PID for CoolingEnv with the plant MPC's decisions: one tower offset for the plant, one pump Δp per CDU.
    Each CDU runs a PID on its hottest blade that sets a cooling demand v_c (0-4: tower +4 -> 0 K,
    4-4.5: Δp 25 -> 38 psi, 4.5-5.7: tower 0 -> -2 K). Its pump follows its own demand; the shared tower follows the
    highest demand. Positional form with clamping anti-windup per CDU; derivative on the filtered measurement ;
    starts at v = 4.5 (max cooling, as the warm states were made). Supply 20 °C, valves by power.
    Name: pid_tp[:set=38.5,kp=2,ti=2700,td=0]."""

    def __init__(self, set=38.5, kp=2.0, ti=2700.0, td=0.0, n=5.0):
        self.set_C, self.kp, self.ti, self.td, self.n = set, kp, ti, td, n
        self.reset()

    def reset(self):
        self.i = None

    def __call__(self, obs, env=None):
        a, b, c = SEGMENTS
        y = obs['blade_C'].max(1)
        e = y - self.set_C
        if self.i is None:                       # bumpless start at v = b
            self.i, self.y1, self.d = b / self.kp - e, y, np.zeros(len(y))
        tf = self.td / self.n
        self.d = (tf * self.d + (y - self.y1)) / (tf + STEP_S) if self.td > 0 else self.d
        self.y1 = y
        i = self.i + STEP_S / self.ti * e
        v = self.kp * (e + i + self.td * self.d)
        frozen = ((v > c) & (e > 0)) | ((v < 0) & (e < 0))
        self.i = np.where(frozen, self.i, i)
        v = np.clip(self.kp * (e + self.i + self.td * self.d), 0, c)
        dp = 25.0 + 13.0 * np.clip((v - a) / (b - a), 0, 1)
        vt = v.max()
        tower = 4.0 - vt if vt <= a else (0.0 if vt <= b else -2.0 * (vt - b) / (c - b))
        return _plant_action(obs, dp, tower)


class BangBangTowerPump:
    """Bang-bang for CoolingEnv with the plant MPC's decisions: each CDU switches its pump between 38 psi (on) and
    25 psi (off) with hysteresis on its hottest blade (on at `on` °C, off at `off` °C); the shared tower is at -2 K
    (`tower_on`) while any CDU is on, +4 K (`tower_off`) otherwise. Starts on (max cooling). Supply 20 °C, valves by
    power. Name: bangbang_tp[:on=39,off=38,tower_on=-2,tower_off=4]."""

    def __init__(self, on=39.0, off=38.0, tower_on=-2.0, tower_off=4.0):
        assert off < on
        self.on_C, self.off_C, self.tower_on, self.tower_off = on, off, tower_on, tower_off
        self.reset()

    def reset(self):
        self.high = None

    def __call__(self, obs, env=None):
        t = obs['blade_C'].max(1)
        if self.high is None:
            self.high = np.ones(len(t), bool)
        self.high = np.where(t >= self.on_C, True, np.where(t <= self.off_C, False, self.high))
        return _plant_action(obs, np.where(self.high, 38.0, 25.0), self.tower_on if self.high.any() else self.tower_off)


class Fixed:
    """Fixed setting for CoolingEnv: pump Δp `dp` psi and tower offset `tower` K throughout, coldest supply, valves by
    power. fixed:dp=25,tower=4 is the minimum-energy setting (lowest pumps, tower raised so the fans stay mostly off).
    Name: fixed[:dp=25,tower=4]."""

    def __init__(self, dp=25.0, tower=4.0):
        self.dp, self.tower = dp, tower

    def __call__(self, obs, env=None):
        p = obs['power_kW'] + 1e-3
        n = len(p)
        return {'supply_C': np.full(n, 20.0), 'dp_psi': np.full(n, self.dp), 'valves': p / p.sum(1, keepdims=True),
                'tower_offset_K': np.array([self.tower])}
