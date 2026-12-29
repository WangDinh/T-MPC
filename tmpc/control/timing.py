"""Timing imperfections for any CoolingEnv controller (the delay experiments of the paper): the plant is
unchanged, only what the controller sees and when its decisions reach the plant.

- obs: the controller sees the plant as it was `obs` seconds ago (stale telemetry). Its load forecaster sees the
  load history up to then too (the env passed to it is a view `obs` seconds in the past).
- cdu: the CDU decisions (supply, Δp, valves) reach the plant `cdu` seconds after they are made.
- tower: the tower offset reaches the plant `tower` seconds after it is made (a different delay from the CDUs': the
  case where the two subsystems act on different clocks).
Delays are in seconds, multiples of the 15 s step. Until a delayed decision arrives, the plant keeps the controller's
first decision (as if it had been running before the episode).
Name: delay:obs=60,cdu=0,tower=120/<controller name>, e.g. delay:obs=120/plantmpc:limit=38.5,w=200,preview=cdu90
"""
from collections import deque

from tmpc.envs.cooling_env import STEP_S

CDU_KEYS = ('supply_C', 'dp_psi', 'valves')


def _steps(seconds):
    n = float(seconds) / STEP_S
    assert n == int(n) and n >= 0, f'delays must be multiples of {STEP_S:.0f} s: {seconds}'
    return int(n)


class _Past:
    """The env as the controller would see it `lag` steps ago (row, trace, preview), for the load forecaster."""

    def __init__(self, env, lag):
        self._env, self._lag = env, lag

    def __getattr__(self, name):
        return getattr(self._env, name)

    @property
    def row(self):
        return max(self._env.row - self._lag, 0)


class Delayed:
    def __init__(self, policy, obs=0, cdu=0, tower=0):
        self.policy = policy
        self.d_obs, self.d_cdu, self.d_tower = _steps(obs), _steps(cdu), _steps(tower)
        self.reset()

    def reset(self):
        if hasattr(self.policy, 'reset'):
            self.policy.reset()
        self.obs_q, self.cdu_q, self.tower_q = deque(), deque(), deque()
        self.first = True

    def __call__(self, obs, env):
        self.obs_q.append(obs)
        while len(self.obs_q) > self.d_obs + 1:
            self.obs_q.popleft()
        seen = self.obs_q[0]                                    # oldest kept = d_obs steps ago (or the first obs)
        a = self.policy(seen, _Past(env, len(self.obs_q) - 1) if self.d_obs else env)
        if self.first:                                          # the plant starts on the first decision
            self.first = False
            self.cdu_q.extend([{k: a[k] for k in CDU_KEYS}] * self.d_cdu)
            self.tower_q.extend([a['tower_offset_K']] * self.d_tower)
        self.cdu_q.append({k: a[k] for k in CDU_KEYS})
        self.tower_q.append(a['tower_offset_K'])
        return {**self.cdu_q.popleft(), 'tower_offset_K': self.tower_q.popleft()}


def make_delayed(name, make):
    """'delay:obs=60,cdu=0,tower=120/<controller>' -> Delayed(make(<controller>), ...)."""
    head, _, inner = name.partition('/')
    spec = head.partition(':')[2]
    kw = {k: float(v) for k, v in (kv.split('=') for kv in spec.split(',') if kv)}
    return Delayed(make(inner), **kw)
