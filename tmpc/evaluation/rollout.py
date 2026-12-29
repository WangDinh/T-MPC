"""One simulated episode of a controller, as a per-step table."""
import numpy as np
import pandas as pd


def run_env_episode(policy, trace, start_hour, hours=24, pairing=0):
    """One CoolingEnv episode (tmpc/envs/cooling_env.py) of `policy(obs, env) -> action dict` from the saved warm state
    at `start_hour`. Returns one row per step: hottest blade, pump / fan power, cost (K·h above the limit), the tower
    offset and the CDUs' mean pump Δp setpoint, and the set-point changes of the step (Δp: number of CDUs that moved and
    the summed |change|; tower: moved or not and |change|)."""
    from tmpc.envs.cooling_env import CoolingEnv
    env = CoolingEnv(trace, pairings=[pairing], hours=hours)
    if hasattr(policy, 'reset'):
        policy.reset()
    obs, _ = env.reset(options={'start_hour': start_hour, 'pairing': pairing})
    rows, done, last = [], False, None
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs, env))
        done = terminated or truncated
        a = info['action']
        dp, tw = a['dp_psi'], a['tower_offset_K'][0]
        moved = np.abs(dp - last[0]) if last is not None else np.zeros_like(dp)          # set-point changes
        tmoved = abs(tw - last[1]) if last is not None else 0.0
        last = (dp.copy(), tw)
        rows.append({'hottest_C': info['hottest_C'], 'pump_kW': info['pump_kW'], 'fan_kW': info['fan_kW'],
                     'cost_Kh': info['cost'], 'tower_offset_K': tw,
                     'dp_psi': dp.mean(), 'wetbulb_C': obs['wetbulb_C'][0],
                     'it_kW': obs['power_kW'].sum(), 'dp_moves': int((moved > 1e-9).sum()), 'dp_tv_psi': moved.sum(),
                     'tower_moves': int(tmoved > 1e-9), 'tower_tv_K': tmoved})
    return pd.DataFrame(rows)
