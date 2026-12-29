"""Step the data center together with a battery model, 15 s at a time.

Replace SimpleBattery with your own model: it gets the site's load each step and returns the power drawn from the grid.
The site load does not depend on the battery here. To let the battery change the cooling (for example to shift it to hours
of cheap power), change the controller's action before env.step.
Usage: python examples/battery_cosim.py [--controller PID] [--trace acme_test] [--day 0] [--hours 6]
"""
import argparse

import pandas as pd

from tmpc.envs.cooling_env import CoolingEnv, eval_starts, site_power
from tmpc.evaluation.controllers import make_controller

DT_H = 15 / 3600


class SimpleBattery:
    """Peak shaving: discharges above `grid_limit_kW`, recharges below it. Placeholder numbers, no wear, no inverter."""

    def __init__(self, energy_kWh=200.0, power_kW=200.0, grid_limit_kW=1250.0, efficiency=0.95):
        self.energy_kWh, self.power_kW, self.limit, self.eta = energy_kWh, power_kW, grid_limit_kW, efficiency
        self.stored_kWh = energy_kWh / 2

    def step(self, load_kW, dt_h):
        """-> grid power (kW); positive battery power = discharge."""
        p = max(-self.power_kW, min(self.power_kW, load_kW - self.limit))
        if p > 0:
            p = min(p, self.stored_kWh * self.eta / dt_h)
            self.stored_kWh -= p / self.eta * dt_h
        else:
            p = -min(-p, (self.energy_kWh - self.stored_kWh) / self.eta / dt_h)
            self.stored_kWh -= p * self.eta * dt_h
        return load_kW - p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--controller', default='PID', help='a name in tmpc/evaluation/controllers.py, e.g. T-MPC or PID')
    ap.add_argument('--trace', default='acme_test')
    ap.add_argument('--day', type=int, default=0)
    ap.add_argument('--hours', type=int, default=6)
    a = ap.parse_args()
    env = CoolingEnv(a.trace, pairings=[0], hours=a.hours)
    controller, battery = make_controller(a.controller), SimpleBattery()
    if hasattr(controller, 'reset'):
        controller.reset()
    obs, _ = env.reset(options={'start_hour': eval_starts(a.trace)[a.day], 'pairing': 0})
    rows, done = [], False
    while not done:
        action = controller(obs, env)
        obs, _, terminated, truncated, info = env.step(action)
        power = site_power(env, obs, info)
        grid = battery.step(power['total_kW'], DT_H)
        rows.append({**power, 'grid_kW': grid, 'stored_kWh': battery.stored_kWh, 'hottest_C': info['hottest_C']})
        done = terminated or truncated
    df = pd.DataFrame(rows)
    print(df.describe().loc[['mean', 'min', 'max']].round(1).T.to_string())


if __name__ == '__main__':
    main()
