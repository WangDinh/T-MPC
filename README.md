# T-MPC: thermal model predictive control for liquid-cooled data centers

Code, data and results of the paper *Thermal MPC for Energy-Efficient Data Center Cooling under Dynamic AI Workloads*.

T-MPC sets the cooling tower temperature and the pump pressure of every coolant distribution unit (CDU) once a minute. It
forecasts each CDU's IT load for the next 60 minutes, predicts the temperatures with small learned models of the plant, and
picks the cheapest settings that keep the hottest blade below its limit. The median forecast (P50) is used for the energy
and the high one (P90) for the temperature check.

![Plant and controller](figures/overview.png)

Results at the settings chosen on the training days (cooling energy = CDU pumps + tower fans; the limit is 40 °C):

| Controller | Seren, 16 test days: kWh/day | min/day at or above 40 °C | Kalos, 11 days: kWh/day | min/day at or above 40 °C |
|---|---|---|---|---|
| **T-MPC** | 620 | 0.33 | 654 | 0 |
| PID | 651 | 1.31 | 652 | 0 |
| Classical MPC (linear models) | 716 | 0.31 | 778 | 0 |
| Bang-bang | 900 | 2.05 | 1120 | 0.02 |
| PPO (LC-Opt) | 929 | 5.34 | 936 | 0 |

## Install

```bash
conda env create -f environment.yml && conda activate tmpc
```

or, without the reference simulator, in any Python ≥ 3.10 environment: `pip install -e .`

A GPU is not needed. One simulated day takes about 4 minutes for T-MPC and 1 minute for PID on one CPU core.

## Quick start

```bash
python scripts/evaluate.py --controllers T-MPC PID --traces acme_test --days 1 --workers 2 --out my_run.csv
```

runs the first test day with both controllers and writes one row per controller and day to `results/daily/my_run.csv`.
The names of all controllers and their options are in `tmpc/evaluation/controllers.py`. In Python:

```python
from tmpc.envs.cooling_env import CoolingEnv, eval_starts
from tmpc.evaluation.controllers import make_controller

env, controller = CoolingEnv('acme_test'), make_controller('T-MPC')
controller.reset()
obs, _ = env.reset(options={'start_hour': eval_starts('acme_test')[0]})
done = False
while not done:                                   # 24 h in steps of 15 s
    obs, reward, terminated, truncated, info = env.step(controller(obs, env))
    done = terminated or truncated
```

## Electrical power for battery (BESS) studies

`examples/power/` has the site's electrical power at 15 s for the 27 test days, with T-MPC and with PID
(`<controller>_<trace>.csv.gz`; read with `pandas.read_csv`):

| Column | Meaning |
|---|---|
| `time` | Clock of the measured IT load (2023, local time of the cluster) |
| `start_hour` | Hour of the trace at which this simulated day starts; use it to separate the days |
| `it_kW` | IT power of all 15 racks (about 1 MW on average) |
| `cdu_pumps_kW`, `tower_fans_kW` | Cooling power that the controller changes |
| `fixed_pumps_kW` | Facility and tower water pumps, about 46.5 kW, the same for every controller |
| `total_kW` | Sum of the four |
| `hottest_C`, `wetbulb_C` | Hottest blade temperature, outdoor wet-bulb temperature (°C) |
| `tower_offset_K`, `pump_dp_psi` | The controller's settings (pump pressure: mean of the 5 CDUs) |

Before using it:
- Each day is a separate 24 h simulation that starts from the same kind of warm plant, so the cooling power can jump where
  one day ends and the next begins. The IT load is the measured one, but days with too many missing measurements are left out.
- Losses of power supplies outside the servers, UPS and transformers, and lighting are not included.
- Load and weather were recorded in different places and months (Shanghai, August; Singapore, February). Their hours of the
  day match for Seren (`acme_test`), not for Kalos (`ood_kalos`), whose recording starts at 15:30.

`python examples/export_power.py` rebuilds these files. `python examples/battery_cosim.py` steps the data center together with
a battery, 15 s at a time; replace its `SimpleBattery` class with your own model.

## Reproduce the paper

The daily results behind every figure and table are in `results/`. These commands only read them:

```bash
python scripts/paper_figures.py            # result figures (figures/*.pdf) and every table, printed
python scripts/forecast_figures.py         # load forecaster: accuracy and examples
python scripts/matched_safety.py           # value of the forecast at equal safety
python scripts/delay_test.py && python scripts/delay_figure.py     # late measurements and actions
python scripts/paper_overview.py && python scripts/paper_learned_models.py     # diagrams (need rsvg-convert)
```

To simulate again, run `scripts/evaluate.py` with the controller names found in the result files, for example
`--traces acme_val acme_test ood_kalos` for `*_unseen.csv`. Other checks: `scripts/fmu_check.py` (T-MPC and PID on LC-Opt's
original simulator), `scripts/scaling_timing.py` (computing time for 5 to 100 CDUs), `scripts/selection_blocks_ref.py`.

To rebuild from the source data (set `ACME_DIR`, `NTU_DIR`, `WEATHER_DIR` or use the folders in `tmpc/paths.py`):

```bash
python scripts/prepare_acme.py             # download AcmeTrace GPU power (6.7 GB) and sum it per node
python scripts/build_traces.py             # load + weather traces; --cdus 10 and --climates for those two studies
python scripts/build_plant_states.py       # warm plant states; acme_train is needed for all training below
python scripts/collect_plant_rollouts.py   # simulated training data of the plant models
python scripts/train_plant_model.py        # --seed 1..4, or --linear for the classical MPC
python scripts/train_load_forecast.py quantile     # --seed 1, 2; compare, sweep, multiquantile
python scripts/train_ppo.py --help         # LC-Opt's PPO, about 11 h per run
```

Not in the repository because of their size, all rebuilt by the commands above: the 10-CDU and climate traces, the warm states
of the training trace, the training data of the plant models, the two extra forecaster seeds and the multi-quantile forecaster.

## Contents

| Folder | |
|---|---|
| `tmpc/plant/` | Physics-based plant model in Python: racks, CDUs, facility loop, cooling tower |
| `tmpc/envs/` | `CoolingEnv`, a Gymnasium environment with 24 h episodes from a warm plant |
| `tmpc/control/` | `plant_mpc.py` (T-MPC and the classical MPC), `classic.py` (PID, bang-bang, fixed settings), `timing.py` (delays) |
| `tmpc/forecasting/`, `tmpc/models/`, `tmpc/training/` | Load forecasters, plant models, PPO training |
| `data/traces/` | IT load and wet-bulb at 15 s: `acme_train`, `acme_val`, `acme_test` (Seren cluster), `ood_kalos` (Kalos cluster) |
| `data/plant_states/`, `models/`, `results/` | Warm plant states, trained weights, daily results |
| `simulators/` | LC-Opt's reference simulator (FMU) |

## Data and credits

| Source | Used for | Terms |
|---|---|---|
| [LC-Opt / sustain-lc](https://github.com/HewlettPackard/sustain-lc) (Naug et al., NeurIPS 2025 Datasets and Benchmarks) | Reference simulator, whose equations `tmpc/plant/` re-implements; PPO baseline (`tmpc/algorithms/`, `tmpc/models/*actor_critic.py`) | MIT, © Hewlett Packard Enterprise |
| [AcmeTrace](https://github.com/InternLM/AcmeTrace) (Hu et al., NSDI 2024) | IT load in `data/traces/`: GPU power summed per node, plus a fit for the rest of the node | CC BY 4.0 |
| [NTU TDC 2.0](https://doi.org/10.21979/N9/BLBQ2T) (Nanyang Technological University) | Outdoor wet-bulb in `data/traces/`, computed from temperature and humidity | **CC BY-NC 4.0: non-commercial use only** |
| [Open-Meteo](https://open-meteo.com) | Weather of the climate study (downloaded by the script) | CC BY 4.0 |

The code is under the MIT license (`LICENSE`). The non-commercial terms of the NTU weather also apply to what is made from it
here: the traces, the warm states and the power files in `examples/power/`.
