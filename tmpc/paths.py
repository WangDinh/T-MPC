"""Every file path, anchored to the repository root, so scripts work from any working directory."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = REPO_ROOT / "data"
EXOGENOUS_DIR = DATA_DIR / "traces"                 # load + wet-bulb traces (tmpc/data/traces.py)
PLANT_STATES_DIR = DATA_DIR / "plant_states"        # warm plant states for CoolingEnv resets
PLANT_ROLLOUTS_DIR = DATA_DIR / "plant_rollouts"    # training data of the plant models (not in the repo, rebuilt)

CHECKPOINTS_DIR = REPO_ROOT / "models"
PLANT_CHECKPOINTS_DIR = CHECKPOINTS_DIR / "plant"           # CDU and tower models
FORECAST_CHECKPOINTS_DIR = CHECKPOINTS_DIR / "forecast"     # CDU load forecasters
PPO_CHECKPOINTS_DIR = CHECKPOINTS_DIR / "ppo"               # <run>/seed<N>/best_agent_{CDUCAB,CT}.pth

RESULTS_DIR = REPO_ROOT / "results"
DAILY_DIR = RESULTS_DIR / "daily"                   # one row per controller and simulated day (scripts/evaluate.py)
FORECAST_RESULTS_DIR = RESULTS_DIR / "forecast"
PLANT_RESULTS_DIR = RESULTS_DIR / "plant_model"
PPO_RESULTS_DIR = RESULTS_DIR / "ppo"
FIGURES_DIR = REPO_ROOT / "figures"

FMU_PATH = REPO_ROOT / "simulators" / "LC_Frontier_5Cabinet_4_17_25.fmu"   # LC-Opt's reference simulator

# Source datasets, only needed to rebuild the traces (scripts/build_traces.py). Set the variables to use other folders.
SOURCE_DIR = DATA_DIR / "source"
ACME_DIR = Path(os.environ.get("ACME_DIR", SOURCE_DIR / "AcmeTrace"))
NTU_DIR = Path(os.environ.get("NTU_DIR", SOURCE_DIR / "TDC2.0 Dataset"))
WEATHER_DIR = Path(os.environ.get("WEATHER_DIR", SOURCE_DIR / "open_meteo"))
