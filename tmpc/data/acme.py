"""Loader for AcmeTrace (Hu et al., "Characterization of Large Language Model Development in the Datacenter",
NSDI 2024; CC BY 4.0), at tmpc.paths.ACME_DIR. Two Shanghai AI Lab LLM-development clusters, Seren and Kalos, with
nodes of 8x A100-SXM-80GB + 2 Xeon CPUs. Workloads: pretraining, SFT, evaluation, debugging (no serving).

Used here: per-GPU power (DCGM POWER_USAGE, 15 s) from the HuggingFace release (Qinghao/AcmeTrace,
data/utilization/<cluster>/POWER_USAGE.csv), summed per node by scripts/prepare_acme.py into
data/utilization/<cluster>/node_gpu_W.parquet (and node_gpu_n.parquet, the number of GPUs that reported).
Seren: 249 nodes, 2023-05-16 - 08-18. Kalos: 293 nodes, 2023-08-15 - 08-31 (two long gaps: 6 h and 48 h).

DCGM covers the GPUs only. The 5-min IPMI server power (data/utilization/ipmi/) gives whole-node power
~ 1.1-1.4 kW + 1.10-1.18 x GPU power (R^2 ~0.6-0.66, two node types); NODE_BASE_W / NODE_GPU_FACTOR is that fit rounded.
"""
import ipaddress

import numpy as np
import pandas as pd

from tmpc.paths import ACME_DIR

UTIL_DIR = ACME_DIR / "data" / "utilization"
STEP = "15s"
GPUS_PER_NODE = 8
NODE_BASE_W, NODE_GPU_FACTOR = 1200.0, 1.15   # node W = base + factor * GPU W (IPMI fit, see module docstring)
MAX_MISSING = 0.2                             # drop nodes whose GPUs are silent in more than this share of samples


def node_gpu_power(cluster="seren"):
    """Raw per-node GPU power (W) and reporting-GPU counts, as stored: (W, N) DataFrames, timestamp x node IP."""
    w = pd.read_parquet(UTIL_DIR / cluster / "node_gpu_W.parquet")
    n = pd.read_parquet(UTIL_DIR / cluster / "node_gpu_n.parquet")
    return w, n.reindex(index=w.index, columns=w.columns)


def node_power(cluster="seren"):
    """Cleaned whole-node power (W) on a regular 15 s grid, nodes in IP order (neighbouring IPs tend to run the same
    job), plus a `valid` Series that is False where the cluster log had no sample (time gaps, filled by interpolation).

    Cleaning: a sample where only some GPUs reported is scaled up to 8 GPUs; a sample where none reported is NaN and
    filled by time interpolation; nodes silent in more than MAX_MISSING of samples are dropped."""
    w, n = node_gpu_power(cluster)
    w = w.where(n > 0) * (GPUS_PER_NODE / n.where(n > 0))
    w = w.loc[:, w.isna().mean() <= MAX_MISSING]
    w = w[sorted(w.columns, key=ipaddress.ip_address)]
    grid = pd.date_range(w.index[0], w.index[-1], freq=STEP)
    valid = pd.Series(grid.isin(w.index), index=grid)
    w = w.reindex(grid).interpolate(limit_direction="both")
    return NODE_BASE_W + NODE_GPU_FACTOR * w, valid
