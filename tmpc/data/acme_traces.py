"""Traces from measured LLM-development cluster power (AcmeTrace, tmpc/data/acme.py) and outdoor wet-bulb (NTU TDC 2.0,
tmpc/data/ntu_weather.py), at 15 s and in real time.

The cluster's nodes, in IP order, are cut into 3 blade groups per CDU of `nodes_per_group` consecutive nodes; a group's
power is the sum of its nodes' measured power. Neighbouring IPs tend to run the same job, so big jobs make real hot groups
and real load steps when they start or stop. No scheduler is simulated.

Splits (by Acme time): Seren train May 16 - Jul 15, val Jul 16 - 31, test Aug 1 - 18 2023; Kalos (Aug 15 - 31) is a
second cluster, used for testing only. The wet-bulb comes from the NTU months of the matching split (train Sep-Dec, val
Jan, test Feb), paired by position from the first day of those months.
"""
import numpy as np
import pandas as pd

from tmpc.data.acme import node_power
from tmpc.data.ntu_weather import load_outdoor, stull_wetbulb

N_GROUPS, STEP_S = 15, 15
WEATHER_SPLITS = {'train': ('2022-09-01', '2022-12-31'), 'val': ('2023-01-01', '2023-01-31'),
                  'test': ('2023-02-01', '2023-02-28')}

SPLITS = {   # (cluster, first day, last day, NTU weather split)
    'train': ('seren', '2023-05-16', '2023-07-15', 'train'),
    'val': ('seren', '2023-07-16', '2023-07-31', 'val'),
    'test': ('seren', '2023-08-01', '2023-08-18', 'test'),
    'kalos': ('kalos', '2023-08-15', '2023-08-31', 'test'),
}


def wetbulb_trace(time):
    """Outdoor wet-bulb (K) on the 15 s grid `time`: OATH1, filled from OATH2, then time-interpolated over gaps."""
    wb = []
    for sensor in ('OATH1', 'OATH2'):
        d = load_outdoor(sensor)
        wb.append(pd.Series(stull_wetbulb(d['temp_C'], d['rh_pct']), index=d.index).resample(f'{STEP_S}s').mean())
    s = wb[0].combine_first(wb[1]).reindex(time.union(wb[0].index)).interpolate('time').reindex(time)
    return s.to_numpy() + 273.15


def build_trace(split, nodes_per_group=8, first_node=0, n_groups=N_GROUPS):
    """One split's trace: dict with trace (n, n_groups + 1) float32, time (Acme timestamps), valid (n,), config.
    Uses nodes first_node .. first_node + n_groups * nodes_per_group - 1 in IP order. n_groups = 3 x CDUs (15: the
    FMU's 5 CDUs; 30 for the 10-CDU scaling traces, whose CDUs 1-5 are the 15-group trace's)."""
    cluster, start, end, weather = SPLITS[split]
    power, valid = node_power(cluster)
    rows = (power.index >= start) & (power.index < pd.Timestamp(end) + pd.Timedelta(days=1))
    power, valid = power[rows], valid[rows]
    n_nodes = n_groups * nodes_per_group
    if first_node + n_nodes > power.shape[1]:
        raise ValueError(f'{cluster} has {power.shape[1]} usable nodes, asked for {first_node} + {n_nodes}')
    nodes = power.iloc[:, first_node:first_node + n_nodes].to_numpy()
    groups = nodes.reshape(len(nodes), n_groups, nodes_per_group).sum(axis=2)
    weather_time = pd.date_range(WEATHER_SPLITS[weather][0], periods=len(groups), freq=f'{STEP_S}s')
    trace = np.column_stack([groups, wetbulb_trace(weather_time)]).astype(np.float32)
    config = dict(source='acme', split=split, cluster=cluster, nodes_per_group=nodes_per_group, first_node=first_node,
                  n_groups=n_groups)
    return dict(trace=trace, time=power.index.to_numpy(), valid=valid.to_numpy(), config=config)


def split_weather(split):
    """Wet-bulb (K) at 15 s over every NTU day of a weather split (train Sep-Dec, val Jan, test Feb), cached in
    data/traces/weather_<split>.npz. The acme traces use its first len(trace) rows (pairing 0); CoolingEnv pairs
    the training load with other offsets into it, so the unused days (Nov-Dec for training) are used too."""
    from tmpc.paths import EXOGENOUS_DIR
    path = EXOGENOUS_DIR / f'weather_{split}.npz'
    if not path.exists():
        first, last = WEATHER_SPLITS[split]
        time = pd.date_range(first, pd.Timestamp(last) + pd.Timedelta(days=1), freq=f'{STEP_S}s', inclusive='left')
        np.savez_compressed(path, wetbulb=wetbulb_trace(time).astype(np.float32), time=time.to_numpy())
    with np.load(path) as f:
        return f['wetbulb']
