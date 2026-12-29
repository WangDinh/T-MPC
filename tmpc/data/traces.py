"""Load + weather traces: data/traces/<name>.npz with trace (n, 3 x CDUs + 1) at 15 s in real time [blade-group powers in W
(CDU 1 groups 1-3, CDU 2 groups 1-3, ...), then the outdoor wet-bulb in K], time (the load's own clock), valid (False
on rows that fill a gap in the source data) and the build config."""
import json

import numpy as np

from tmpc.paths import EXOGENOUS_DIR


def save_trace(out, name):
    """Save a build_trace output (all its arrays + config) as data/exogenous/<name>.npz."""
    EXOGENOUS_DIR.mkdir(parents=True, exist_ok=True)
    path = EXOGENOUS_DIR / f'{name}.npz'
    arrays = {k: v for k, v in out.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(path, config=json.dumps(out['config']), **arrays)
    return path


def load_trace(name):
    """Saved trace by name: dict with trace (n, 3 x CDUs + 1), time, valid (False where the source data had a gap), config, ..."""
    with np.load(EXOGENOUS_DIR / f'{name}.npz') as f:
        out = {k: f[k] for k in f.files if k != 'config'}
        out['config'] = json.loads(str(f['config']))
    return out
