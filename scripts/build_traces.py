"""Rebuild the load + weather traces into data/traces/ from the source datasets (README, "Data").

  acme_train / acme_val / acme_test   AcmeTrace Seren, 8 nodes per blade group
  ood_kalos                           AcmeTrace Kalos, the second cluster
  --cdus N      scaling traces: the same with 3N blade groups (<name>_c<N>), for a plant with N CDUs
  --climates    climate traces: <name>_<site> with the wet-bulb of each site in tmpc/data/climate.py (Open-Meteo, downloaded
                on first use); they only need the traces already in data/traces/
8 nodes per group is the largest scale at which max cooling keeps a warm, continuously running plant below 40 °C.
Usage: python scripts/build_traces.py [--cdus 10] [--splits val test kalos] [--climates]
"""
import argparse
import time

import numpy as np

import tmpc  # noqa: F401
from tmpc.data import acme_traces, traces

NODES_PER_GROUP = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cdus', type=int, default=5)
    ap.add_argument('--splits', nargs='*', default=['train', 'val', 'test', 'kalos'])
    ap.add_argument('--climates', action='store_true')
    a = ap.parse_args()
    t0 = time.time()

    def report(name, out):
        path = traces.save_trace(out, name)
        kw = out['trace'][:, :-1] / 1e3
        print(f'{path.name}: {len(kw)} steps, {kw.shape[1]} groups, group kW mean {kw.mean():.0f} p99 {np.percentile(kw, 99):.0f}, '
              f'wet-bulb {out["trace"][:, -1].mean() - 273.15:.1f} °C ({time.time() - t0:.0f} s)', flush=True)

    if a.climates:
        from tmpc.data.climate import SITES, climate_trace
        for site in SITES:
            for trace in ('acme_val', 'acme_test', 'ood_kalos'):
                report(f'{trace}_{site}', climate_trace(trace, site))
        return
    assert a.cdus % 5 == 0, 'the plant is scaled in steps of 5 CDUs'
    for split in a.splits:
        name = ('ood_kalos' if split == 'kalos' else f'acme_{split}') + (f'_c{a.cdus}' if a.cdus != 5 else '')
        report(name, acme_traces.build_trace(split, NODES_PER_GROUP, n_groups=3 * a.cdus))


if __name__ == '__main__':
    main()
