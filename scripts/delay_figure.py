"""Delay figure: energy and time at or above 40 °C vs delay, from results/daily/delay_test/summary.csv
(scripts/delay_test.py). Writes figures/delay.pdf.
Usage: python scripts/delay_figure.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

import tmpc  # noqa: F401
from tmpc.paths import DAILY_DIR, FIGURES_DIR

DIR = DAILY_DIR / 'delay_test'
MPC, PID, TEAL, VIOLET = '#0F4D92', '#B64342', '#42949E', '#9A4D8E'
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': False, 'pdf.fonttype': 42, 'font.family': ['Liberation Sans', 'DejaVu Sans'],
                     'axes.linewidth': 1.0, 'legend.frameon': False, 'lines.linewidth': 1.6, 'lines.markersize': 4.5})


def main():
    s = pd.read_csv(DIR / 'summary.csv')
    s['aware'] = s.aware.fillna('')
    p = s[(s.aware == '') & (s.tower_every_min == 1)]
    z = lambda c: p[(p.controller == c) & (p[['obs_s', 'cdu_s', 'tower_s']].sum(1) == 0)]
    lines = [  # (label, rows incl. the zero-delay point, delay column, colour, style)
        ('T-MPC: measurements late', 'MPC', (p.cdu_s == 0) & (p.tower_s == 0), 'obs_s', MPC, '-'),
        ('T-MPC: CDU + tower actions late', 'MPC', (p.obs_s == 0) & (p.cdu_s == p.tower_s), 'cdu_s', '#3775BA', '--'),
        ('T-MPC: tower actions late only', 'MPC', (p.obs_s == 0) & (p.cdu_s == 0), 'tower_s', TEAL, '-'),
        ('PID: measurements late', 'PID', (p.cdu_s == 0) & (p.tower_s == 0), 'obs_s', PID, '-'),
        ('PPO: measurements late', 'PPO', (p.cdu_s == 0) & (p.tower_s == 0), 'obs_s', VIOLET, '-'),
    ]
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for label, c, m, col, color, ls in lines:
        d = pd.concat([z(c), p[(p.controller == c) & m]]).drop_duplicates().sort_values(col)
        x = d[col] / 60
        for a, y, lo, hi in ((ax[0], 'energy %', 'energy lo', 'energy hi'), (ax[1], 'min diff', 'min lo', 'min hi')):
            a.errorbar(x, d[y], yerr=[d[y] - d[lo], d[hi] - d[y]], color=color, ls=ls, marker='o', capsize=2,
                       label=label)
    for a, name in ((ax[0], 'Energy change (%)'), (ax[1], 'Extra time at or above 40 °C (min/day)')):
        a.axhline(0, color='k', lw=0.6)
        a.set_xlabel('Delay (min)')
        a.set_ylabel(name)
        a.set_xticks([0, 1, 2, 5])
    ax[1].legend(loc='upper left', bbox_to_anchor=(0, 1.04))
    ax[0].set_title('(a) Cooling energy vs delay', loc='left')
    ax[1].set_title('(b) Time at or above 40 °C vs delay', loc='left')
    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / 'delay.pdf')
    print('-> figures/delay.pdf')


if __name__ == '__main__':
    main()
