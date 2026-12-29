"""Figures and numbers of the paper, from the result files of scripts/evaluate.py
(results/daily/*.csv). Reads results only. Writes figures/*.pdf and prints the numbers quoted in the text.
Usage: python scripts/paper_figures.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tmpc  # noqa: F401
from tmpc.paths import DAILY_DIR, FIGURES_DIR, FORECAST_RESULTS_DIR, PPO_RESULTS_DIR, REPO_ROOT

EVAL = DAILY_DIR
OUT = FIGURES_DIR
MPC = 'plantmpc:limit={},w=200,preview=cdu90'
HEAD = (MPC.format(38.5), 'pid_tp:set=38,kp=4')
MAXC, MINE = 'fixed:dp=38,tower=-2', 'fixed:dp=25,tower=4'   # bounds: least time above 40 °C, least energy
# PPO (tmpc/training/ppo.py), 3 seeds per variant. The paper's PPO is LC-Opt's own setup (its reward
# reward_shaping_v2, action set and gamma 0.8); the others are fairness variants (appendix). Per variant, the seed whose
# selected checkpoint scored best on the training days (eval_key: no seed meets the violation tolerance, so the least
# violation), as every other setting.
PPO_RUNS = {'LC-Opt': 'mlp_lcopt-cooling_env-lcopt-trainsel', 'Energy reward': 'mlp-cooling_env-energy-trainsel',
            'Tower + pump only': 'mlp_tp-cooling_env-energy-trainsel'}
PPO_CHOSEN = {'LC-Opt': PPO_RUNS['LC-Opt'] + '/seed1', 'Energy reward': PPO_RUNS['Energy reward'] + '/seed3',
              'Tower + pump only': PPO_RUNS['Tower + pump only'] + '/seed2'}
PPO = PPO_CHOSEN['LC-Opt']
# Primary results: the 16 test days (used for nothing) and Kalos. The validation days were used for the learned
# models' early stopping and the forecaster's lookback, so they are reported separately (REPORT), never as primary.
UNSEEN = {'Test': ['acme_test'], 'Kalos': ['ood_kalos']}
REPORT = {'Test': ['acme_test'], 'Val': ['acme_val'], 'Kalos': ['ood_kalos']}
BLOCK = 3                                                      # days per bootstrap block (neighbouring-day correlation)
# one fixed colour per controller family (figures4papers roles: blues = the plant MPC, reds = baselines, violet/teal
# = the rest; colour follows the entity, never its rank)
COL = {'mpc': '#0F4D92', 'linear': '#9A4D8E', 'pid': '#B64342', 'bang': '#E9A6A1', 'grey': '#767676', 'oracle': '#3775BA',
       'teal': '#42949E'}

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': False, 'pdf.fonttype': 42, 'font.family': ['Liberation Sans', 'DejaVu Sans'],
                     'axes.linewidth': 1.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
                     'legend.frameon': False, 'lines.linewidth': 1.8, 'lines.markersize': 5})


def load(*names):
    d = pd.concat([pd.read_csv(EVAL / n) for n in names], ignore_index=True)
    d['min40'] = d.pct_time_ge40 * 14.4                       # % of the day -> min/day
    return d


def mean_by(d, traces):
    s = d[d.trace.isin(traces)]
    return s.groupby('controller').agg(kWh=('total_kWh', 'mean'), min40=('min40', 'mean'),
                                       pump=('pump_kWh', 'mean'), fan=('fan_kWh', 'mean'),
                                       days40=('hottest_max_C', lambda x: int((x >= 40).sum())),
                                       peak=('hottest_max_C', 'max'), days=('total_kWh', 'size'))


def block_idx(tr, n_boot, rng):
    """Moving-block bootstrap row indices (n_boot, n): blocks of BLOCK consecutive days, never across traces."""
    out = []
    for t in pd.unique(tr):
        pos = np.flatnonzero(tr == t)
        n, nb = len(pos), int(np.ceil(len(pos) / BLOCK))
        st = rng.integers(0, n - BLOCK + 1, (n_boot, nb))
        out.append(pos[(st[..., None] + np.arange(BLOCK)).reshape(n_boot, -1)[:, :n]])
    return np.concatenate(out, axis=1)


def paired(d, a, b, traces, n_boot=10_000, seed=0):
    """Energy of a vs b (%, with a 95 % paired 3-day block-bootstrap interval) and time >= 40 °C of both."""
    s = d[d.trace.isin(traces)]
    A = s[s.controller == a].set_index(['trace', 'start_hour']).sort_index()
    B = s[s.controller == b].set_index(['trace', 'start_hour']).loc[A.index]
    e, er = A.total_kWh.values, B.total_kWh.values
    idx = block_idx(A.index.get_level_values(0).to_numpy(), n_boot, np.random.default_rng(seed))
    pe = 100 * (e[idx].sum(1) / er[idx].sum(1) - 1)
    return {'energy %': 100 * (e.sum() / er.sum() - 1), 'lo': np.percentile(pe, 2.5), 'hi': np.percentile(pe, 97.5),
            'cheaper': f'{(e < er).sum()}/{len(e)}', 'a kWh': e.mean(), 'b kWh': er.mean(),
            'a min': A.min40.mean(), 'b min': B.min40.mean(), 'a peak': A.hottest_max_C.max(),
            'b peak': B.hottest_max_C.max(), 'a days40': int((A.hottest_max_C >= 40).sum()),
            'b days40': int((B.hottest_max_C >= 40).sum())}


def family(c):
    return ('linear' if c.startswith('plantmpc@linear') else 'mpc' if c.startswith('plantmpc') else
            'pid' if c.startswith('pid_tp') else 'bang' if c.startswith('bangbang') else 'grey')


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print(f'-> {OUT.relative_to(REPO_ROOT)}/{name}.pdf')


def show(title, df):
    print(f'\n=== {title}')
    print(df.round(2).to_string())


# ---------------------------------------------------------------- main result
def fig_curves(un):
    lab = {'mpc': 'T-MPC', 'linear': 'Classical MPC (linear model)', 'pid': 'PID (tower + pump)',
           'bang': 'Bang-bang (tower + pump)'}
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.5))
    for a, (k, traces) in zip(ax, UNSEEN.items()):
        m = mean_by(un, traces).reset_index()
        m['fam'] = m.controller.map(family)
        for f in ('bang', 'pid', 'linear', 'mpc'):
            g = m[m.fam == f].sort_values('min40')
            a.plot(g.min40, g.kWh, 'o-' if f in ('mpc', 'linear') else 'o' if f == 'pid' else 's', color=COL[f],
                   mec='white', mew=0.8, label=lab[f], zorder=3 if f == 'mpc' else 2)
            if f == 'mpc':
                for _, r in g.iterrows():
                    a.annotate(r.controller.split(',')[0].split('=')[1], (r.min40, r.kWh), textcoords='offset points',
                               xytext=(4, 3), fontsize=6, color='#333')
        for c in HEAD:                                              # ring the settings chosen on the training days
            r = m[m.controller == c].iloc[0]
            a.plot(r.min40, r.kWh, 'o', ms=10, mfc='none', mec=COL[family(c)], mew=1.2)
        a.set(xlabel='Time with hottest blade $\\geq$ 40 °C (min/day)', title=f'{k[0].upper()}{k[1:]} ({int(m.days.iloc[0])} days)')
    ax[0].set(ylabel='Cooling energy (kWh/day)', xlim=(-0.3, 9), ylim=(480, 1100))
    ax[1].set(xlim=(-0.15, 4.5), ylim=(480, 1100))
    ax[1].legend(loc='upper right')
    save(fig, 'curves')


def table_main(un, rl, orc):
    rows = []
    d = pd.concat([un, rl, orc], ignore_index=True)
    names = [('Max cooling', MAXC), ('Min energy', MINE), ('Bang-bang 39/38, tower -2', 'bangbang_tp:on=39,off=38,tower_on=-2'), ('PID 38 / $k_p$ 4', HEAD[1]),
             *[(f'PPO (LC-Opt), seed {s}', f'{PPO_RUNS["LC-Opt"]}/seed{s}') for s in (1, 2, 3)],
             ('Classical MPC 38.5', 'plantmpc@linear:limit=38.5,w=200,preview=cdu90'),
             ('T-MPC 38.5', HEAD[0]), ('T-MPC 38.5, true future load', 'plantmpc:limit=38.5,w=200,preview=oracle')]
    for label, c in names:
        if c is None:
            continue
        r = {'controller': label}
        for k, traces in REPORT.items():
            m = mean_by(d, traces).loc[c]
            r.update({f'{k} pump': m['pump'], f'{k} fan': m['fan'], f'{k} kWh': m['kWh'], f'{k} min': m['min40'],
                      f'{k} days40': m['days40'], f'{k} peak': m['peak']})
            if c != HEAD[1]:
                p = paired(d, c, HEAD[1], traces)
                r[f'{k} vs PID %'] = p['energy %']
                r[f'{k} CI'] = f"{p['lo']:+.1f}..{p['hi']:+.1f}"
            if c != PPO:                                         # vs the paper's PPO (LC-Opt, train-chosen seed)
                p = paired(d, c, PPO, traces)
                r[f'{k} vs PPO %'] = p['energy %']
                r[f'{k} vs PPO CI'] = f"{p['lo']:+.1f}..{p['hi']:+.1f}"
                s_ = d[d.trace.isin(traces)]
                e = s_.pivot_table(index=['trace', 'start_hour'], columns='controller', values='total_kWh')
                r[f'{k} cheaper than PPO'] = f"{int((e[c] < e[PPO]).sum())}/{len(e)}"
        rows.append(r)
    show('Table: controllers on the unseen days', pd.DataFrame(rows).set_index('controller').T)


# ---------------------------------------------------------------- PPO variants (appendix)
def table_ppo(un, rl):
    """Every PPO run (3 variants x 3 seeds, each its checkpoint chosen on the training days) vs PID on every unseen
    trace; the seed per variant is chosen on its training-day selection score (PPO_CHOSEN), as every other setting."""
    d = pd.concat([un, rl], ignore_index=True)
    rows = []
    for v, run in PPO_RUNS.items():
        for s in (1, 2, 3):
            c = f'{run}/seed{s}'
            r = {'variant': v, 'seed': f'{s}{" *" if c == PPO_CHOSEN[v] else ""}'}
            for k, traces in REPORT.items():
                m, p = mean_by(d, traces).loc[c], paired(d, c, HEAD[1], traces)
                r.update({f'{k} kWh': m['kWh'], f'{k} vs PID %': p['energy %'], f'{k} CI': f"{p['lo']:+.1f}..{p['hi']:+.1f}",
                          f'{k} min': m['min40'], f'{k} days40': m['days40']})
            rows.append(r)
    show('Table: PPO variants (* = seed chosen on the training days)', pd.DataFrame(rows).set_index(['variant', 'seed']).T)


def fig_ppo_training():
    """PPO training (appendix): the checkpoint-selection score (3 fixed 8 h blocks of training days, the hottest window
    of 3 days) over training, per variant: line = median over the 3 seeds of each seed's rolling median (5 evaluations),
    band = seed range of the same. Compares the 3 PPO settings only (T-MPC / PID on the same blocks:
    scripts/selection_blocks_ref.py, quoted in the text)."""
    style = {'LC-Opt': ('LC-Opt configuration', '#0F4D92'), 'Energy reward': ('Energy reward', '#B64342'),
             'Tower + pump only': ('Tower offset + pump only', '#42949E')}
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.6))
    for v, run in PPO_RUNS.items():
        label, colr = style[v]
        runs = []
        for s in (1, 2, 3):
            e = pd.read_csv(PPO_RESULTS_DIR / run / f'seed{s}' / 'evals.csv').set_index('step')
            runs.append(e[['eval total kWh', 'eval violation Kh']].rolling(5, center=True, min_periods=3).median())
        for a, col in zip(ax, ('eval total kWh', 'eval violation Kh')):
            m = pd.concat([r[col] for r in runs], axis=1)
            m = m[m.notna().sum(axis=1) >= 2]                # steps reached by at least 2 seeds
            x = m.index / 1e6
            a.fill_between(x, m.min(axis=1), m.max(axis=1), color=colr, alpha=0.15, lw=0)
            a.plot(x, m.median(axis=1), color=colr, lw=1.5, label=label)
    ax[0].set(ylabel='Energy per block (kWh)', ylim=(150, 700))
    ax[1].set(ylabel='Excess above 40 °C (K·h)', yscale='log', ylim=(1, 200))
    for a in ax:
        a.set_xlim(0, 1.75)
        a.set_xlabel('Training steps (millions)', fontsize=9)
        a.yaxis.label.set_size(9)
        a.tick_params(labelsize=8)
    h, l = ax[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=3, rect=(0, 0, 1, 0.9))
    fig.legend(h, l, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.0), fontsize=8.5, frameon=False)
    save(fig, 'ppo_training')


# ---------------------------------------------------------------- what the input data look like
def fig_trace(trace='acme_test', zoom=(72, 78)):
    """The whole trace: IT load of the 5 CDUs' simulated racks at 15 s, and a zoom (hours) at full resolution."""
    from tmpc.envs.cooling_env import exogenous
    load, wb, valid = exogenous(trace)
    rack = load.reshape(len(load), 5, 3).sum(2) / 1e3                       # kW per CDU (its simulated rack)
    t = np.arange(len(rack)) * 15 / 3600                                    # hours
    cols = [COL['mpc'], COL['teal'], COL['pid'], COL['linear'], '#F2A93B']
    fig, ax = plt.subplots(2, 1, figsize=(6.9, 3.4), gridspec_kw={'height_ratios': [1.2, 1]})
    for c in range(5):
        ax[0].plot(t / 24, rack[:, c], color=cols[c], lw=0.35, label=f'CDU {c + 1}')
        z = (t >= zoom[0]) & (t <= zoom[1])
        ax[1].plot(t[z], rack[z, c], color=cols[c], lw=0.6)
    ax[0].axvspan(zoom[0] / 24, zoom[1] / 24, color='#222', alpha=0.12, lw=0)
    ax[0].text(zoom[1] / 24 + 0.08, 112, '(b)', fontsize=7, va='top')
    ax[0].set(xlim=(0, t[-1] / 24), ylabel='IT load (kW)', xlabel='Day of the test trace',
              title=f'(a) The 5 CDU loads over the {t[-1] / 24:.0f}-day test trace, 15 s resolution')
    ax[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.32), ncol=5, fontsize=6.5, handlelength=1.5,
                 columnspacing=1.2)
    for leg in ax[0].get_legend().get_lines():
        leg.set_linewidth(1.5)
    ax[1].set(xlim=zoom, ylabel='IT load (kW)', xlabel='Hour of the test trace',
              title=f'(b) Zoom: {zoom[1] - zoom[0]} hours')
    fig.tight_layout(h_pad=0.6)
    save(fig, 'trace')

# ---------------------------------------------------------------- every controller at its train-chosen setting
# label, controller, colour, marker, label offset (points), label alignment
COMPARE = [('Max cooling', MAXC, 'grey', 'o', (0, 13), 'center'),
           ('Min energy', MINE, 'grey', 'v', (8, 0), 'left'),
           ('Bang-bang', 'bangbang_tp:on=39,off=38,tower_on=-2', 'bang', 's', (8, 0), 'left'),
           ('PID', HEAD[1], 'pid', 'D', (-4, 15), 'right'),
           ('PPO (LC-Opt)', PPO, 'teal', 'X', (-8, 0), 'right'),
           ('Classical MPC', 'plantmpc@linear:limit=38.5,w=200,preview=cdu90', 'linear', 's', (8, 10), 'left'),
           ('T-MPC', HEAD[0], 'mpc', '*', (-4, 14), 'right')]


def fig_compare(un, rl):
    """Every controller at its train-chosen setting and the two bounds, test days: energy against time above 40 °C,
    both axes linear and broken (x before max cooling, y between the controllers' 0-6 min/day and min energy)."""
    d = pd.concat([un, rl], ignore_index=True)
    vt = mean_by(d, UNSEEN['Test'])
    fig, axs = plt.subplots(2, 2, figsize=(6.9, 3.6), sharex='col', sharey='row',
                            gridspec_kw={'width_ratios': [6.2, 1], 'height_ratios': [1, 4.2], 'hspace': 0.08, 'wspace': 0.05})
    (top, top2), (ax, ax2) = axs
    for a in (top, ax, ax2):
        a.tick_params(labelsize=8)
    top2.axis('off')                                             # no controller there (expensive and unsafe)
    ymin = vt.loc[MINE, 'min40']
    top.set_ylim(ymin - 40, ymin + 40)
    ax.set_ylim(-0.7, 6.3)
    ax.set_xlim(330, 1245)
    ax2.set_xlim(2080, 2290)
    for a in (top, ax, ax2):
        a.axvline(vt.loc[MINE, 'kWh'], color='#999', lw=0.8, ls='--', zorder=1)
        (x0, x1), (lo, hi) = a.get_xlim(), a.get_ylim()
        for label, c, f, mk, off, ha in COMPARE:
            r = vt.loc[c]
            if not (lo <= r.min40 <= hi and x0 <= r.kWh <= x1):     # each point in its own panel only
                continue
            big = f == 'mpc'
            a.plot(r.kWh, r.min40, mk, color=COL[f], mec='#222' if big else 'white', mew=0.7, ms=13 if big else 7,
                   zorder=4 if big else 3, clip_on=False)
            t = '0' if r.min40 == 0 else f'{r.min40:.0f}' if r.min40 >= 10 else f'{r.min40:.1f}'
            a.annotate(f'{label}\n{r.kWh:.0f} kWh/day · {t} min/day', (r.kWh, r.min40), textcoords='offset points',
                       xytext=off, ha=ha, va='center', fontsize=7.5, linespacing=1.15, annotation_clip=True,
                       fontweight='bold' if big else 'normal', color='#222')
    ax.text(vt.loc[MINE, 'kWh'] + 8, 3.2, 'Energy floor', fontsize=7.5, color='#222', rotation=90, va='bottom')
    ax.set_yticks(range(0, 7), ['0'] + [f'{k} min' for k in range(1, 7)])
    top.set_yticks([round(ymin / 10) * 10], [f'{round(ymin / 10) * 10:.0f} min'])
    ax2.set_xticks([2100, 2250])
    for a in (ax2,):
        a.spines['left'].set_visible(False)
        a.tick_params(axis='y', length=0)
    top.spines['bottom'].set_visible(False)
    top.tick_params(axis='x', length=0)
    fig.supylabel('Time ≥ 40 °C per day', fontsize=9, x=0.01)
    fig.supxlabel('Cooling energy per day, pumps + tower fans (kWh)', fontsize=9, y=0.02)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.98, bottom=0.14)
    kw = dict(color='#222', lw=1.0, clip_on=False)
    # break marks: x axis between the two columns, y axis between the two rows (same slanted style)
    for a, x in ((ax, 1), (ax2, 0)):
        w = 0.012 * (1 if a is ax else 6.2)
        a.plot([x - w, x + w], [-0.025, 0.025], transform=a.transAxes, **kw)
    for a, y, h in ((ax, 1, 0.025), (top, 0, 0.025 * 4.2)):
        a.plot([-0.012, 0.012], [y - h, y + h], transform=a.transAxes, **kw)
    save(fig, 'compare')


# ---------------------------------------------------------------- forecast
def fig_forecast(un, orc):
    f = EVAL / 'forecast_unseen.csv'
    if not f.exists():
        print('forecast_unseen.csv missing: skipped')
        return
    fc = load('forecast_unseen.csv')
    d = pd.concat([un, orc, fc], ignore_index=True)
    tr = UNSEEN['Test']
    m = mean_by(d, tr)
    kinds = [('No forecast (load held)', 'plantmpc:limit={},w=200,preview=hold', COL['grey'], 'o-'),
             ('Mean forecast (MSE)', 'plantmpc:limit={},w=200,preview=cdu', COL['pid'], 's-'),
             ('P50 + P90 forecast', MPC, COL['mpc'], 'o-'),
             ('True future load', 'plantmpc:limit={},w=200,preview=oracle', COL['oracle'], 'D--')]
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.6), sharey=True)
    rows = []
    for label, pat, col, st in kinds:
        g = m.loc[[pat.format(L) for L in (38, 38.5, 39, 39.5)]]
        ax[0].plot(g.min40, g.kWh, st, color=col, mec='white', mew=0.8, label=label)
        for L, (_, r) in zip((38, 38.5, 39, 39.5), g.iterrows()):
            rows.append({'forecast': label, 'limit': L, 'kWh': r.kWh, 'min': r.min40, 'days40': r.days40, 'peak': r.peak})
    ax[0].set(xlabel='Time with hottest blade $\\geq$ 40 °C (min/day)', ylabel='Cooling energy (kWh/day)',
              title='(a) Forecast type (planning limits 38, 38.5, 39, 39.5 °C)', xlim=(-0.3, 11), ylim=(510, 830))
    ax[0].legend(loc='upper right')
    show('Forecast type, test', pd.DataFrame(rows).set_index(['forecast', 'limit']))
    # quantile sweep, in the same plane as the limit sweep
    qs = (50, 60, 70, 80, 90, 95, 99)
    rows = []
    g = m.loc[[MPC.format(L) for L in (38, 38.5, 39, 39.5)]]
    ax[1].plot(g.min40, g.kWh, 'o-', color=COL['grey'], mec='white', mew=0.8, label='P90 check, limit 38–39.5 °C')
    for L, st, col in ((38.5, 'o-', COL['mpc']), (39, 's-', COL['teal'])):
        g = m.loc[[f'plantmpc:limit={L},w=200,preview=cdu90@cnn1d_mq_L60,q={q}' for q in qs]]
        ax[1].plot(g.min40, g.kWh, st, color=col, mec='white', mew=0.8, label=f'Limit {L} °C, check at P50 … P99')
        for q, (_, r) in zip(qs, g.iterrows()):
            rows.append({'limit': L, 'q': q, 'kWh': r.kWh, 'min': r.min40, 'days40': r.days40, 'peak': r.peak})
            off = {38.5: {50: (4, 4), 90: (5, 3), 95: (6, 2), 99: (6, -2)}, 39: {50: (-4, -10), 99: (6, -1)}}[L]
            if q in off:                 # placed off the curves; only the ends of the limit-39 line
                ax[1].annotate(f'P{q}', (r.min40, r.kWh), textcoords='offset points', xytext=off[q], fontsize=6, color='#333')
    ax[1].set(xlabel='Time with hottest blade $\\geq$ 40 °C (min/day)', title='(b) Quantile of the temperature check',
              xlim=(-0.2, 6))
    ax[1].legend(loc='upper right')
    sweep = pd.DataFrame(rows).set_index(['limit', 'q'])
    show('Quantile sweep, test', sweep)
    errs = (-10, -5, 0, 5, 10)
    name = lambda e: 'plantmpc:limit=38.5,w=200,preview=oracle' + (f',err={e}' if e else '')
    g = m.loc[[name(e) for e in errs]]
    show('Biased true load, test', g[['kWh', 'min40', 'days40', 'peak']].assign(err=errs).set_index('err'))
    fig.tight_layout(w_pad=0.8)
    save(fig, 'forecast')
    kal = mean_by(d, UNSEEN['Kalos'])
    show('Kalos: forecast runs', kal.loc[[c for c in kal.index if c in set(fc.controller)], ['kWh', 'min40', 'days40', 'peak']])
    return sweep


# ---------------------------------------------------------------- scaling
def fig_scaling(un):
    c10 = load('scale_c10_unseen.csv')
    c10['trace'] = c10.trace.str.replace('_c10', '')
    t = pd.read_csv(EVAL / 'scaling_timing.csv')
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.2))
    m = mean_by(c10, UNSEEN['Test']).reset_index()
    m['fam'] = m.controller.map(family)
    for f, lab in (('pid', 'PID (tower + pump)'), ('mpc', 'T-MPC')):
        g = m[m.fam == f].sort_values('min40')
        ax[0].plot(g.min40, g.kWh, 'o-' if f == 'mpc' else 'o', color=COL[f], mec='white', mew=0.8, label=lab)
    for c in HEAD:
        r = m[m.controller == c].iloc[0]
        ax[0].plot(r.min40, r.kWh, 'o', ms=10, mfc='none', mec=COL[family(c)], mew=1.2)
    ax[0].set(xlabel='Time $\\geq$ 40 °C (min/day)', ylabel='Cooling energy (kWh/day)', title='(a) 10 CDUs, test days',
              xlim=(-0.4, 16))
    ax[0].legend(loc='upper right')
    for dev, lab, st, col in (('cpu', '1 CPU thread', 'o-', COL['mpc']), ('cuda', 'GPU', 's-', COL['oracle'])):
        g = t[t.device == dev]
        ax[1].plot(g.cdus, g.mpc_ms_median, st, color=col, mec='white', mew=0.8, label=lab)
    ax[1].set(xscale='log', yscale='log', xlabel='CDUs', ylabel='Time (ms)', title='(b) One MPC decision')
    ax[1].set_xticks([5, 10, 25, 50, 100], ['5', '10', '25', '50', '100'])
    ax[1].minorticks_off()
    ax[1].legend(loc='center right')
    g = t[t.device == 'cpu']
    ax[2].plot(g.cdus, 15e3 / g.plant_ms_per_step, 'o-', color=COL['grey'], mec='white', mew=0.8)
    ax[2].set(xscale='log', xlabel='CDUs', ylabel='Speed (× real time)', title='(c) Python plant, 1 CPU thread', ylim=(0))
    ax[2].set_xticks([5, 10, 25, 50, 100], ['5', '10', '25', '50', '100'])
    ax[2].minorticks_off()
    fig.tight_layout(w_pad=0.8)
    save(fig, 'scaling')
    rows = []
    for n, d in ((5, un), (10, c10)):
        for k, traces in REPORT.items():
            p = paired(d, *HEAD, traces)
            mm = mean_by(d, traces)
            rows.append({'CDUs': n, 'set': k, **p, 'MPC pump/5': mm.loc[HEAD[0], 'pump'] * 5 / n,
                         'MPC fan/5': mm.loc[HEAD[0], 'fan'] * 5 / n, 'PID pump/5': mm.loc[HEAD[1], 'pump'] * 5 / n,
                         'PID fan/5': mm.loc[HEAD[1], 'fan'] * 5 / n})
    show('Scaling: MPC 38.5 vs PID 38/kp4', pd.DataFrame(rows).set_index(['CDUs', 'set']).T)
    show('Timing', t)


# ---------------------------------------------------------------- climates and ablations
def table_climates():
    cl = load('climates_unseen.csv')
    cl['site'] = cl.trace.str.rsplit('_', n=1).str[1]
    cl['trace'] = cl.trace.str.rsplit('_', n=1).str[0]
    rows = []
    for site, g in cl.groupby('site'):
        for k, traces in REPORT.items():
            rows.append({'site': site, 'set': k, **paired(g, *HEAD, traces)})
    show('Climates: MPC 38.5 vs PID 38/kp4', pd.DataFrame(rows).set_index(['site', 'set']))
    import tmpc.data.climate as climate
    from tmpc.paths import EXOGENOUS_DIR
    from tmpc.envs.cooling_env import exogenous
    wb = {}
    for site in climate.SITES:
        if not (EXOGENOUS_DIR / f'acme_test_{site}.npz').exists():          # rebuilt by build_traces.py --climates
            continue
        w = exogenous(f'acme_test_{site}')[1] - 273.15
        wb[site] = {'wet-bulb mean': w.mean(), 'p5': np.percentile(w, 5), 'p95': np.percentile(w, 95)}
    w = exogenous('acme_test')[1] - 273.15
    wb['Singapore (measured)'] = {'wet-bulb mean': w.mean(), 'p5': np.percentile(w, 5), 'p95': np.percentile(w, 95)}
    show('Wet-bulb on the test days (°C)', pd.DataFrame(wb).T)


def table_ablations():
    un = load('curves_unseen.csv')
    d = pd.concat([load('ablations_unseen.csv'), un[un.controller == HEAD[0]]], ignore_index=True)
    rows = []
    for c in d.controller.unique():
        for k, traces in REPORT.items():
            m = mean_by(d, traces).loc[c]
            rows.append({'controller': c, 'set': k, 'kWh': m.kWh, 'min': m.min40, 'days40': m.days40, 'peak': m.peak,
                         **({} if c == HEAD[0] else {'vs full %': paired(d, c, HEAD[0], traces)['energy %']})})
    show('Ablations', pd.DataFrame(rows).set_index(['controller', 'set']))


# ---------------------------------------------------------------- workload predictability and the FMU check
def fig_days(un):
    f = pd.read_csv(EVAL / 'day_features.csv')[['trace', 'start_hour', 'persist60_err_kW', 'max_rise15_kW', 'load_kW']]
    a = un[un.controller == HEAD[0]].set_index(['trace', 'start_hour'])
    b = un[un.controller == HEAD[1]].set_index(['trace', 'start_hour'])
    s = pd.DataFrame({'saving': 100 * (1 - a.total_kWh / b.total_kWh), 'dmin': a.min40 - b.min40}).reset_index().merge(f)
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    for k, mk, col in (('acme_val', 'o', COL['mpc']), ('acme_test', 's', COL['teal']), ('ood_kalos', '^', COL['linear'])):
        g = s[s.trace == k]
        ax[0].plot(g.persist60_err_kW, g.saving, mk, color=col, mec='white', mew=0.6, ms=4.5,
                   label={'acme_val': 'Validation (14)', 'acme_test': 'Test (16)', 'ood_kalos': 'Kalos (11)'}[k])
        ax[1].plot(g.load_kW, g.saving, mk, color=col, mec='white', mew=0.6, ms=4.5)
    for x in ax:
        x.axhline(0, color='#888', lw=0.6)
    ax[0].set(xlabel='60-min load change (kW)', ylabel='T-MPC saving vs PID (%)')
    ax[1].set(xlabel='Mean IT load (kW)')
    ax[0].legend(fontsize=6, handletextpad=0.1)
    fig.tight_layout(w_pad=0.5)
    save(fig, 'days')
    print('\n=== per-day saving vs day features (Pearson r; test, then all 41 days)')
    vt = s[s.trace == 'acme_test']
    for c in ('persist60_err_kW', 'max_rise15_kW', 'load_kW'):
        print(f'  {c}: {np.corrcoef(vt[c], vt.saving)[0, 1]:+.2f}  {np.corrcoef(s[c], s.saving)[0, 1]:+.2f}')
    print(s.groupby('trace')[['saving', 'persist60_err_kW', 'max_rise15_kW', 'load_kW']].mean().round(2).to_string())


def table_fmu():
    f = EVAL / 'fmu_check.csv'
    if not f.exists():
        print('fmu_check.csv missing: skipped')
        return
    d = pd.read_csv(f)
    show('FMU check', d.drop(columns=['failed']).set_index(['controller', 'trace', 'start_hour', 'plant']))


def main():
    un = load('curves_unseen.csv', 'linear_mpc.csv', 'bounds_unseen.csv')
    un = un[un.trace != 'acme_train']
    rl, orc = load('rl_lcopt_unseen.csv', 'rl_trainsel_unseen.csv', 'rl_tp_unseen.csv'), load('oracle_unseen.csv')
    fig_trace()
    fig_curves(un)
    fig_compare(un, rl)
    table_main(un, rl, orc)
    table_ppo(un, rl)
    fig_ppo_training()
    for k, traces in REPORT.items():
        show(f'All settings, {k}', mean_by(un, traces)[['kWh', 'pump', 'fan', 'min40', 'days40', 'peak']].sort_values('kWh'))
    seeds = load('seeds_unseen.csv')
    d = pd.concat([un, seeds], ignore_index=True)
    show('Seeds vs PID 38/kp4', pd.DataFrame({c: {f'{k} %': paired(d, c, HEAD[1], t)['energy %'] for k, t in REPORT.items()}
                                               | {'test min': mean_by(d, UNSEEN['Test']).loc[c, 'min40']}
                                               for c in [HEAD[0]] + sorted(seeds.controller.unique())}).T)
    fig_forecast(un, orc)
    fig_scaling(un)
    table_climates()
    table_ablations()
    fig_days(un)
    table_fmu()
    q = FORECAST_RESULTS_DIR / 'multiquantile_L60.csv'
    if q.exists():
        show('Quantile forecaster calibration', pd.read_csv(q).set_index(['split', 'level']))


if __name__ == '__main__':
    main()
