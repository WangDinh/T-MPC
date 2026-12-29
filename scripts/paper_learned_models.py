"""Learned-models figure of the paper (fig:learned_models): the load
forecaster, the GRU plant surrogates and how T-MPC uses both, in four panels:
(a) overall pipeline, (b) IT workload forecaster, (c) GRU plant surrogates, (d) use in T-MPC.
Same conventions as scripts/paper_overview.py (academic-diagram skill): SVG,
1 unit = 0.01 in = 0.72 pt, 7 in wide, labels >= 7 pt, words near-black, neutral grey panels, MPC dark blue, amber
pills for set-points; P50 solid / P90 dashed so the figure reads in grayscale.
Facts: tmpc/forecasting/models.py (QuantileModel), tmpc/training/plant_model.py (CDU / tower models: K = 30 min
history, H = 60 one-minute steps, GRU encoder + GRU-cell decoder), tmpc/control/plant_mpc.py (10 tower offsets x 5 Δp
levels; P50 for the energy and tower heat, the hotter of the P50 / P90 blade runs for the temperature penalty).
Writes figures/sources/learned_models_pipeline.svg and figures/learned_models_pipeline.pdf
(rsvg-convert); --preview writes figures/previews/learned_models_pipeline/ (svg, pdf, png) instead.
Usage: python scripts/paper_learned_models.py [--preview]
"""
import math
import subprocess
import sys

import tmpc  # noqa: F401
from tmpc.paths import REPO_ROOT

W, H = 700, 401
Y2 = 201                                             # top of the second row
FONT = "DejaVu Sans, Arial, sans-serif"
S_TITLE, S_BODY, S_SMALL = 11.5, 10.5, 9.8          # x 0.72 = 8.3, 7.6, 7.1 pt
BLUE_D, BLUE, AMBER = '#0F4D92', '#3775BA', '#F2A93B'
INK, INK2, ARROW = '#111111', '#555c63', '#3e4a55'
CARD_S, PANEL, PANEL_S, SLAB, SLAB_S = '#9aa3ae', '#fafafa', '#d4d6d9', '#e4e7eb', '#8a929b'
BAND, R_FILL, G_FILL = '#dfe6ee', '#c9d6e6', '#eef2f7'
AMBER_INK = '#2b1d00'
DASH = '3.5,2.2'

out = []
el = out.append


# ------------------------------------------------------------------ primitives
def rect(x, y, w, h, fill, stroke='none', rx=3, sw=1.0, dash=None):
    da = f' stroke-dasharray="{dash}"' if dash else ''
    el(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
       f'stroke-width="{sw}"{da}/>')


def text(x, y, s, size=S_BODY, anchor='middle', weight='normal', color=INK, italic=False):
    st = ' font-style="italic"' if italic else ''
    el(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
       f'fill="{color}"{st}>{s}</text>')


def line(pts, color=ARROW, sw=1.0, marker='arr', dash=None):
    d = 'M' + ' L'.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    m = f' marker-end="url(#{marker})"' if marker else ''
    da = f' stroke-dasharray="{dash}"' if dash else ''
    el(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{m}{da}/>')


def poly(pts, fill, stroke, sw=0.9):
    el(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="{fill}" stroke="{stroke}" '
       f'stroke-width="{sw}"/>')


def pill(cx, cy, s, w):
    rect(cx - w / 2, cy - 8, w, 16, AMBER, rx=8)
    text(cx, cy + 3.6, s, S_SMALL, weight='bold', color=AMBER_INK)


def sub(base, s):
    return f'{base}<tspan baseline-shift="sub" font-size="7.8">{s}</tspan>'


def it(s):
    return f'<tspan font-style="italic">{s}</tspan>'


def region(x, y, w, h, title):
    rect(x, y, w, h, PANEL, PANEL_S, rx=4, sw=0.9)
    text(x + 8, y + 15, title, S_TITLE, 'start', 'bold')


def box(x, y, w, h, l1, l2=None, stroke=CARD_S, fill='white', sw=0.9, dash=None):
    """A white box with a bold first line and an optional second line, centred."""
    rect(x, y, w, h, fill, stroke, rx=3, sw=sw, dash=dash)
    cx, cy = x + w / 2, y + h / 2
    if l2 is None:
        text(cx, cy + 3.7, l1, S_BODY, weight='bold')
    else:
        text(cx, cy - 2, l1, S_BODY, weight='bold')
        text(cx, cy + 10.5, l2, S_SMALL)


def load_curve(x0, x1, yb, ht, n=60):
    """An irregular load history, last point = the current load."""
    return [(x0 + (x1 - x0) * i / n, yb - ht * (0.42 + 0.13 * math.sin(i / 3.3) + 0.08 * math.sin(i * 1.9)
                                                   + (0.2 if 0.55 * n < i < 0.72 * n else 0))) for i in range(n + 1)]


def forecast_chart(x0, y0, cw, ch, frac=0.4):
    """Past load (grey), P50 (solid) and P90 (dashed) with the band between; -> (p50 end, p90 end)."""
    rect(x0, y0, cw, ch, 'white', CARD_S, rx=3, sw=0.9)
    xo = x0 + cw * frac
    past = load_curve(x0 + 5, xo, y0 + ch - 5, ch - 26, 30)
    line(past, '#9aa0a6', 1.0, None)
    yn = past[-1][1]
    fut = [(xo + (x0 + cw - 6 - xo) * i / 20, i / 20) for i in range(21)]
    p50 = [(x, yn - 2 * s) for x, s in fut]
    p90 = [(x, yn - 2 * s - 3 - 0.2 * ch * s ** 0.7) for x, s in fut]
    band = 'M' + ' L'.join(f'{x:.1f},{y:.1f}' for x, y in p90) + ' L' + ' L'.join(
        f'{x:.1f},{y:.1f}' for x, y in reversed(p50)) + ' Z'
    el(f'<path d="{band}" fill="{BAND}" stroke="none"/>')
    line(p90, BLUE, 1.3, None, DASH)
    line(p50, BLUE_D, 1.6, None)
    line([(xo, y0 + 5), (xo, y0 + ch - 4)], INK2, 0.8, None, '2.5,2')
    return xo, p50, p90


# ------------------------------------------------------------------ (a) overall pipeline
def panel_a():
    X, Y, WD, HT = 5, 5, 270, 190
    region(X, Y, WD, HT, '(a) Overall pipeline')
    box(12, 40, 71, 32, 'IT load', 'Last 60 min')
    box(12, 112, 71, 32, 'Plant state', 'Last 30 min')
    box(12, 150, 71, 32, 'Wet-bulb', 'Now')
    box(96, 40, 72, 32, '1D-CNN', 'Forecaster', stroke=SLAB_S, fill=SLAB)
    # T-MPC: the optimizer queries the GRU surrogates with candidate plans
    fx, fy, fw, fh = 89, 90, 178, 98
    rect(fx, fy, fw, fh, 'white', BLUE_D, rx=4, sw=1.4)
    text(214, fy + 14, 'T-MPC', S_BODY, 'end', 'bold', BLUE_D)
    box(96, 112, 72, 70, 'GRU', 'Surrogates', stroke=SLAB_S, fill=SLAB)
    box(186, 112, 74, 70, 'Optimizer', stroke=BLUE_D, sw=1.2)
    line([(83, 56), (94, 56)])                                  # IT load -> forecaster
    line([(132, 72), (132, 110)])                               # forecast -> surrogates
    line([(83, 128), (94, 128)])                                # plant state -> surrogates
    line([(83, 166), (94, 166)])                                # wet-bulb -> surrogates
    line([(186, 135), (170, 135)])                              # candidates
    line([(168, 159), (184, 159)])                              # predictions
    line([(223, 112), (223, 80)])                               # optimizer -> set-points
    pill(223, 50, 'CDU Δp', 74)
    pill(223, 70, 'Tower offset', 74)


# ------------------------------------------------------------------ (b) IT workload forecaster
def panel_b():
    X, Y, WD, HT = 281, 5, 414, 190
    region(X, Y, WD, HT, '(b) IT workload forecaster')
    ym = 88
    # input: one CDU's past hour, cards behind = the other CDUs (one shared model)
    cw, ch = 58, 50
    x0, y0 = 293, ym - ch / 2 + 3
    for k in (2, 1):
        rect(x0 + 5 * k, y0 - 5 * k, cw, ch, 'white', CARD_S, rx=3, sw=0.8)
    rect(x0, y0, cw, ch, 'white', CARD_S, rx=3, sw=0.9)
    pts = load_curve(x0 + 6, x0 + cw - 8, y0 + ch - 7, ch - 16)
    line(pts, INK, 1.0, None)
    xe, ye = pts[-1]
    el(f'<circle cx="{xe:.1f}" cy="{ye:.1f}" r="2.1" fill="{BLUE_D}"/>')
    text(xe - 3, ye - 6, sub('P', 't'), S_SMALL, 'middle', 'bold')
    cxs = x0 + (cw + 10) / 2
    text(cxs, y0 + ch + 16, 'Past 60 min', S_SMALL)
    text(cxs, y0 + ch + 29, 'Shared by CDUs', S_SMALL)
    # network: input column, two Conv1D slab stacks, linear trapezoid, output columns a and b
    hh, xi = 74, 377
    top = ym - hh / 2
    for i in range(10):
        rect(xi, top + i * hh / 10 + 0.8, 10, hh / 10 - 1.6, 'white', CARD_S, rx=1, sw=0.7)
    xs = []
    for j in range(2):
        x = xi + 32 + j * 46
        for k in (3, 2, 1, 0):
            rect(x + 3 * k, top - 3 * k, 14, hh, SLAB, SLAB_S, rx=1.5, sw=0.7)
        xs.append(x)
        text(x + 11.5, top + hh + 14, 'Conv1D', S_SMALL)
    xl, lw = xs[1] + 42, 26
    poly([(xl, top - 4), (xl + lw, top + 16), (xl + lw, top + hh - 16), (xl, top + hh + 4)], SLAB, SLAB_S)
    text(xl + lw / 2, top + hh + 14, 'Linear', S_SMALL)
    xo = xl + lw + 20
    ya, yb = top + 2, top + hh / 2 + 6
    for y, fill, stroke in ((ya, R_FILL, BLUE_D), (yb, G_FILL, BLUE)):
        for i in range(5):
            rect(xo, y + i * 6.2, 10, 5.2, fill, stroke, rx=1, sw=0.7)
    text(xo + 5, ya - 8, it('a') + ' P50 residual', S_SMALL)
    text(xo + 5, yb + 43, it('b') + ' Gap', S_SMALL)

    for a, b in ((xi + 10, xs[0] - 1), (xs[0] + 23, xs[1] - 1), (xs[1] + 23, xl - 1)):
        line([(a + 3, ym), (b - 2, ym)])
    line([(xl + lw, ya + 15), (xo - 2, ya + 15)], ARROW, 0.9)
    line([(xl + lw, yb + 15), (xo - 2, yb + 15)], ARROW, 0.9)
    line([(x0 + cw + 10 - 2, ym), (xi - 3, ym)])               # input -> network
    # equations under the network
    cxn = (xi + xo + 10) / 2
    text(cxn, 160, sub('P50 = P', 't') + ' + σ' + it('a'), S_BODY)
    text(cxn, 176, 'P90 = P50 + σ softplus(' + it('b') + ') ≥ P50', S_BODY)
    # 15 s forecasts -> 1-min means for the MPC
    gx, gw, gh = 596, 90, 54
    gy = ym - gh / 2
    xf, p50, p90 = forecast_chart(gx, gy, gw, gh, frac=0.36)
    text(p90[-1][0] - 2, p90[-1][1] - 4, 'P90', S_SMALL, 'end', 'bold')
    text(p50[-1][0] - 2, p50[-1][1] + 10, 'P50', S_SMALL, 'end', 'bold')
    for i in range(7):
        xt = xf + 3 + i * (gx + gw - 9 - xf) / 6
        line([(xt, gy + gh + 4), (xt, gy + gh + 8)], INK2, 0.8, None)
    text(gx + gw / 2, gy + gh + 21, '1-min steps', S_SMALL)
    line([(xo + 14, ym), (gx - 3, ym)])


# ------------------------------------------------------------------ (c) GRU plant surrogates
def surrogate(y0, name, note, future, outs):
    x0, w, h = 12, 338, 82
    rect(x0, y0, w, h, 'white', PANEL_S, rx=3, sw=0.9)
    text(x0 + 8, y0 + 14, name, S_BODY, 'start', 'bold')
    if note:
        text(x0 + w - 8, y0 + 14, note, S_SMALL, 'end')
    yc = y0 + 38
    box(19, yc - 15, 74, 30, 'Measured', 'State, control')
    box(105, yc - 15, 64, 30, 'Encoder', 'Last 30 min', stroke=SLAB_S, fill=SLAB)
    dx = 182
    for k in (2, 1):                                           # the decoder rolled over the horizon
        rect(dx + 3 * k, yc - 15 - 3 * k, 64, 30, SLAB, SLAB_S, rx=3, sw=0.7)
    box(dx, yc - 15, 64, 30, 'Decoder', 'Next 60 min', stroke=SLAB_S, fill=SLAB)
    line([(93, yc), (103, yc)])
    line([(169, yc), (180, yc)])
    line([(dx + 32, yc + 32), (dx + 32, yc + 17)])             # planned future inputs
    text(dx + 32, yc + 41, future, S_SMALL)
    line([(dx + 71, yc), (264, yc)])                           # predictions
    text(267, yc - 3, outs[0], S_SMALL, 'start')
    text(267, yc + 10, outs[1], S_SMALL, 'start')


def panel_c():
    X, Y, WD, HT = 5, Y2, 352, 195
    region(X, Y, WD, HT, '(c) GRU plant surrogates')
    surrogate(Y2 + 21, 'CDU surrogate', 'Shared by CDUs', 'Group loads, Δp, facility supply',
              ('Blade temps', 'Pump power'))
    surrogate(Y2 + 108, 'Tower surrogate', None, 'Total heat, offset, wet-bulb',
              ('Facility supply', 'Fan power'))


# ------------------------------------------------------------------ (d) use in T-MPC
def panel_d():
    X, Y, WD, HT = 363, Y2, 332, 195
    region(X, Y, WD, HT, '(d) Use in T-MPC')
    o = Y2 - 201                                               # layout drawn for a panel top at 201
    # surrogates: the tower model per offset candidate, the CDU model per Δp candidate at the P50 and the P90 load
    bx, bw = 456, 80
    yt, yc50, yc90 = 260 + o, 322 + o, 340 + o
    box(bx, yt - 16, bw, 32, 'Tower GRU', stroke=SLAB_S, fill=SLAB)
    rect(bx + 4, 308 + o, bw, 42, SLAB, SLAB_S, rx=3, sw=0.7)   # second run (P90 load)
    box(bx, 312 + o, bw, 42, 'CDU GRU', stroke=SLAB_S, fill=SLAB)
    line([(470, yt + 16), (470, 306 + o)])                     # facility supply: tower -> CDU
    text(476, 289 + o, 'Facility', S_SMALL, 'start')
    text(476, 300 + o, 'supply', S_SMALL, 'start')
    # load forecast: P50 (solid) -> tower heat and the CDU's P50 run; P90 (dashed) -> the CDU's P90 run only
    gx, gy, gw, gh = 371, 306 + o, 56, 48
    xf, p50, p90 = forecast_chart(gx, gy, gw, gh, frac=0.4)
    text(gx + gw / 2, gy + gh + 14, 'Load forecast', S_SMALL)
    line([(395, gy), (395, yt), (bx - 2, yt)], BLUE_D, 1.1, 'arrb')
    text(390, yt + 28, 'P50', S_SMALL, 'end', 'bold')
    y9, y5 = p90[-1][1], p50[-1][1]
    line([(gx + gw - 6, y9), (446, y9), (446, yc50 - 4), (bx - 2, yc50 - 4)], BLUE, 1.1, 'arrl', DASH)
    line([(gx + gw - 6, y5), (440, y5), (440, yc90), (bx - 2, yc90)], BLUE_D, 1.1, 'arrb')
    # optimizer: energy from the P50 runs, penalty on the hotter of the two blade predictions
    cx, cw, cy, ch = 560, 128, 222 + o, 136
    rect(cx, cy, cw, ch, 'white', BLUE_D, rx=4, sw=1.4)
    rect(cx, cy, cw, 17, BLUE_D, rx=4)                         # header strip
    rect(cx, cy + 10, cw, 7, BLUE_D, rx=0)
    text(cx + cw / 2, cy + 12.5, 'Minimize', S_BODY, weight='bold', color='white')
    ix, iw = cx + 8, cw - 16                                   # the two cost terms
    ey, ph = yt - 15, 42
    py = yc50 - 4 - 12
    rect(ix, ey, iw, 30, G_FILL, BLUE_D, rx=3, sw=1.0)
    text(ix + iw / 2, ey + 13, 'Energy', S_BODY, weight='bold')
    text(ix + iw / 2, ey + 25, 'Fan + pump', S_SMALL)
    text(ix + iw / 2, (ey + 30 + py) / 2 + 4, '+', S_TITLE, weight='bold')
    rect(ix, py, iw, ph, G_FILL, BLUE, rx=3, sw=1.0, dash='4,2')
    text(ix + iw / 2, py + 17, 'Thermal penalty', S_BODY, weight='bold')
    text(ix + iw / 2, py + 33, 'max(' + sub('T', '50') + ', ' + sub('T', '90') + ')', S_SMALL)
    line([(bx + bw, yt), (cx - 2, yt)])
    line([(bx + bw + 4, yc50 - 4), (cx - 2, yc50 - 4)], BLUE, 1.1, 'arrl', DASH)
    line([(bx + bw + 4, yc90), (cx - 2, yc90)], BLUE_D, 1.1, 'arrb')
    for xp, s_, w in ((cx + 20, 'CDU Δp', 54), (cx + cw - 37, 'Tower offset', 78)):
        line([(xp, cy + ch), (xp, cy + ch + 8)])
        pill(xp, cy + ch + 17, s_, w)


def main():
    preview = '--preview' in sys.argv
    el(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W / 100}in" height="{H / 100}in" viewBox="0 0 {W} {H}" '
       f'font-family="{FONT}">')
    el('<defs>' + ''.join(
        f'<marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" '
        f'orient="auto"><path d="M0,0 L10,5 L0,10 Z" fill="{c}"/></marker>'
        for i, c in (('arr', ARROW), ('arrb', BLUE_D), ('arrl', BLUE))) + '</defs>')
    rect(0, 0, W, H, 'white', rx=0)
    panel_a()
    panel_b()
    panel_c()
    panel_d()
    el('</svg>')
    name = 'learned_models_pipeline'
    if preview:
        d = REPO_ROOT / 'figures' / 'previews' / name
        svg, pdf = d / f'{name}.svg', d / f'{name}.pdf'
    else:
        svg = REPO_ROOT / 'figures' / 'sources' / f'{name}.svg'
        pdf = REPO_ROOT / 'figures' / f'{name}.pdf'
    svg.parent.mkdir(parents=True, exist_ok=True)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    svg.write_text('\n'.join(out))
    subprocess.run(['rsvg-convert', '-f', 'pdf', '-o', str(pdf), str(svg)], check=True)
    if preview:
        subprocess.run(['pdftoppm', '-png', '-r', '200', '-singlefile', str(pdf), str(pdf.with_suffix(''))],
                       check=True)
    print(f'-> {svg.relative_to(REPO_ROOT)}, {pdf.relative_to(REPO_ROOT)}')


if __name__ == '__main__':
    main()
