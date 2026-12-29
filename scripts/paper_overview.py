"""Fig. 1 of the paper (fig:overview): one figure, two halves with no links between them, in the same left-to-right order.
Upper: the plant design (tower ... IT load). Lower: the controller design (tower controller, CDU controllers).
Amber tags mark the set-points chosen by controllers in both halves. Editable SVG, 1 unit = 0.01 in = 0.72 pt, 7 in wide;
every label is at least 7 pt at that size. Colours: the palette of the data figures (scripts/paper_figures.py COL).
Writes the editable figures/sources/overview.svg and the vector figures/overview.pdf (via rsvg-convert);
--preview writes figures/previews/overview_v2/ (svg, pdf, png) instead.
Usage: python scripts/paper_overview.py [--preview]
"""
import subprocess
import sys

W, H = 700, 428
FONT = "DejaVu Sans, Arial, sans-serif"   # heavier strokes than Liberation Sans: legible when scaled down
# text sizes in units (x 0.72 = pt): title 9.4 pt, heading 8.3, body 7.6, small 7.1
S_TITLE, S_HEAD, S_BODY, S_SMALL = 13, 11.5, 10.5, 9.8

# palette of the data figures (figures4papers): MPC blue, PID red, pale pink, teal, blue, grey, amber
BLUE_D, RED, PINK, TEAL, BLUE, GREY, AMBER = '#0F4D92', '#B64342', '#E9A6A1', '#42949E', '#3775BA', '#767676', '#F2A93B'


def tint(c, f):
    """Mix colour c with white: f = 0 -> c, f = 1 -> white."""
    r, g, b = (int(c[i:i + 2], 16) for i in (1, 3, 5))
    return '#%02x%02x%02x' % tuple(round(v + (255 - v) * f) for v in (r, g, b))


INK, INK2, ARROW = '#111111', '#555c63', '#3e4a55'   # all words in INK (near-black); INK2 only for line art
CARD_S = '#9aa3ae'
EQ, EQ_S = '#eceef1', '#8a929b'                    # equipment (tower, heat exchangers, pumps): neutral grey
PANEL_A, PANEL_A_S = '#fafafa', '#d4d6d9'
PANEL_B, PANEL_B_S = PANEL_A, PANEL_A_S          # both halves on the same neutral panel; controllers in MPC blue
CTRL_C = '#dcdfe3'                                 # unselected options and the forecast band: light grey
AMBER_INK = '#2b1d00'

out = []
el = out.append


def rect(x, y, w, h, fill, stroke='none', rx=3, sw=1.0):
    el(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
       f'stroke-width="{sw}"/>')


def text(x, y, s, size=S_BODY, anchor='start', weight='normal', color=INK):
    el(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
       f'fill="{color}">{s}</text>')


def line(pts, color=ARROW, sw=1.1, marker=None, dash=None):
    d = 'M' + ' L'.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    m = f' marker-end="url(#{marker})"' if marker else ''
    da = f' stroke-dasharray="{dash}"' if dash else ''
    el(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{m}{da}/>')


def tag(cx, cy, s, fixed=False):
    """Pill centred on (cx, cy): amber = chosen by a controller, grey outline = fixed rule."""
    w = 5.4 * len(s) + 16
    if fixed:
        rect(cx - w / 2, cy - 8, w, 16, 'white', CARD_S, rx=8, sw=0.9)
        text(cx, cy + 3.6, s, S_SMALL, 'middle', color=INK)
    else:
        rect(cx - w / 2, cy - 8, w, 16, AMBER, rx=8)
        text(cx, cy + 3.6, s, S_SMALL, 'middle', 'bold', AMBER_INK)


def bot(x, y, s=1.15):
    """Line-art controller icon (a small robot head), top-left at (x, y), about 15 x 15 units."""
    el(f'<g transform="translate({x},{y}) scale({s})" fill="none" stroke="{BLUE_D}" stroke-width="1.1">'
       f'<line x1="6.5" y1="0.8" x2="6.5" y2="3"/><circle cx="6.5" cy="0.8" r="0.9" fill="{BLUE_D}"/>'
       f'<rect x="1" y="3" width="11" height="9" rx="2.2" fill="white"/>'
       f'<circle cx="4.3" cy="6.8" r="1.1" fill="{BLUE_D}" stroke="none"/>'
       f'<circle cx="8.7" cy="6.8" r="1.1" fill="{BLUE_D}" stroke="none"/>'
       f'<line x1="4.5" y1="9.6" x2="8.5" y2="9.6"/></g>')


def pump(x, y, r=6.5):
    el(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{EQ}" stroke="{EQ_S}" stroke-width="0.9"/>')
    el(f'<path d="M{x - 2.6},{y - 3.6} L{x + 3.6},{y} L{x - 2.6},{y + 3.6} Z" fill="{EQ_S}"/>')


def hx(x, y, w=16, h=30):
    rect(x, y, w, h, 'white', EQ_S, rx=1.5, sw=0.9)
    pts = ' '.join(f'{x + (3 if k % 2 == 0 else w - 3)},{y + 3 + k * (h - 6) / 5:.1f}' for k in range(6))
    el(f'<polyline points="{pts}" fill="none" stroke="{EQ_S}" stroke-width="0.9"/>')


def pipes(x0, x1, yc, yw):
    """Cold supply flows right (towards the IT load), warm return flows left (towards the tower)."""
    line([(x0, yc), (x1, yc)], BLUE, 1.7, 'a-cold')
    line([(x1, yw), (x0, yw)], RED, 1.7, 'a-warm')


el(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W / 100}in" height="{H / 100}in" viewBox="0 0 {W} {H}" '
   f'font-family="{FONT}">')
el('<defs>')
for name, c in (('a-dark', ARROW), ('a-cold', BLUE), ('a-warm', RED), ('a-heat', RED), ('a-teal', TEAL)):
    el(f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
       f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0.5 L10,5 L0,9.5 z" fill="{c}"/></marker>')
el('</defs>')
el(f'<rect width="{W}" height="{H}" fill="white"/>')

# ================================================================== (a) plant design, tower on the left
A0, A1 = 4, 210
rect(4, A0, W - 8, A1 - A0, PANEL_A, PANEL_A_S, rx=6)
text(14, 24, '(a) Plant design', S_TITLE, weight='bold')
YC, YW = 100, 122

# wet-bulb input
wx, wy = 14, 86
rect(wx, wy, 52, 30, tint(TEAL, 0.82), TEAL)
el(f'<path d="M{wx + 4},{wy + 21} C{wx + 12},{wy + 5} {wx + 19},{wy + 5} {wx + 26},{wy + 15} '
   f'S{wx + 40},{wy + 26} {wx + 48},{wy + 10}" fill="none" stroke="{TEAL}" stroke-width="1.3"/>')
text(wx, wy + 48, 'Wet-bulb', S_SMALL, weight='bold')
text(wx, wy + 60, 'Temperature', S_SMALL, weight='bold')
# cooling tower
tx, ty0, ty1 = 120, 74, 148
line([(wx + 55, wy + 15), (tx - 22, wy + 15)], TEAL, 1.3, 'a-teal')
el(f'<path d="M{tx - 19},{ty0} C{tx - 12},{ty0 + 27} {tx - 14},{ty0 + 42} {tx - 27},{ty1} L{tx + 27},{ty1} '
   f'C{tx + 14},{ty0 + 42} {tx + 12},{ty0 + 27} {tx + 19},{ty0} Z" fill="{EQ}" stroke="{EQ_S}" stroke-width="1"/>')
el(f'<ellipse cx="{tx}" cy="{ty0}" rx="19" ry="3.6" fill="white" stroke="{EQ_S}" stroke-width="1"/>')
text(tx, ty1 + 16, 'Cooling tower', S_BODY, 'middle')
tag(tx, ty0 - 16, 'Tower set-point')
# tower loop, economizers, facility loop
ex = 228
pipes(tx + 22, ex - 2, YC, YW)
text((tx + 22 + ex) / 2, YC - 10, 'Tower loop', S_BODY, 'middle')
hx(ex, 91, 18, 40)
text(ex + 9, 148, 'Economizers', S_BODY, 'middle')
ux0, uy0, uw, uh = 358, 54, 102, 100
pipes(ex + 20, ux0 - 2, YC, YW)
text((ex + 20 + ux0) / 2, YC - 10, 'Facility water loop', S_BODY, 'middle')
# CDU x5: heat exchanger (facility side) + 2 pumps (rack side)
for k in (4, 3, 2, 1):
    rect(ux0 + 3.5 * k, uy0 - 3.5 * k, uw, uh, '#fbfbfa', CARD_S, sw=0.8)
rect(ux0, uy0, uw, uh, 'white', CARD_S)
text(ux0 + 7, uy0 + 16, 'CDU', S_HEAD, weight='bold')
text(ux0 + uw - 7, uy0 + 16, '× 5', S_HEAD, 'end', 'bold', INK)
hx(ux0 + 12, uy0 + 28)
text(ux0 + 20, uy0 + 72, 'HX', S_SMALL, 'middle', color=INK)
pump(ux0 + 58, uy0 + 42)
pump(ux0 + 80, uy0 + 42)
text(ux0 + 69, uy0 + 66, '2 pumps', S_SMALL, 'middle', color=INK)
tag(ux0 + uw / 2, uy0 + uh - 13, 'Pump Δp')
tag(ux0 + uw / 2, uy0 + uh + 20, 'Supply fixed at 20 °C', fixed=True)
# rack loop and rack x3 (valves on the CDU side)
cx0, cy0, cw, ch = 500, 54, 108, 100
pipes(ux0 + uw + 16, cx0 - 2, YC, YW)
for k in (2, 1):
    rect(cx0 + 4 * k, cy0 - 4 * k, cw, ch, '#fbfbfa', CARD_S, sw=0.8)
rect(cx0, cy0, cw, ch, 'white', CARD_S)
text(cx0 + 7, cy0 + 16, 'Rack', S_HEAD, weight='bold')
text(cx0 + cw - 7, cy0 + 16, '× 3', S_HEAD, 'end', 'bold', INK)
heat = [tint(RED, 0.6)] * 3                 # one shade for all blade groups; light enough for black text
for g in range(3):
    gy = cy0 + 25 + g * 24
    vx, vy = cx0 + 14, gy + 8.5
    el(f'<path d="M{vx - 6.5},{vy - 4.5} L{vx + 6.5},{vy + 4.5} L{vx + 6.5},{vy - 4.5} L{vx - 6.5},{vy + 4.5} Z" '
       f'fill="white" stroke="{INK2}" stroke-width="0.9"/>')
    rect(cx0 + 27, gy, 74, 17, heat[g], rx=2)
    text(cx0 + 64, gy + 12, f'Blade group {g + 1}', S_SMALL, 'middle', color=INK)
tag(cx0 + cw / 2, cy0 + ch + 20, 'Valves split by power', fixed=True)
# IT heat load input
hx0, hy0 = 638, 86
for k in (2, 1):
    rect(hx0 + 3 * k, hy0 - 3 * k, 44, 30, tint(RED, 0.9), tint(RED, 0.4), sw=0.8)
rect(hx0, hy0, 44, 30, tint(RED, 0.8), RED)
tr = [(0, 20), (4, 16), (8, 18), (11, 7), (15, 9), (19, 6), (23, 19), (27, 17), (31, 10), (35, 11), (40, 5)]
el('<polyline points="' + ' '.join(f'{hx0 + 2 + a},{hy0 + 4 + b}' for a, b in tr) +
   f'" fill="none" stroke="{RED}" stroke-width="1.2" stroke-linejoin="round"/>')
text(hx0 + 50, hy0 + 48, 'IT heat load', S_SMALL, 'end', weight='bold')
line([(hx0 - 3, hy0 + 15), (cx0 + cw + 11, hy0 + 15)], RED, 1.3, 'a-heat')
# legend, one line
LG = 196
rect(14, LG - 8, 30, 16, AMBER, rx=8)                      # empty swatches, the meaning beside them
text(51, LG + 3.6, 'Set by a controller', S_BODY)
rect(170, LG - 8, 30, 16, 'white', CARD_S, rx=8, sw=0.9)
text(207, LG + 3.6, 'Fixed rule', S_BODY)

# ================================================================== (b) controller design
B0, B1 = 218, H - 4
rect(4, B0, W - 8, B1 - B0, PANEL_B, PANEL_B_S, rx=6)
text(14, B0 + 20, '(b) Controller design', S_TITLE, weight='bold')
BUS, BY, BH = B0 + 48, B0 + 60, 102
INBUS = BY + BH + 14

# inputs
chips = [('Wet-bulb', 'Now'), ('IT heat load', 'Last 60 min'), ('Plant sensors', 'Last 30 min')]
for i, (a, b) in enumerate(chips):
    y = BY + 2 + i * 34
    rect(14, y, 100, 28, 'white', CARD_S)
    text(20, y + 12, a, S_BODY, weight='bold')
    text(20, y + 23.5, b, S_SMALL, color=INK)
    if i == 0:                                   # wet-bulb: tower controller only
        line([(114, y + 14), (134, y + 14)], ARROW, 1.0, 'a-dark')
    else:                                        # load and sensors: every controller
        line([(114, y + 14), (122, y + 14)], ARROW, 1.0)
line([(122, BY + 2 + 34 + 14), (122, INBUS)], ARROW, 1.0)

# controllers: tower, CDU 1 in full, CDUs 2-5 as one stacked card
TX0, TW = 136, 150
C1X, C1W = 302, 172
SX, SW = 492, 160
centres = [TX0 + TW / 2, C1X + C1W / 2, SX + SW / 2]
line([(122, INBUS), (centres[-1], INBUS)], ARROW, 1.0)
for x in centres:
    line([(x, INBUS), (x, BY + BH + 2)], ARROW, 1.0, 'a-dark')
text(136, INBUS + 15, 'Each CDU controller reads only its own CDU; the tower reads the totals', S_SMALL, color=INK)

rect(TX0, BY, TW, BH, 'white', BLUE_D, sw=1.0)
bot(TX0 + 7, BY + 5)
text(TX0 + 27, BY + 17, 'Tower controller', S_HEAD, weight='bold')
text(TX0 + 8, BY + 40, 'Tower model (GRU)', S_BODY, color=INK)
text(TX0 + 8, BY + 56, 'Tries 10 tower offsets', S_BODY, color=INK)
tag(TX0 + TW / 2, BY + BH - 13, 'Tower set-point')

rect(C1X, BY, C1W, BH, 'white', BLUE_D, sw=1.0)
bot(C1X + 7, BY + 5)
text(C1X + 27, BY + 17, 'CDU 1 controller', S_HEAD, weight='bold')
ax, ay = C1X + 8, BY + 24
el(f'<path d="M{ax + 15},{ay + 14} L{ax + 37},{ay + 1} L{ax + 37},{ay + 9} Z" fill="{CTRL_C}"/>')
el(f'<polyline points="{ax},{ay + 14} {ax + 5},{ay + 11} {ax + 10},{ay + 15} {ax + 15},{ay + 13.5}" fill="none" '
   f'stroke="{INK2}" stroke-width="1"/>')
line([(ax + 15, ay + 13.5), (ax + 37, ay + 8)], BLUE_D, 1.2)
line([(ax + 15, ay + 13.5), (ax + 37, ay + 1.5)], BLUE_D, 0.9, dash='2,1.4')
text(ax + 43, ay + 7, 'Forecast (1D-CNN)', S_BODY, color=INK)
text(ax + 43, ay + 19, 'P50 and P90', S_BODY, color=INK)
text(C1X + 8, BY + 58, 'CDU model (GRU)', S_BODY, color=INK)
text(C1X + 8, BY + 72, 'Tries 5 Δp levels per offset', S_BODY, color=INK)
tag(C1X + C1W / 2, BY + BH - 13, 'Pump Δp')

for k in (2, 1):                                 # CDUs 2-5: stacked cards as in (a), clear of the bus above
    rect(SX + 4 * k, BY - 4 * k, SW, BH, '#fbfbfa', CARD_S, sw=0.8)
rect(SX, BY, SW, BH, 'white', BLUE_D, sw=1.0)
bot(SX + 7, BY + 5)
text(SX + 27, BY + 17, 'CDU 2–5 controllers', S_HEAD, weight='bold')
text(SX + 8, BY + 38, 'Same design as CDU 1', S_BODY, color=INK)
text(SX + 8, BY + 52, 'Each with its own forecast', S_SMALL, color=INK)
tag(SX + SW / 2, BY + BH - 13, 'Pump Δp')

# exchange bus
line([(centres[0], BUS), (centres[-1], BUS)], ARROW, 1.0)
for x in centres:
    line([(x, BUS), (x, BY - (8 if x == centres[-1] else 0))], ARROW, 1.0)
    el(f'<circle cx="{x:.1f}" cy="{BUS}" r="1.8" fill="{ARROW}"/>')
LBY = BUS - 7                                    # labels above the bus; drawn arrows at x-height middle
el(f'<text x="{centres[0] + 6}" y="{LBY}" font-size="{S_BODY}" fill="{INK}">Supply plans '
   f'<tspan font-style="italic">θ</tspan><tspan font-size="7.5" dy="2.2" font-style="italic">o</tspan></text>')
SUP_W = 88                                       # rendered width of the supply label
line([(centres[0] + 6 + SUP_W + 4, LBY - 3.5), (centres[0] + 6 + SUP_W + 26, LBY - 3.5)], ARROW, 1.2, 'a-dark')
el(f'<text x="{centres[-1] - 6}" y="{LBY}" font-size="{S_BODY}" text-anchor="end" fill="{INK}">Costs '
   f'<tspan font-style="italic">J</tspan><tspan font-size="7.5" dy="2.2" font-style="italic">c</tspan>'
   f'<tspan dy="-2.2">(</tspan><tspan font-style="italic">o</tspan><tspan>)</tspan></text>')
COST_W = 62                                      # rendered width of the cost label
line([(centres[-1] - 6 - COST_W - 4, LBY - 3.5), (centres[-1] - 6 - COST_W - 26, LBY - 3.5)], ARROW, 1.2, 'a-dark')

# note

el('</svg>')
from tmpc.paths import REPO_ROOT  # noqa: E402

if '--preview' in sys.argv:
    d = REPO_ROOT / 'figures' / 'previews' / 'overview_v2'
    svg, pdf = d / 'overview.svg', d / 'overview.pdf'
else:
    svg, pdf = REPO_ROOT / 'figures' / 'sources' / 'overview.svg', REPO_ROOT / 'figures' / 'overview.pdf'
svg.parent.mkdir(parents=True, exist_ok=True)
pdf.parent.mkdir(parents=True, exist_ok=True)
svg.write_text('\n'.join(out))
subprocess.run(['rsvg-convert', '-f', 'pdf', '-o', str(pdf), str(svg)], check=True)
if '--preview' in sys.argv:
    subprocess.run(['pdftoppm', '-png', '-r', '150', '-singlefile', str(pdf), str(pdf.with_suffix(''))], check=True)
print(f'-> {svg.relative_to(REPO_ROOT)}, {pdf.relative_to(REPO_ROOT)}')
