"""
Render the 1080x1080 video, cover and layout options for episode 06 (peristaltic pumping).

--data must hold tracers_phi*.npz and outline_phi*.npz (tracers.py) and fields.json (fields.py).
The chart's simulated points are computed once with stokes.py and kept in sweep.json.

Usage:
  python render.py --data run_video --media ../media                             (video and cover: gate layout)
  python render.py --data run_video --media ../media/options --layout stack --cover_only --cover_t 2.5 --cover_name A.png
"""
import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.patches import Polygon                # noqa: E402

for up in Path(__file__).resolve().parents:           # shared style: the repository root holds style/
    if (up / 'style' / 'brand.py').exists():
        sys.path.insert(0, str(up)); break
    if (up / 'github' / 'flow-physics-in-simulation' / 'style').exists():
        sys.path.insert(0, str(up / 'github' / 'flow-physics-in-simulation')); break
from style import brand                               # noqa: E402
from style.brand import INK, TEXT, MUTED, COPPER, FRAME, FONT, SIZE, AUTHOR, rich, spaced  # noqa: E402
from style.logo import draw_badge, draw_mark, logo_axes  # noqa: E402
from artstyles import ArtPanel, GLOW                   # noqa: E402

BG = '#ffffff'
FLUID = '#fbf7f1'
WALL, WALL_EDGE = '#e7b4a8', '#b9675a'
DYE = ('#0b1f3a', '#d9784a')                           # alternating stripes: where the fluid started
CASES = [(0.3, 'gentle squeeze'), (0.7, 'a pocket is trapped'), (0.95, 'nearly closing')]
L = 0.06
TITLE = ('How does a squeeze ', 'pump a fluid?')
SUB = 'Same wave, same speed, three squeeze depths'
NOTE = ('φ: squeeze depth, wave amplitude divided by the mean half-width (φ = 1: the walls touch).\n'
        'Dye stripes start straight and only mark where the fluid started.  - - -  edge of the trapped pocket.\n'
        'Net flow: share of what a squeeze that closes the channel would pump.')
YMAX = 2.25
STRIPES = 5                                           # stripes per wavelength


class Data:
    def __init__(self, data):
        self.tr = {}
        for phi, _ in CASES:
            d = np.load(data / f'tracers_phi{phi:g}.npz')
            o = np.load(data / f'outline_phi{phi:g}.npz')
            self.tr[phi] = dict(t=d['t'], X=d['X'], Y=d['Y'], x0=d['x0'], theta=float(d['theta']),
                                outline=[o[k] for k in o.files])
        self.lam = float(d['lam']); self.W = 2 * self.lam
        self.field = {phi: dict(np.load(data / f'field_phi{phi:g}.npz')) for phi, _ in CASES}
        self.t = self.tr[CASES[0][0]]['t']
        self.sweep = sweep(data, self.lam)


def sweep(data, lam):
    f = data / 'sweep.json'
    if f.exists():
        return json.loads(f.read_text())
    from stokes import Channel
    phis = np.round(np.arange(0.05, 0.976, 0.025), 3)
    out = dict(lam=lam, phi=phis.tolist(), theta=[Channel(p, lam, 96, 32).pumping_line()['theta0'] for p in phis])
    f.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- drawing helpers
def header(fig):
    fig.text(L, 0.940, spaced('FLOW PHYSICS IN SIMULATION') + '   ·   ' + spaced('Nº 06'), color=COPPER,
             fontsize=12.5, fontfamily=FONT['sans_semi'])
    rich(fig, L, 0.872, [(TITLE[0], FONT['display'], SIZE['title'], INK),
                         (TITLE[1], FONT['display_it'], SIZE['title'], COPPER)])
    fig.text(L, 0.832, SUB, color=MUTED, fontsize=SIZE['sub'], fontfamily=FONT['serif_it'])
    bw = 0.072; bh = bw * 1.48 / 1.96
    draw_badge(logo_axes(fig, [1 - L - bw, 0.958 - bh, bw, bh], kind='badge'), lw=0.55)


def footer(fig):
    fig.add_artist(plt.Line2D([L, 1 - L], [0.042, 0.042], color=FRAME, lw=1))
    mh = 0.024; mw = mh * 1.66 / 1.18
    draw_mark(logo_axes(fig, [L, 0.010, mw, mh], kind='mark'), lw=0.45)
    fig.text(L + mw + 0.010, 0.016, AUTHOR, color=INK, fontsize=13, fontfamily=FONT['sans_semi'])
    fig.text(1 - L, 0.016, '2D Stokes flow, spectral solver in Python', color=MUTED, fontsize=12, ha='right',
             fontfamily=FONT['sans'])


def panel_title(fig, x, y, phi, desc, size=17, dsize=12):
    w = rich(fig, x, y, [('φ', FONT['display_it'], size, INK), (f' = {phi:g}', FONT['display'], size, INK)])
    fig.text(x + w + 0.012, y, desc, fontsize=dsize, color=TEXT, va='baseline')


def time_text(fig, x, y, size=12.5):
    return fig.text(x, y, '', fontsize=size, color=INK, ha='right', va='baseline', fontfamily=FONT['sans_semi'])


STYLE = 'stripes'
WALLS = None
NOTES = {
    'glow': ('φ: squeeze depth, wave amplitude divided by the mean half-width (φ = 1: the walls touch).\n'
             'Net flow: share of what a squeeze that closes the channel would pump.'),
    'streamlines': ('φ: squeeze depth, wave amplitude divided by the mean half-width (φ = 1: the walls touch).\n'
                    'Lines: the flow as seen riding on the wave; copper loops circulate inside the trapped pocket.\n'
                    'Net flow: share of what a squeeze that closes the channel would pump.'),
}


def note():
    return NOTES.get(STYLE, NOTE)


def make_panel(fig, rect, D, phi, ms=1.2, fs=10):
    if STYLE == 'stripes':
        return Panel(fig, rect, D, phi, ms=ms, fs=fs)
    return ArtPanel(fig, rect, D, phi, STYLE, fs=fs, ymax=YMAX, ink=INK, font=FONT['sans_semi'], walls=WALLS)


class Panel:
    """Lab-frame channel, two wavelengths wide; dye tracers; walls; trapped-pocket outline."""

    def __init__(self, fig, rect, D, phi, ms=1.2, fs=10, readout=True):
        self.D, self.phi, self.tr = D, phi, D.tr[phi]
        self.ax = ax = fig.add_axes(rect)
        ax.set_xlim(0, D.W); ax.set_ylim(-YMAX, YMAX)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor(FLUID)
        for s in ax.spines.values():
            s.set_visible(False)
        band = np.floor(self.tr['x0'] / (D.lam / STRIPES)).astype(int) % 2
        self.cols = np.array([DYE[b] for b in band])
        self.sc = ax.scatter(self.tr['X'][0], self.tr['Y'][0], s=ms, color=self.cols, linewidths=0, rasterized=True,
                             zorder=2)
        self.xs = np.linspace(0, D.W, 600)
        self.top = Polygon(np.zeros((3, 2)), closed=True, fc=WALL, ec=WALL_EDGE, lw=1.0, zorder=4)
        self.bot = Polygon(np.zeros((3, 2)), closed=True, fc=WALL, ec=WALL_EDGE, lw=1.0, zorder=4)
        ax.add_patch(self.top); ax.add_patch(self.bot)
        self.lines = [ax.plot([], [], ls=(0, (2.5, 2)), color="white", lw=1.8, zorder=3)[0] for _ in range(16)]
        tag = dict(boxstyle='round,pad=0.3,rounding_size=0.5', fc='white', ec='none', alpha=0.9)
        ax.text(0.012, 0.5, 'wave  ⟶', transform=ax.transAxes, ha='left', va='center', color=INK, fontsize=fs,
                fontfamily=FONT['sans_semi'], bbox=tag, zorder=6)
        self.read = None
        if readout:
            self.read = ax.text(0.988, 0.5, '', transform=ax.transAxes, ha='right', va='center', color=INK,
                                fontsize=fs, fontfamily=FONT['sans_med'], bbox=tag, zorder=6)

    def update(self, k):
        D, phi, tr = self.D, self.phi, self.tr
        t = tr['t'][k]
        self.sc.set_offsets(np.column_stack([np.mod(tr['X'][k], D.W), tr['Y'][k]]))
        h = 1 + phi * np.sin(2 * np.pi * (self.xs - t) / D.lam)
        self.top.set_xy(np.vstack([np.column_stack([self.xs, h]), [[D.W, YMAX + 1], [0, YMAX + 1]]]))
        self.bot.set_xy(np.vstack([np.column_stack([self.xs, -h]), [[D.W, -YMAX - 1], [0, -YMAX - 1]]]))
        i = 0
        for seg in tr['outline']:
            for shift in (-2 * D.lam, -D.lam, 0.0, D.lam):
                for sgn in (1, -1):
                    if i < len(self.lines):
                        self.lines[i].set_data(seg[:, 0] + np.mod(t, D.lam) + shift, sgn * seg[:, 1])
                        i += 1
        for ln in self.lines[i:]:
            ln.set_data([], [])
        if self.read is not None:
            self.read.set_text(f'net flow {100 * tr["theta"]:.0f} %')


def flow_chart(fig, rect, D, fs=10):
    cx = fig.add_axes(rect)
    p = np.linspace(0, 0.999, 400)
    sw = D.sweep
    onset = 0.5912
    cx.axvspan(onset, 1, color=COPPER, alpha=0.10, lw=0)
    cx.text(onset + 0.012, 0.06, 'pocket\ntrapped', color=COPPER, fontsize=fs, fontfamily=FONT['sans_med'])
    cx.plot(p, 3 * p**2 / (2 + p**2), ls=(0, (3, 2.2)), color='#111827', lw=1.5, label='Long-wave theory')
    cx.plot(sw['phi'], sw['theta'], 'o', ms=4, color=MUTED, label=f'Simulation\n(wavelength {D.lam:g}× half-width)')
    for phi, _ in CASES:
        cx.plot([phi], [D.tr[phi]['theta']], 'o', ms=10, mfc=COPPER, mec='white', mew=1.5, zorder=5)
        cx.annotate(f'φ = {phi:g}', (phi, D.tr[phi]['theta']), xytext=(-12, 0), textcoords='offset points',
                    ha='right', va='center', fontsize=fs, color=INK, fontfamily=FONT['sans_med'],
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    cx.set_xlim(0, 1); cx.set_ylim(0, 1.02)
    cx.set_xlabel('Squeeze depth, φ', fontsize=fs, color=MUTED)
    cx.set_ylabel('Net flow, share of a full squeeze', fontsize=fs, color=MUTED)
    cx.tick_params(labelsize=fs, colors=TEXT, length=0)
    for sp in ('top', 'right'):
        cx.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        cx.spines[sp].set_color(FRAME)
    cx.grid(alpha=0.25)
    cx.legend(frameon=False, fontsize=fs - 1, loc='upper left', labelcolor=TEXT)
    return cx


def glow_key(fig, x, y):
    """Colour bar for the glow style (mean speed of each bit of fluid, in wave speeds) and the pocket-edge sample."""
    w, hb = 0.30, 0.016
    fig.text(x, y + hb + 0.012, 'Average speed of the fluid, in wave speeds', fontsize=10.5, color=INK,
             fontfamily=FONT['sans_med'], va='bottom')
    cax = fig.add_axes([x, y, w, hb])
    cax.imshow(np.linspace(0, 1, 256)[None, :], cmap=GLOW, aspect='auto', extent=[0, 1, 0, 1])
    cax.set_yticks([]); cax.set_xticks([0, 0.5, 1]); cax.set_xticklabels(['0', '0.5', '1'])
    cax.tick_params(labelsize=9.5, colors=TEXT, length=3, color=FRAME)
    tl = cax.get_xticklabels()
    tl[0].set_horizontalalignment('left'); tl[-1].set_horizontalalignment('right')   # keep the ends inside the margin
    for sp in cax.spines.values():
        sp.set_visible(False)
    fig.text(x, y - 0.034, 'falls behind', fontsize=9.5, color=MUTED, va='center')
    fig.text(x + w, y - 0.034, 'rides with the wave', fontsize=9.5, color=MUTED, va='center', ha='right')
    kx = x + w + 0.045
    kax = fig.add_axes([kx, y - 0.004, 0.075, hb + 0.008])
    kax.set_facecolor('#07111f'); kax.set_xticks([]); kax.set_yticks([])
    for sp in kax.spines.values():
        sp.set_visible(False)
    kax.plot([0.08, 0.92], [0.5, 0.5], ls=(0, (2.5, 2)), color='white', lw=1.7)
    kax.set_xlim(0, 1); kax.set_ylim(0, 1)
    fig.text(kx + 0.085, y + hb / 2, 'edge of the trapped pocket', fontsize=10, color=TEXT, va='center')


# ---------------------------------------------------------------- layouts
def build_stack(fig, D):
    """Option A: three wide channels stacked, net-flow readout on each."""
    header(fig)
    h = 0.158
    w = h * D.W / (2 * YMAX)
    ys = [0.610 - k * (h + 0.058) for k in range(3)]
    t_txt = time_text(fig, L + w, ys[0] + h + 0.012)
    panels = []
    for k, (phi, desc) in enumerate(CASES):
        panels.append(Panel(fig, [L, ys[k], w, h], D, phi, ms=1.6, fs=11))
        panel_title(fig, L, ys[k] + h + 0.012, phi, desc)
    fig.text(L, 0.090, NOTE, fontsize=10, color=TEXT, va='center', linespacing=1.5)
    footer(fig)
    return panels, lambda k: t_txt.set_text(f'Time: {D.t[k] / D.lam:.1f} wave periods')


def build_side(fig, D):
    """Option B: channels stacked on the left, net flow against squeeze depth on the right."""
    header(fig)
    w = 0.50
    h = 2 * YMAX / D.W * w
    ys = [0.640 - k * (h + 0.075) for k in range(3)]
    panels = []
    for k, (phi, desc) in enumerate(CASES):
        panels.append(make_panel(fig, [L, ys[k], w, h], D, phi, ms=0.9, fs=9))
        panel_title(fig, L, ys[k] + h + 0.010, phi, desc, size=15, dsize=11)
    x0 = L + w + 0.095
    fig.text(x0 - 0.06, 0.765, 'Net flow against squeeze depth', fontsize=12, color=INK, fontfamily=FONT['sans_semi'])
    flow_chart(fig, [x0, 0.240, 1 - L - x0 - 0.008, 0.495], D)
    t_txt = time_text(fig, L + w, 0.765, size=11.5)
    if STYLE == 'glow':
        glow_key(fig, L, 0.150)
        fig.text(L, 0.078, note(), fontsize=10, color=TEXT, va='center', linespacing=1.5)
    else:
        fig.text(L, 0.105, note(), fontsize=10, color=TEXT, va='center', linespacing=1.5)
    footer(fig)
    return panels, lambda k: t_txt.set_text(f'Time: {D.t[k] / D.lam:.1f} wave periods')


def build_hero(fig, D):
    """Option C: the trapping case large, the other two below, side by side."""
    header(fig)
    w = 1 - 2 * L
    hb = 2 * YMAX / D.W * w
    yb = 0.545
    panels = [None] * 3
    panels[1] = Panel(fig, [L, yb, w, hb], D, CASES[1][0], ms=1.8, fs=12)
    panel_title(fig, L, yb + hb + 0.012, *CASES[1], size=20, dsize=13)
    t_txt = time_text(fig, L + w, yb + hb + 0.012)
    gap = 0.03
    ws = (1 - 2 * L - gap) / 2
    hs = 2 * YMAX / D.W * ws
    for j, i in enumerate((0, 2)):
        x = L + j * (ws + gap)
        panels[i] = Panel(fig, [x, 0.300, ws, hs], D, CASES[i][0], ms=0.7, fs=9)
        panel_title(fig, x, 0.300 + hs + 0.010, *CASES[i], size=16, dsize=11)
    fig.text(L, 0.105, NOTE, fontsize=10, color=TEXT, va='center', linespacing=1.5)
    footer(fig)
    return panels, lambda k: t_txt.set_text(f'Time: {D.t[k] / D.lam:.1f} wave periods')


# ---------------------------------------------------------------- flow through a fixed gate
FWD, BACK = '#f0a63a', '#a46bff'                      # forward and backward flow through the gate
GATE_X = 10.0                                         # gate position in the window (lengths by a)
NOTE_GATE = ('φ: squeeze depth = wave amplitude ÷ mean half-width (φ = 1: the walls touch).\n'
             'Flow in %: 100 % = average channel width × wave speed, the average pumped by a squeeze that closes the channel.')


def gate_q(D, phi, t):
    """Flow through the fixed gate, per 2ac: exact by mass conservation, Theta + phi sin(2 pi (x_g - t) / lam)."""
    return D.tr[phi]['theta'] + phi * np.sin(2 * np.pi * (GATE_X - t) / D.lam)


class Gate:
    """White line across the channel at a fixed place, with an arrow for the flow through it."""

    def __init__(self, panel, D, phi):
        self.D, self.phi, self.ax = D, phi, panel.ax
        self.line, = self.ax.plot([], [], color='white', lw=1.6, zorder=5, solid_capstyle='butt')
        self.arrow = self.ax.annotate('', xy=(GATE_X, 0), xytext=(GATE_X, 0), zorder=7,
                                      arrowprops=dict(arrowstyle='-|>', lw=2.6, mutation_scale=16, color=FWD))

    def update(self, k):
        t = self.D.t[k]
        h = 1 + self.phi * np.sin(2 * np.pi * (GATE_X - t) / self.D.lam)
        self.line.set_data([GATE_X, GATE_X], [-h, h])
        q = gate_q(self.D, self.phi, t)
        L_ = 4.5 * q / 1.9                                        # arrow length: 1.9 (largest flow) -> 4.5a
        self.arrow.xy = (GATE_X + L_ / 2, 0.0)
        self.arrow.set_position((GATE_X - L_ / 2, 0.0))
        self.arrow.arrow_patch.set_color(FWD if q >= 0 else BACK)
        self.arrow.set_visible(abs(L_) > 0.15)


class Meter:
    """Flow through the gate against time, drawn as it happens: forward in gold, backward in violet."""

    def __init__(self, fig, rect, D, phi, fs=9, ylabel=True, xlabel=False, totals='right'):
        self.D, self.phi = D, phi
        ax = self.ax = fig.add_axes(rect)
        T = D.t[-1] / D.lam
        ax.set_xlim(0, T); ax.set_ylim(-0.35, 2.0)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(range(int(T) + 1)); ax.set_yticks([0, 1]); ax.set_yticklabels(['0 %', '100 %'])
        ax.tick_params(labelsize=fs, colors=TEXT, length=0)
        if not xlabel:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel('Time, wave periods', fontsize=fs, color=MUTED)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'):
            ax.spines[sp].set_color(FRAME)
        ax.grid(alpha=0.25)
        tt = np.linspace(0, D.t[-1], 1200)
        self.tt, self.qq = tt / D.lam, gate_q(D, phi, tt)
        self.fills = []
        self.cur, = ax.plot([], [], 'o', ms=5, color=INK, zorder=5)
        s = np.linspace(0, 1, 100001)[:-1]
        q = D.tr[phi]['theta'] + phi * np.sin(2 * np.pi * s)
        f, b = np.mean(np.maximum(q, 0)), np.mean(np.minimum(q, 0))
        if totals == 'right':
            x0, ha = 1.065, 'left'
            F, B = round(100 * f, 1), round(-100 * b, 1)                 # per wave, shares of a full squeeze
            ax.text(x0, 0.70, f'forward {F:.1f} %', transform=ax.transAxes, color='#b9741c', fontsize=fs + 0.5,
                    fontfamily=FONT['sans_semi'], ha=ha)
            ax.text(x0, 0.45, f'backward {B:.1f} %', transform=ax.transAxes, color='#7a48d6', fontsize=fs + 0.5,
                    fontfamily=FONT['sans_semi'], ha=ha)
            ax.text(x0, 0.20, f'net = {F:.1f} − {B:.1f}', transform=ax.transAxes, color=INK, fontsize=fs + 0.5,
                    fontfamily=FONT['sans_semi'], ha=ha)
            ax.text(x0, 0.02, f'      = {F - B:.1f} %', transform=ax.transAxes, color=INK, fontsize=fs + 0.5,
                    fontfamily=FONT['sans_semi'], ha=ha)

    def update(self, k):
        for fl in self.fills:
            fl.remove()
        n = int(np.searchsorted(self.tt, self.D.t[k] / self.D.lam, side='right'))
        x, q = self.tt[:max(n, 1)], self.qq[:max(n, 1)]
        self.fills = [self.ax.fill_between(x, 0, np.maximum(q, 0), color=FWD, lw=0, alpha=0.9),
                      self.ax.fill_between(x, 0, np.minimum(q, 0), color=BACK, lw=0, alpha=0.95)]
        self.cur.set_data([x[-1]], [q[-1]])


def build_gate_right(fig, D):
    """Option 1: channels on the left, each with its own gate meter on the right (theory chart moves to the comment)."""
    header(fig)
    w = 0.50
    h = 2 * YMAX / D.W * w
    ys = [0.640 - k * (h + 0.075) for k in range(3)]
    panels, extra = [], []
    x0 = L + w + 0.075
    wm = 1 - L - x0 - 0.135
    for k, (phi, desc) in enumerate(CASES):
        pnl = make_panel(fig, [L, ys[k], w, h], D, phi, ms=0.9, fs=9)
        panels.append(pnl); extra.append(Gate(pnl, D, phi))
        panel_title(fig, L, ys[k] + h + 0.010, phi, desc, size=15, dsize=11)
        extra.append(Meter(fig, [x0, ys[k], wm, h], D, phi, xlabel=(k == 2)))
    fig.text(x0 - 0.035, 0.765, 'Flow through the white gate', fontsize=12, color=INK, fontfamily=FONT['sans_semi'])
    fig.text(x0 - 0.035, 0.742, 'at each moment; totals per wave', fontsize=10, color=MUTED)
    t_txt = time_text(fig, L + w, 0.765, size=11.5)
    glow_key(fig, L, 0.150)
    fig.text(L, 0.078, NOTE_GATE, fontsize=10, color=TEXT, va='center', linespacing=1.5)
    footer(fig)

    def upd(k):
        for e in extra:
            e.update(k)
        t_txt.set_text(f'Time: {D.t[k] / D.lam:.1f} wave periods')
    return panels, upd


def build_gate_strip(fig, D):
    """Option 2: as layout B (theory chart kept), with a thin gate meter under each channel."""
    header(fig)
    w = 0.47
    h = 2 * YMAX / D.W * w
    hs = 0.040
    ys = [0.648 - k * (h + hs + 0.080) for k in range(3)]
    panels, extra = [], []
    for k, (phi, desc) in enumerate(CASES):
        pnl = make_panel(fig, [L, ys[k], w, h], D, phi, ms=0.9, fs=9)
        panels.append(pnl); extra.append(Gate(pnl, D, phi))
        panel_title(fig, L, ys[k] + h + 0.010, phi, desc, size=15, dsize=11)
        extra.append(Meter(fig, [L, ys[k] - hs - 0.006, w, hs], D, phi, fs=8, totals='right'))
    x0 = L + w + 0.205
    fig.text(x0 - 0.06, 0.765, 'Net flow against squeeze depth', fontsize=12, color=INK, fontfamily=FONT['sans_semi'])
    flow_chart(fig, [x0, 0.240, 1 - L - x0 - 0.008, 0.495], D)
    t_txt = time_text(fig, L + w, 0.765, size=11.5)
    glow_key(fig, L, 0.150)
    fig.text(L, 0.078, NOTE_GATE, fontsize=10, color=TEXT, va='center', linespacing=1.5)
    footer(fig)

    def upd(k):
        for e in extra:
            e.update(k)
        t_txt.set_text(f'Time: {D.t[k] / D.lam:.1f} wave periods')
    return panels, upd



LAYOUTS = dict(stack=build_stack, side=build_side, hero=build_hero, gate_right=build_gate_right,
               gate_strip=build_gate_strip)


def set_frame(panels, upd, k):
    for p in panels:
        p.update(k)
    upd(k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='run_video')
    ap.add_argument('--media', required=True)
    ap.add_argument('--layout', default='gate_right', choices=sorted(LAYOUTS))
    ap.add_argument('--cover_only', action='store_true')
    ap.add_argument('--cover_t', type=float, default=2.5, help='in wave periods')
    ap.add_argument('--cover_name', default='cover.png')
    ap.add_argument('--video_name', default='peristalsis.mp4')
    ap.add_argument('--every', type=int, default=1, help='use every n-th frame (quick previews)')
    ap.add_argument('--walls', default='muscle', choices=['rim', 'tissue', 'muscle'])
    ap.add_argument('--style', default='glow', choices=['stripes', 'marble', 'glow', 'tissue', 'streamlines'])
    a = ap.parse_args()
    global STYLE, WALLS
    STYLE, WALLS = a.style, a.walls
    data, media = Path(a.data), Path(a.media)
    media.mkdir(parents=True, exist_ok=True)
    brand.apply()
    D = Data(data)
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor=BG)
    panels, upd = LAYOUTS[a.layout](fig, D)
    if not a.cover_only:
        w = imageio.get_writer(media / a.video_name, fps=30 / a.every, codec='libx264', quality=8,
                               pixelformat='yuv420p', macro_block_size=8)
        seq = list(range(len(D.t))) + [len(D.t) - 1] * 60
        for k in seq[::a.every]:
            set_frame(panels, upd, k)
            fig.canvas.draw()
            w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        w.close()
    kc = int(np.argmin(np.abs(D.t / D.lam - a.cover_t)))
    set_frame(panels, upd, kc)
    fig.savefig(media / a.cover_name, dpi=100, facecolor=BG)
    plt.close(fig)


if __name__ == '__main__':
    main()
