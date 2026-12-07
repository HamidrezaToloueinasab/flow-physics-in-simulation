"""
Render the 1080x1080 video, cover and layout options for episode 08 (melting wax).

A square block of solid wax at its melting point, heated from the left wall; the right wall is held at the melting point.
Left (or alone): heat conduction only, the exact Neumann solution (flat front at s = 2 lambda sqrt(Fo)).
Right: the 2D lattice Boltzmann run with buoyant flow in the melt (Ra = 1e6, Pr = 50, Ste = 0.1).
Colour: solid wax pale; melt coloured by temperature from the melting point to the hot wall; the melt front as a line;
flow paths in the melt as streamfunction contours at a fixed spacing (closer lines = faster flow).

Usage:
  python render.py --media ../media                                         (video and cover)
  python render.py --media ../media/options --layout pair --cover_only --cover_name A.png
"""
import argparse
import json
import sys
from math import sqrt
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from scipy.ndimage import zoom                        # noqa: E402
from scipy.special import erf                         # noqa: E402

for up in Path(__file__).resolve().parents:           # shared style: the repository root holds style/
    if (up / 'style' / 'brand.py').exists():
        sys.path.insert(0, str(up)); break
    if (up / 'github' / 'flow-physics-in-simulation' / 'style').exists():
        sys.path.insert(0, str(up / 'github' / 'flow-physics-in-simulation')); break
from style import brand                               # noqa: E402
from style.brand import INK, TEXT, MUTED, COPPER, FRAME, FONT, SIZE, AUTHOR, rich, spaced  # noqa: E402
from style.logo import draw_badge, draw_mark, logo_axes  # noqa: E402

from melt_lbm import neumann_lambda                   # noqa: E402

BG = '#ffffff'
L = 0.06
TITLE = ('Why does flow ', 'speed up melting?')
UP = 3                                                # display upsampling of the 128 x 128 frames

PALETTES = {
    'warm': dict(solid='#f3eee4', melt=['#f7cf72', '#ef9a45', '#d9572c', '#9b1d20'], hot='#b91c1c', cold='#7d9cbc',
                 front=INK, flow='white', flow_alpha=0.85, panel_edge=FRAME, conduction='#64748b', convection='#c2410c'),
    'night': dict(solid='#22324b', melt=['#ffd27a', '#ff9e4a', '#f2552c', '#b5172b'], hot='#ef4444', cold='#7dd3fc',
                  front='white', flow='#0b1f3a', flow_alpha=0.55, panel_edge='#0b1f3a', conduction='#64748b',
                  convection='#c2410c'),
}


class Data:
    def __init__(self, folder, Ste):
        f = np.load(Path(folder) / 'frames_N256.npz')
        self.Fo = f['Fo']
        self.T = f['T'].astype(np.float32)
        self.phi = f['phi'].astype(np.float32)
        u = f['u']
        self.n = len(self.Fo)
        m = self.T.shape[1]
        dy = 1.0 / m
        self.psi = np.cumsum(u, axis=2) * dy - 0.5 * u * dy          # psi_y = u, zero on the bottom wall
        self.psi_max = float(np.abs(self.psi * (self.phi > 0.5)).max())
        h = json.loads((Path(folder) / 'melt_N256.json').read_text())['history']
        self.hF = np.array([0.0] + [r['Fo'] for r in h])
        self.hL = np.array([0.0] + [r['liquid'] for r in h])
        self.lam = neumann_lambda(Ste)
        self.x = (np.arange(m) + 0.5) / m

    def liquid(self, Fo):
        return float(np.interp(Fo, self.hF, self.hL))

    def liquid_cond(self, Fo):
        return min(1.0, 2 * self.lam * sqrt(max(Fo, 0.0)))

    def fo_at(self, frac, cond=False):
        if cond:
            return (frac / (2 * self.lam)) ** 2
        return float(np.interp(frac, self.hL, self.hF))


class Colour:
    def __init__(self, pal):
        self.cmap = LinearSegmentedColormap.from_list('melt', pal['melt'])
        self.solid = np.array(to_rgb(pal['solid']))

    def __call__(self, T, phi):
        liq = self.cmap(np.clip(T, 0, 1))[..., :3]
        p = np.clip(phi, 0, 1)[..., None]
        return p * liq + (1 - p) * self.solid


class Cavity:
    """One square block with its walls. kind 'cond' (exact conduction-only solution) or 'conv' (simulation)."""

    def __init__(self, fig, rect, D, kind, pal, col, flow=True):
        self.D, self.kind, self.pal, self.col, self.flow = D, kind, pal, col, flow
        ax = self.ax = fig.add_axes(rect)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        m = D.T.shape[1] * UP
        self.xd = (np.arange(m) + 0.5) / m
        self.im = ax.imshow(np.zeros((m, m, 3)), origin='lower', extent=[0, 1, 0, 1], interpolation='bilinear')
        fw, fh = fig.get_size_inches()
        bw = 0.012                                                        # wall bar width (figure units)
        bh = bw * fw / fh
        x, y, w, h = rect
        fig.add_artist(plt.Rectangle((x - bw, y), bw, h, transform=fig.transFigure, color=pal['hot'], lw=0))
        fig.add_artist(plt.Rectangle((x + w, y), bw, h, transform=fig.transFigure, color=pal['cold'], lw=0))
        for yy in (y - bh * 0.5, y + h):
            fig.add_artist(plt.Rectangle((x - bw, yy), w + 2 * bw, bh * 0.5, transform=fig.transFigure,
                                         color='#c3ccd8', lw=0))
        self.front = None
        self.lines = None

    def update(self, k):
        D = self.D
        Fo = D.Fo[k]
        if self.kind == 'cond':
            s = D.liquid_cond(Fo)
            X = np.broadcast_to(self.xd[:, None], (len(self.xd), len(self.xd)))
            dx = self.xd[1] - self.xd[0]
            phi = np.clip((s - X) / dx + 0.5, 0, 1)
            T = 1 - erf(X / (2 * sqrt(Fo))) / erf(D.lam) if Fo > 0 else np.zeros_like(X)
            T = np.where(X < s, T, 0.0)
            self.im.set_data(self.col(T.T, phi.T))
            if self.front is None:
                self.front, = self.ax.plot([], [], color=self.pal['front'], lw=1.8)
            self.front.set_data([s, s], [0, 1]) if s > 0 else self.front.set_data([], [])
            return
        T = zoom(D.T[k], UP, order=1)
        phi = zoom(D.phi[k], UP, order=1)
        self.im.set_data(self.col(T.T, phi.T))
        for a in (self.front, self.lines):
            if a is not None:
                a.remove()
        self.front = self.lines = None
        if D.phi[k].max() > 0.5:
            self.front = self.ax.contour(D.x, D.x, D.phi[k].T, levels=[0.5], colors=[self.pal['front']],
                                         linewidths=1.8)
        if self.flow:
            psi = np.ma.masked_where(D.phi[k] < 0.5, D.psi[k])
            step = D.psi_max / 9
            lv = np.arange(-9, 10) * step
            lv = lv[lv != 0]
            if np.ma.count(psi) > 20 and np.abs(psi).max() > step:
                self.lines = self.ax.contour(D.x, D.x, psi.T, levels=lv, colors=[self.pal['flow']],
                                             linewidths=0.75, alpha=self.pal['flow_alpha'], linestyles='solid')


class Meter:
    """Horizontal melted-share bar under a panel."""

    def __init__(self, fig, rect, colour):
        ax = self.ax = fig.add_axes(rect)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, color='#eef2f6', lw=0))
        self.bar = ax.add_patch(plt.Rectangle((0, 0), 0, 1, color=colour, lw=0))
        x, y, w, h = rect
        self.txt = fig.text(x + w, y + h + 0.010, '', ha='right', va='bottom', fontsize=13, color=INK,
                            fontfamily=FONT['sans_semi'])
        fig.text(x, y + h + 0.010, 'Melted', ha='left', va='bottom', fontsize=12, color=MUTED,
                 fontfamily=FONT['sans_med'])

    def update(self, frac):
        self.bar.set_width(frac)
        self.txt.set_text(f'{100 * frac:.0f} %')


class Chart:
    """Melted share against time: with flow (simulation) and conduction only (exact), with the 50 % times."""

    def __init__(self, fig, rect, D, pal, fs=11.5):
        self.D, self.pal = D, pal
        ax = self.ax = fig.add_axes(rect)
        ax.set_xlim(0, 2.0); ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(['0 %', '50 %', '100 %'])
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.tick_params(labelsize=fs - 1, colors=TEXT, length=3, color=FRAME)
        for nm, sp in ax.spines.items():
            sp.set_visible(nm in ('left', 'bottom')); sp.set_color(FRAME)
        ax.axhline(0.5, color=FRAME, lw=0.8, zorder=0)
        ax.set_xlabel('Time,  Fo = κt / H²', fontsize=fs, color=TEXT)
        ax.set_ylabel('Melted share of the block', fontsize=fs, color=TEXT)
        F = np.linspace(0, 2, 400)
        ax.plot(F, [D.liquid_cond(f) for f in F], color=pal['conduction'], lw=1.0, ls=(0, (3, 2)), alpha=0.35)
        ax.plot(D.hF, D.hL, color=pal['convection'], lw=1.0, alpha=0.25)
        self.l_conv, = ax.plot([], [], color=pal['convection'], lw=2.4)
        self.l_cond, = ax.plot([], [], color=pal['conduction'], lw=2.2, ls=(0, (3, 2)))
        self.d_conv, = ax.plot([], [], 'o', ms=7, color=pal['convection'], mec='white', mew=1.2)
        self.d_cond, = ax.plot([], [], 'o', ms=7, color=pal['conduction'], mec='white', mew=1.2)
        ax.text(1.03, D.liquid(2.0), 'with flow\nin the melt', transform=ax.get_yaxis_transform(), fontsize=fs,
                color=pal['convection'], va='center', fontfamily=FONT['sans_semi'], linespacing=1.1)
        ax.text(1.03, D.liquid_cond(2.0), 'conduction\nonly', transform=ax.get_yaxis_transform(), fontsize=fs,
                color=pal['conduction'], va='center', fontfamily=FONT['sans_semi'], linespacing=1.1)
        self.f50 = (D.fo_at(0.5), D.fo_at(0.5, cond=True))
        self.marks = []
        for f50, c in zip(self.f50, (pal['convection'], pal['conduction'])):
            v = ax.plot([f50, f50], [0, 0.5], color=c, lw=0.9, ls=':', visible=False)[0]
            t = ax.text(f50, 0.04, f'Fo {f50:.2f}', ha='center', va='bottom', fontsize=fs - 1.5, color=c,
                        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none'), visible=False)
            self.marks.append((f50, v, t))
        r = self.f50[1] / self.f50[0]
        self.ratio = ax.annotate('', xy=(self.f50[1], 0.5), xytext=(self.f50[0], 0.5),
                                 arrowprops=dict(arrowstyle='<->', color=INK, lw=1.1, shrinkA=4, shrinkB=4),
                                 visible=False)
        self.ratio_t = ax.text(1.97, 0.20, f'half melted\n{r:.1f}× sooner with flow', ha='right', va='center',
                               fontsize=fs - 0.5, color=INK, fontfamily=FONT['sans_med'], linespacing=1.15,
                               visible=False)

    def update(self, k):
        D = self.D
        Fo = D.Fo[k]
        F = np.linspace(0, Fo, 200)
        self.l_conv.set_data(F, [D.liquid(f) for f in F])
        self.l_cond.set_data(F, [D.liquid_cond(f) for f in F])
        self.d_conv.set_data([Fo], [D.liquid(Fo)])
        self.d_cond.set_data([Fo], [D.liquid_cond(Fo)])
        for f50, v, t in self.marks:
            v.set_visible(Fo >= f50); t.set_visible(Fo >= f50)
        done = Fo >= self.f50[1]
        self.ratio.set_visible(done); self.ratio_t.set_visible(done)


def header(fig, sub):
    fig.text(L, 0.940, spaced('FLOW PHYSICS IN SIMULATION') + '   ·   ' + spaced('Nº 08'), color=COPPER,
             fontsize=12.5, fontfamily=FONT['sans_semi'])
    rich(fig, L, 0.872, [(TITLE[0], FONT['display'], SIZE['title'], INK),
                         (TITLE[1], FONT['display_it'], SIZE['title'], COPPER)])
    fig.text(L, 0.832, sub, color=MUTED, fontsize=SIZE['sub'], fontfamily=FONT['serif_it'])
    bw = 0.072; bh = bw * 1.48 / 1.96
    draw_badge(logo_axes(fig, [1 - L - bw, 0.958 - bh, bw, bh], kind='badge'), lw=0.55)


def footer(fig):
    fig.add_artist(plt.Line2D([L, 1 - L], [0.042, 0.042], color=FRAME, lw=1))
    mh = 0.024; mw = mh * 1.66 / 1.18
    draw_mark(logo_axes(fig, [L, 0.010, mw, mh], kind='mark'), lw=0.45)
    fig.text(L + mw + 0.010, 0.016, AUTHOR, color=INK, fontsize=13, fontfamily=FONT['sans_semi'])
    fig.text(1 - L, 0.016, '2D lattice Boltzmann with phase change, Python', color=MUTED, fontsize=12, ha='right',
             fontfamily=FONT['sans'])


def swatch(fig, x, y, w=0.034, h=0.020):
    ax = fig.add_axes([x, y - h / 2, w, h]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    return ax


def key(fig, y, pal, col, flow=True):
    """Graphical legend in one or two rows: walls, solid, melt colour bar, front, flow paths."""
    fs = 10.5
    x = L
    for yy, c, txt in ((y + 0.030, pal['hot'], 'hot wall'), (y + 0.004, pal['cold'], 'wall at the melting point'),
                       (y - 0.022, '#c3ccd8', 'insulated wall')):
        s = swatch(fig, x, yy, w=0.012, h=0.018)
        s.add_patch(plt.Rectangle((0, 0), 1, 1, color=c, lw=0))
        fig.text(x + 0.020, yy, txt, fontsize=fs, color=TEXT, va='center')
    x = L + 0.235
    s = swatch(fig, x, y + 0.022)
    s.add_patch(plt.Rectangle((0, 0), 1, 1, color=pal['solid'], ec=FRAME, lw=0.8))
    fig.text(x + 0.042, y + 0.022, 'solid wax', fontsize=fs, color=TEXT, va='center')
    s = swatch(fig, x, y - 0.012)
    s.add_patch(plt.Rectangle((0, 0), 1, 1, color=pal['solid'], ec=FRAME, lw=0.8))
    s.plot([0.5, 0.5], [0, 1], color=pal['front'], lw=1.8)
    fig.text(x + 0.042, y - 0.012, 'melt front', fontsize=fs, color=TEXT, va='center')
    x = L + 0.415
    w = 0.25
    cax = fig.add_axes([x, y + 0.012, w, 0.018])
    v = np.linspace(0, 1, 300)
    cax.imshow(col(v, np.ones_like(v))[None], aspect='auto', extent=[0, 1, 0, 1])
    cax.set_xticks([]); cax.set_yticks([])
    for sp in cax.spines.values():
        sp.set_visible(False)
    fig.text(x, y + 0.040, 'melt, coloured by temperature', fontsize=fs, color=INK, va='bottom',
             fontfamily=FONT['sans_med'])
    fig.text(x, y + 0.002, 'melting point', fontsize=fs - 1, color=MUTED, va='top')
    fig.text(x + w, y + 0.002, 'hot wall', fontsize=fs - 1, color=MUTED, va='top', ha='right')
    if flow:
        x = L + 0.705
        s = swatch(fig, x, y + 0.022)
        s.add_patch(plt.Rectangle((0, 0), 1, 1, color=col(np.array([0.6]), np.array([1.0]))[0], lw=0))
        for yy in (0.3, 0.7):
            s.plot([0, 1], [yy, yy], color=pal['flow'], lw=0.9, alpha=pal['flow_alpha'])
        fig.text(x + 0.042, y + 0.022, 'flow paths in the melt', fontsize=fs, color=TEXT, va='center')
        fig.text(x + 0.042, y - 0.006, 'closer lines: faster flow', fontsize=fs - 1, color=MUTED, va='center')


def panel_title(fig, x, y, title, desc, size=14.5, dsize=11):
    tw = rich(fig, x, y, [(title, FONT['sans_semi'], size, INK)])
    if desc:
        fig.text(x + tw + 0.008, y, desc, fontsize=dsize, color=MUTED, va='baseline')


def clock(fig, x, y):
    t = fig.text(x, y, '', fontsize=15, color=INK, ha='right', va='baseline', fontfamily=FONT['sans_semi'])
    fig.text(x, y - 0.026, 'time in units of H²/κ, the time heat takes to diffuse across the block', fontsize=10,
             color=MUTED, ha='right', va='baseline')
    return t


def build(fig, D, layout, pal):
    col = Colour(pal)
    header(fig, 'A block of wax heated from the left. Same block, same heating: conduction only, or with flow.')
    parts = []
    if layout == 'pair':                                              # A: two panels with meters
        w, y0 = 0.40, 0.25
        xs = (L + 0.012, 1 - L - 0.012 - w)
        t = clock(fig, 1 - L, 0.790)
        for x, kind, ttl, desc in ((xs[0], 'cond', 'Conduction only', 'the melt kept still'),
                                   (xs[1], 'conv', 'With flow in the melt', 'warm melt rises')):
            panel_title(fig, x - 0.012, y0 + w + 0.020, ttl, desc)
            c = Cavity(fig, [x, y0, w, w], D, kind, pal, col)
            m = Meter(fig, [x - 0.012, y0 - 0.060, w + 0.024, 0.016], pal['conduction' if kind == 'cond' else 'convection'])
            parts.append((c, m, kind))
        key(fig, 0.095, pal, col)

        def upd(k):
            Fo = D.Fo[k]
            for c, m, kind in parts:
                c.update(k)
                m.update(D.liquid_cond(Fo) if kind == 'cond' else D.liquid(Fo))
            t.set_text(f'Fo = κt / H² = {Fo:.2f}')
        return upd

    if layout == 'single':                                            # B: one block and the chart
        w, y0 = 0.47, 0.215
        x = L + 0.012
        panel_title(fig, x - 0.012, y0 + w + 0.020, 'With flow in the melt', 'warm melt rises, melts the top first')
        c = Cavity(fig, [x, y0, w, w], D, 'conv', pal, col)
        ch = Chart(fig, [0.64, y0 + 0.17, 0.215, 0.30], D, pal, fs=11)
        t = clock(fig, 1 - L, 0.790)
        key(fig, 0.095, pal, col)

        def upd(k):
            c.update(k); ch.update(k)
            t.set_text(f'Fo = κt / H² = {D.Fo[k]:.2f}')
        return upd

    # 'trio' (C): two panels on top, chart underneath
    w, y0 = 0.29, 0.42
    xs = (L + 0.075, 1 - L - 0.075 - w)
    t = clock(fig, 1 - L, 0.790)
    cs = []
    for x, kind, ttl, desc in ((xs[0], 'cond', 'Conduction only', 'melt kept still'),
                               (xs[1], 'conv', 'With flow in the melt', 'warm melt rises')):
        panel_title(fig, x - 0.012, y0 + w + 0.018, ttl, desc, size=13.5, dsize=10.5)
        cs.append(Cavity(fig, [x, y0, w, w], D, kind, pal, col))
    ch = Chart(fig, [L + 0.085, 0.19, 0.62, 0.175], D, pal, fs=11)
    key(fig, 0.075, pal, col)

    def upd(k):
        for c in cs:
            c.update(k)
        ch.update(k)
        t.set_text(f'Fo = κt / H² = {D.Fo[k]:.2f}')
    return upd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='run_melt')
    ap.add_argument('--media', required=True)
    ap.add_argument('--layout', default='trio', choices=['pair', 'single', 'trio'])
    ap.add_argument('--palette', default='warm', choices=sorted(PALETTES))
    ap.add_argument('--Ste', type=float, default=0.1)
    ap.add_argument('--cover_only', action='store_true')
    ap.add_argument('--cover_Fo', type=float, default=1.5)
    ap.add_argument('--cover_name', default='cover.png')
    ap.add_argument('--video_name', default='melting_wax.mp4')
    ap.add_argument('--every', type=int, default=1)
    a = ap.parse_args()
    media = Path(a.media); media.mkdir(parents=True, exist_ok=True)
    brand.apply()
    D = Data(a.data, a.Ste)
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor=BG)
    upd = build(fig, D, a.layout, PALETTES[a.palette])
    if not a.cover_only:
        w = imageio.get_writer(media / a.video_name, fps=30 / a.every, codec='libx264', quality=8,
                               pixelformat='yuv420p', macro_block_size=8)
        seq = [0] * 30 + list(range(D.n)) + [D.n - 1] * 75
        for k in seq[::a.every]:
            upd(k)
            fig.canvas.draw()
            w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        w.close()
    kc = int(np.argmin(np.abs(D.Fo - a.cover_Fo)))
    upd(kc)
    fig.savefig(media / a.cover_name, dpi=100, facecolor=BG)
    plt.close(fig)


if __name__ == '__main__':
    main()
