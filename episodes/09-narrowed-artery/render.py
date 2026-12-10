"""
Render the 1080x1080 video, cover and style options for episode 09 (narrowed artery).

Pulsing flow through a 2D channel narrowed by half (smooth cosine bump on both walls, one diameter long), last of five
beats, from the lattice Boltzmann runs in sten_lbm.py (128 cells across, Re = 150, Womersley number 3.76).
Top: blood as a simple (Newtonian) fluid. Middle: blood that thins under shear (Carreau, Cho & Kensey 1991).
Bottom: share of the beat during which the wall shear stress points backwards, along the lower wall.

Look: flow coloured by speed with soft relief shading and a glow on the jet; vessel wall with a fixed tissue texture;
the wall edge coloured by the local wall shear (forwards / backwards); flow paths as streamfunction contours at a
fixed spacing (closer lines = faster flow) plus a few levels inside the recirculation zones, with arrowheads where
each path crosses fixed stations, pointing along the local velocity.

Usage:
  python render.py --media ../media                                   (video and cover)
  python render.py --media ../media/options --style crimson --cover_only --cover_name A.png
"""
import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe                   # noqa: E402
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import LightSource, LinearSegmentedColormap, PowerNorm, to_rgb  # noqa: E402
from scipy.ndimage import gaussian_filter, map_coordinates  # noqa: E402

for up in Path(__file__).resolve().parents:           # shared style: the repository root holds style/
    if (up / 'style' / 'brand.py').exists():
        sys.path.insert(0, str(up)); break
    if (up / 'github' / 'flow-physics-in-simulation' / 'style').exists():
        sys.path.insert(0, str(up / 'github' / 'flow-physics-in-simulation')); break
from style import brand                               # noqa: E402
from style.brand import COPPER, FONT, SIZE, AUTHOR, rich, spaced  # noqa: E402
from style.logo import draw_badge, draw_mark, logo_axes  # noqa: E402

L = 0.06
_FB = FONT['sans'][1:]
TYPE = dict(label=['Jost Medium'] + _FB, strong=['Jost SemiBold'] + _FB, note=['Fraunces Text Italic'] + _FB,
            scale=1.08, lead=0.82, math='cm')                 # numbers and equations: Computer Modern
TITLE = ('What happens ', 'behind a narrowing?')
X0, X1 = -1.5, 6.0                                    # shown stretch, in diameters from the narrowest point
S_CLOSE, N = 0.5, 128                                 # share of the width closed at the throat; cells across
PERIOD_S = 1 / 1.2                                    # one beat at 72 per minute, seconds
PA_PER_UNIT = 10.5                                    # rho U^2 in Pa (D = 5 mm, U = 0.1 m/s)

DARK_PAGE = dict(page='#0a1324', ink='#f1f5f9', text='#e2e8f0', muted='#a3b1c6', frame='#24324a', dark=True)

STYLES = {
    'crimson': dict(DARK_PAGE, flow=['#12030a', '#3f0a1d', '#8c1630', '#d6403a', '#ff9a5a', '#ffe9c9'],
                    tissue='#2a1e2c', grain=0.18, line='#fff7ed', line_alpha=0.62, arrow='#ffffff', arrow_edge='#12030a',
                    fwd='#7dd3fc', back='#fde047', newt='#7dd3fc', carr='#fb923c', shade=0.5, bloom=0.5),
    'midnight': dict(DARK_PAGE, flow=['#050d22', '#0b2f55', '#0f5f87', '#1fa2b8', '#8ee3df', '#f2fffd'],
                     tissue='#24324d', grain=0.16, line='#f8fafc', line_alpha=0.6, arrow='#ffffff', arrow_edge='#050d22',
                     fwd='#a5f3fc', back='#ff4d8d', newt='#38bdf8', carr='#fb923c', shade=0.5, bloom=0.5),
    'ember': dict(DARK_PAGE, flow=['#14061f', '#4a1460', '#9b2763', '#e2583a', '#fbb040', '#fff1b0'],
                  tissue='#22324d', grain=0.16, line='#f8fafc', line_alpha=0.6, arrow='#ffffff', arrow_edge='#14061f',
                  fwd='#7dd3fc', back='#ff4d8d', newt='#7dd3fc', carr='#fbbf24', shade=0.5, bloom=0.55),
    'aurora': dict(DARK_PAGE, flow=['#060b26', '#1b1d5e', '#4b2a99', '#9b3fc0', '#f07cc0', '#ffe4f2'],
                   tissue='#1f2a44', grain=0.16, line='#f8fafc', line_alpha=0.6, arrow='#ffffff', arrow_edge='#060b26',
                   fwd='#67e8f9', back='#fde047', newt='#67e8f9', carr='#f472b6', shade=0.5, bloom=0.5),
}


def wall_y(x):
    """Lower wall height in D at x (in D from the throat); the upper wall mirrors it."""
    r = np.minimum(np.abs(x), 1.0)
    return 0.5 * S_CLOSE * 0.5 * (1 + np.cos(np.pi * r)) * (np.abs(x) < 1)


class Case:
    def __init__(self, path):
        f = np.load(path)
        x = f['x']
        i0, i1 = int(np.searchsorted(x, X0 - 1e-9)), int(np.searchsorted(x, X1 - 1e-9))
        self.x = x[i0:i1] + 0.5 / N
        self.y = f['y']
        self.ux = f['ux'][:, i0:i1].astype(np.float32)
        self.uy = f['uy'][:, i0:i1].astype(np.float32)
        self.t = f['t']
        self.n = len(self.t)
        self.phase = (self.t - np.floor(self.t[0]))
        xw = f['xw'] + 0.5 / N
        j0, j1 = int(np.searchsorted(xw, X0 - 1e-9)), int(np.searchsorted(xw, X1 - 1e-9))
        self.xw = xw[j0:j1]
        self.wss = f['wss'][:, :, j0:j1].astype(float) * PA_PER_UNIT
        allw = f['wss'][:, 0].astype(float)
        self.xw_all = xw
        self.back = (allw < 0).mean(0)                                         # share of the beat, lower wall
        Q = np.cumsum(self.ux, axis=2)[..., -1:] / N
        self.phi = (np.cumsum(self.ux, axis=2) - 0.5 * self.ux) / N / np.maximum(Q, 1e-6)   # 0 lower wall, 1 upper
        self.Q = Q[..., 0].mean(1)
        self.psi_min = float((np.cumsum(self.ux, axis=2) / N).min())


class Look:
    def __init__(self, st, shape):
        self.st = st
        self.cmap = LinearSegmentedColormap.from_list('flow', st['flow'])
        self.norm = PowerNorm(0.6, vmin=0, vmax=3.6)
        ny, nx = shape
        rng = np.random.default_rng(9)
        fine = gaussian_filter(rng.normal(size=shape), 0.8)
        fib = gaussian_filter(rng.normal(size=shape), (1.2, 14))                  # fibres along the vessel
        cloud = gaussian_filter(rng.normal(size=shape), 20)
        g = 0.3 * fine / fine.std() + 0.6 * fib / fib.std() + 0.6 * cloud / cloud.std()
        self.tissue = np.clip(np.array(to_rgb(st['tissue']))[None, None] * (1 + st['grain'] * g[..., None]), 0, 1)
        self.ls = LightSource(azdeg=315, altdeg=40)

    def flow_rgb(self, s):
        return self.cmap(self.norm(np.clip(s, 0, 3.6)))[..., :3]

    def __call__(self, speed, fluid):
        rgb = self.flow_rgb(speed)
        rgb = self.ls.shade_rgb(rgb, gaussian_filter(speed, 1.2), fraction=self.st['shade'], blend_mode='soft',
                                vert_exag=25, dx=1, dy=1)
        lum = np.clip((speed - 1.6) / 2.0, 0, 1)
        b = gaussian_filter(lum, 5)[..., None] * np.array(to_rgb(self.st['flow'][-2]))[None, None]
        rgb = 1 - (1 - rgb) * (1 - self.st['bloom'] * b)
        f = fluid[..., None]
        return np.clip(f * rgb + (1 - f) * self.tissue, 0, 1)


def polylines(path):
    if path.codes is None or len(path.vertices) == 0:
        return [path.vertices] if len(path.vertices) else []
    starts = np.nonzero(path.codes == 1)[0]
    return [path.vertices[i:j] for i, j in zip(starts, np.r_[starts[1:], len(path.vertices)])]


def glow(color, widths=(9, 5)):
    return [pe.Stroke(linewidth=widths[0], foreground=color, alpha=0.18),
            pe.Stroke(linewidth=widths[1], foreground=color, alpha=0.35), pe.Normal()]


def shadow(fig, rect, page_dark, spread=0.014, dy=0.006):
    x, y, w, h = rect
    ax = fig.add_axes([x - spread, y - spread - dy, w + 2 * spread, h + 2 * spread], zorder=0)
    ax.set_axis_off()
    ny, nx = 60, 400
    m = np.zeros((ny, nx))
    ky, kx = int(ny * spread / (h + 2 * spread)), int(nx * spread / (w + 2 * spread))
    m[ky:ny - ky, kx:nx - kx] = 1
    m = gaussian_filter(m, (ky / 2.2, kx / 2.2))
    rgba = np.zeros((ny, nx, 4)); rgba[..., 3] = m * (0.55 if page_dark else 0.22)
    ax.imshow(rgba, extent=[0, 1, 0, 1], aspect='auto', interpolation='bilinear')


class Vessel:
    """One stretch of the narrowed channel: flow image, flow paths with arrows, wall edges coloured by wall shear."""
    LEVELS = 0.06                                      # streamfunction spacing, in units of U D

    def __init__(self, fig, rect, C, st, look, psi_ref):
        self.C, self.st, self.look = C, st, look
        shadow(fig, rect, st['dark'])
        ax = self.ax = fig.add_axes(rect, zorder=2)
        ax.set_xlim(X0, X1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
        ax.patch.set_visible(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        X, Y = np.meshgrid(C.x, C.y)
        yl = wall_y(X)
        self.fluid = np.clip(np.minimum(Y - yl, 1 - yl - Y) * N + 0.5, 0, 1)      # anti-aliased wall
        self.im = ax.imshow(np.zeros(X.shape + (3,)), origin='lower', extent=[X0, X1, 0, 1], interpolation='bilinear',
                            aspect='auto')
        xs = np.linspace(X0, X1, 1200)
        self.edges = []
        for w, yy in enumerate((wall_y(xs), 1 - wall_y(xs))):
            pts = np.c_[xs, yy].reshape(-1, 1, 2)
            lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), linewidths=3.2, zorder=6,
                                capstyle='round')
            ax.add_collection(lc)
            self.edges.append((lc, xs))
        self.psi_ref = psi_ref
        self.lines = self.arrows = None

    def edge_colors(self, tau):
        """Forward shear: pale to bright 'fwd'; backward: 'back', fully lit from -0.05 Pa."""
        f, b = np.array(to_rgb(self.st['fwd'])), np.array(to_rgb(self.st['back']))
        dim = np.array(to_rgb(self.st['tissue'])) * 1.6
        a = np.clip(tau / 3.0, 0, 1)[:, None] ** 0.6
        cb = np.clip(-tau / 0.05, 0, 1)[:, None]
        c = (1 - a) * dim + a * f
        c = (1 - cb) * c + cb * b
        return np.c_[np.clip(c, 0, 1), np.ones(len(tau))]

    def update(self, k):
        C = self.C
        speed = np.hypot(C.ux[k], C.uy[k]).T
        self.im.set_data(self.look(speed, self.fluid))
        for w, (lc, xs) in enumerate(self.edges):
            tau = np.interp(xs, C.xw, C.wss[k, w])
            mid = 0.5 * (tau[:-1] + tau[1:])
            lc.set_color(self.edge_colors(mid))
        for a in (self.lines, self.arrows):
            if a is not None:
                a.remove()
        Q = C.Q[k]
        bulk = np.arange(1, 30) * self.LEVELS / Q
        bulk = bulk[bulk < 0.985]
        rec = np.array([0.12, 0.4, 0.75]) * self.psi_ref / Q                  # inside the recirculation zones
        lv = np.unique(np.r_[rec, bulk, 1 - rec[::-1]])
        phi = C.phi[k].T
        self.lines = self.ax.contour(C.x, C.y, phi, levels=lv, colors=[self.st['line']], linewidths=0.85,
                                     alpha=self.st['line_alpha'], linestyles='solid')
        self.lines.set_path_effects([pe.Stroke(linewidth=2.2, foreground=self.st['arrow_edge'], alpha=0.25),
                                     pe.Normal()])
        self.arrows = self.add_arrows(k, len(rec))

    def add_arrows(self, k, nrec):
        """Arrowheads where flow paths cross fixed stations (bulk lines every other level; all recirculation lines)."""
        C = self.C
        pts = []
        levels = np.asarray(self.lines.levels)
        nl = len(levels)
        for i, path in enumerate(self.lines.get_paths()):
            is_rec = i < nrec or i >= nl - nrec
            if not is_rec and i % 2:
                continue
            off = 0.0 if is_rec else 0.45 * ((i // 2) % 3)                   # staggered, so arrows do not stack
            stations = (0.62, 1.32, 2.02, 2.72) if is_rec else tuple(c + off for c in (-1.18, 2.12, 4.32))
            for poly in polylines(path):
                if len(poly) < 6:
                    continue
                for c0 in stations:
                    sx = poly[:, 0] - c0
                    for j in np.nonzero(np.sign(sx[:-1]) * np.sign(sx[1:]) < 0)[0]:
                        t = sx[j] / (sx[j] - sx[j + 1])
                        q = poly[j] + t * (poly[j + 1] - poly[j])
                        if all(np.hypot(*(q - r)) > 0.06 for r in pts):
                            pts.append(q)
        if not pts:
            return None
        P = np.array(pts)
        ij = [(P[:, 0] - C.x[0]) * N, P[:, 1] * N - 0.5]
        u = map_coordinates(C.ux[k], ij, order=1, mode='nearest')
        v = map_coordinates(C.uy[k], ij, order=1, mode='nearest')
        sp = np.hypot(u, v)
        ok = sp > 1e-6
        if not ok.any():
            return None
        P, d = P[ok], np.c_[u[ok], v[ok]] / sp[ok, None]
        nrm = np.c_[-d[:, 1], d[:, 0]]
        a, b, c = 0.075, 0.035, 0.040
        tris = np.stack([P + a * d, P - b * d + c * nrm, P - 0.3 * b * d, P - b * d - c * nrm], axis=1)
        pc = PolyCollection(tris, facecolors=self.st['arrow'], edgecolors=self.st['arrow_edge'], linewidths=0.6,
                            zorder=7)
        self.ax.add_collection(pc)
        return pc


class Chart:
    """Share of the beat with backward wall shear along the lower wall, both models."""

    def __init__(self, fig, rect, cases, st, fs=12.5):
        ax = self.ax = fig.add_axes(rect)
        ax.set_facecolor(st['page'])
        ax.set_xlim(X0, X1); ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels([r'$0\,\%$', r'$50\,\%$', r'$100\,\%$'])
        ax.set_xticks(range(-1, 7)); ax.set_xticklabels([f'${v}$' for v in range(-1, 7)])
        ax.tick_params(labelsize=fs - 0.5, colors=st['text'], length=0, pad=6)
        for nm, sp in ax.spines.items():
            sp.set_visible(nm == 'bottom'); sp.set_color(st['frame'])
        for yy in (0.5, 1.0):
            ax.axhline(yy, color=st['frame'], lw=0.8, zorder=0)
        ax.set_xlabel(r'Distance behind the narrowest point, in vessel widths $D$', fontsize=fs, color=st['text'],
                      fontfamily=TYPE['label'], labelpad=6)
        for C, col, lab in ((cases[0], st['newt'], 'simple fluid'), (cases[1], st['carr'], 'shear-thinning')):
            sel = (C.xw_all >= X0) & (C.xw_all <= X1)
            x, b = C.xw_all[sel], gaussian_filter(C.back[sel], 1.5)
            ax.fill_between(x, 0, b, color=col, alpha=0.08, lw=0)
            ax.plot(x, b, color=col, lw=2.6, path_effects=glow(col, (8, 5)), solid_capstyle='round')
            C.chart_end = b[-1]
        ax.text(X1 - 0.08, max(cases[0].chart_end, 0.06) + 0.07, 'simple fluid', ha='right', va='bottom', fontsize=fs + 0.5,
                color=st['newt'], fontfamily=TYPE['strong'])
        ax.text(X1 - 0.08, 0.035, 'shear-thinning', ha='right', va='bottom', fontsize=fs + 0.5, color=st['carr'],
                fontfamily=TYPE['strong'])
        ax.axvline(0, color=st['muted'], lw=0.8, ls=':', zorder=0)


def header(fig, st, sub):
    n0, fs = len(fig.texts), 12.5 * TYPE['scale']
    rich(fig, L, 0.940, [(spaced('FLOW PHYSICS IN SIMULATION') + '   ·   ' + spaced('Nº') + '  ', TYPE['strong'], fs,
                          COPPER), (r'$\mathbf{09}$', TYPE['strong'], fs * 1.08, COPPER)])
    for t in fig.texts[n0:]:
        t._noscale = True
    rich(fig, L, 0.872, [(TITLE[0], FONT['display'], SIZE['title'], st['ink']),
                         (TITLE[1], FONT['display_it'], SIZE['title'], COPPER)])
    fig.text(L, 0.832, sub, color=st['muted'], fontsize=SIZE['sub'], fontfamily=FONT['serif_it'])
    bw = 0.072; bh = bw * 1.48 / 1.96
    draw_badge(logo_axes(fig, [1 - L - bw, 0.958 - bh, bw, bh], kind='badge'), lw=0.55)


def footer(fig, st):
    fig.add_artist(plt.Line2D([L, 1 - L], [0.042, 0.042], color=st['frame'], lw=1))
    mh = 0.024; mw = mh * 1.66 / 1.18
    draw_mark(logo_axes(fig, [L, 0.010, mw, mh], kind='mark'), lw=0.45, light=st['dark'])
    fig.text(L + mw + 0.010, 0.016, AUTHOR, color=st['ink'], fontsize=13, fontfamily=TYPE['strong'])
    fig.text(1 - L, 0.016, r'$\mathrm{2D}$ lattice Boltzmann, pulsatile, Python', color=st['muted'], fontsize=12.5,
             ha='right', fontfamily=TYPE['note'])


def panel_title(fig, st, x, y, title, desc, col, size=15, dsize=12.5):
    n0, sc = len(fig.texts), TYPE['scale']
    fig.add_artist(plt.Line2D([x, x + 0.022], [y + 0.007, y + 0.007], color=col, lw=3, solid_capstyle='round',
                              path_effects=glow(col, (7, 4))))
    tw = rich(fig, x + 0.032, y, [(title, TYPE['strong'], size * sc, st['ink'])])
    if desc:
        fig.text(x + 0.032 + tw + 0.010, y, desc, fontsize=dsize * sc, color=st['muted'], va='baseline',
                 fontfamily=TYPE['note'])
    for t in fig.texts[n0:]:
        t._noscale = True


class Clock:
    """Inflow over one beat with a moving dot, and the time."""

    def __init__(self, fig, st, rect):
        ax = self.ax = fig.add_axes(rect)
        ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0.2, 1.75)
        p = np.linspace(0, 1, 300)
        ax.plot(p, 1 + 0.6 * np.cos(2 * np.pi * p), color=st['muted'], lw=1.0, alpha=0.6)
        ax.axhline(1.0, color=st['frame'], lw=0.8)
        self.trail, = ax.plot([], [], color=COPPER, lw=2.4, path_effects=glow(COPPER, (7, 4)))
        self.dot, = ax.plot([], [], 'o', ms=8, color=COPPER, mec=st['page'], mew=1.5)
        x, y, w, h = rect
        fig.text(x - 0.012, y + h * 0.5, 'inflow over\none heartbeat', fontsize=11.5, color=st['muted'], va='center',
                 ha='right', fontfamily=TYPE['note'], linespacing=1.1)
        self.t = fig.text(x + w, y + h + 0.008, '', fontsize=13, color=st['ink'], ha='right', va='bottom',
                          fontfamily=TYPE['strong'])

    def update(self, ph):
        p = np.linspace(0, ph, max(2, int(300 * ph)))
        self.trail.set_data(p, 1 + 0.6 * np.cos(2 * np.pi * p))
        self.dot.set_data([ph], [1 + 0.6 * np.cos(2 * np.pi * ph)])
        self.t.set_text(rf'$t = {ph * PERIOD_S:.2f}\ \mathrm{{s}}$')


def swatch(fig, x, y, w=0.040, h=0.022):
    ax = fig.add_axes([x, y - h / 2, w, h]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    return ax


def key(fig, y, st, look):
    fs = 12.5
    tx = dict(fontsize=fs, color=st['text'], va='center', fontfamily=TYPE['label'])
    x = L
    w = 0.22
    cax = fig.add_axes([x, y - 0.010, w, 0.020]); cax.set_axis_off()
    v = np.linspace(0, 3.6, 300)[None].repeat(8, 0)
    cax.imshow(look.flow_rgb(v), aspect='auto', extent=[0, 1, 0, 1])
    fig.text(x + w / 2, y + 0.022, 'flow speed', ha='center', va='bottom', fontsize=fs, color=st['ink'],
             fontfamily=TYPE['strong'])
    fig.text(x, y - 0.020, 'still', fontsize=fs - 1.5, color=st['muted'], va='top', fontfamily=TYPE['note'])
    fig.text(x + w, y - 0.020, r'$3.6\times$ mean', fontsize=fs - 1.5, color=st['muted'], va='top', ha='right',
             fontfamily=TYPE['note'])
    for xx, col, t1, t2 in ((L + 0.275, st['fwd'], 'wall shear', 'forwards'), (L + 0.47, st['back'], 'wall shear',
                                                                                  'backwards')):
        s = swatch(fig, xx, y)
        s.imshow(look.tissue[:20, :60], extent=[0, 1, 0, 1], aspect='auto')
        s.plot([0, 1], [0.62, 0.62], color=col, lw=3.2, solid_capstyle='butt', path_effects=glow(col, (7, 4)))
        fig.text(xx + 0.050, y + 0.008, t1, **tx)
        fig.text(xx + 0.050, y - 0.016, t2, fontsize=fs - 1.5, color=st['muted'], va='center', fontfamily=TYPE['note'])
    x = L + 0.67
    s = swatch(fig, x, y)
    s.imshow(look.flow_rgb(np.full((4, 8), 1.2)), extent=[0, 1, 0, 1], aspect='auto')
    s.plot([0.05, 0.95], [0.5, 0.5], color=st['line'], lw=1.0, alpha=st['line_alpha'])
    s.add_patch(plt.Polygon([[0.72, 0.5], [0.42, 0.88], [0.5, 0.5], [0.42, 0.12]], fc=st['arrow'],
                            ec=st['arrow_edge'], lw=0.7))
    fig.text(x + 0.050, y + 0.008, 'flow direction', **tx)
    fig.text(x + 0.050, y - 0.016, 'closer lines: faster', fontsize=fs - 1.5, color=st['muted'], va='center',
             fontfamily=TYPE['note'])


def scale_type(fig):
    if TYPE['scale'] == 1.0:
        return
    fams = {TYPE[k][0] for k in ('label', 'strong', 'note')}
    texts = list(fig.texts)
    for ax in fig.axes:
        texts += ax.texts + ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label]
    for t in texts:
        if not getattr(t, '_noscale', False) and t.get_fontfamily()[0] in fams:
            t.set_fontsize(t.get_fontsize() * TYPE['scale'])


def build(fig, cases, st):
    plt.rcParams.update({'mathtext.fontset': 'cm'})
    look = Look(st, (N, len(cases[0].x)))
    header(fig, st, 'Pulsing flow through a vessel narrowed by half. Same flow, two models of blood.')
    clock = Clock(fig, st, [1 - L - 0.24, 0.748, 0.24, 0.040])
    w = 1 - 2 * L
    h = w / (X1 - X0)
    psi_ref = min(c.psi_min for c in cases)
    vs = []
    for (yb, C, ttl, desc, col) in ((0.596, cases[0], 'Blood as a simple fluid', 'constant viscosity', st['newt']),
                                   (0.418, cases[1], 'Blood that thins under shear', 'thick when slow, thin when fast',
                                    st['carr'])):
        panel_title(fig, st, L, yb + h + 0.016, ttl, desc, col)
        vs.append(Vessel(fig, [L, yb, w, h], C, st, look, psi_ref))
    ch = Chart(fig, [L, 0.190, w, 0.140], cases, st)
    rich(fig, L, 0.350, [('Share of each beat the wall is dragged backwards', TYPE['strong'], 15 * TYPE['scale'],
                          st['ink'])])
    fig.texts[-1]._noscale = True
    key(fig, 0.088, st, look)
    footer(fig, st)
    scale_type(fig)

    def upd(k):
        for v in vs:
            v.update(k)
        clock.update(cases[0].phase[k])
    return upd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='run')
    ap.add_argument('--media', required=True)
    ap.add_argument('--style', default='midnight', choices=sorted(STYLES))
    ap.add_argument('--cover_only', action='store_true')
    ap.add_argument('--cover_phase', type=float, default=0.31)
    ap.add_argument('--cover_name', default='cover.png')
    ap.add_argument('--video_name', default='narrowed_artery.mp4')
    ap.add_argument('--beats', type=int, default=3)
    a = ap.parse_args()
    media = Path(a.media); media.mkdir(parents=True, exist_ok=True)
    brand.apply()
    st = STYLES[a.style]
    cases = [Case(Path(a.data) / f'pulse_{m}_N{N}.npz') for m in ('newtonian', 'carreau')]
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor=st['page'])
    upd = build(fig, cases, st)
    n = cases[0].n
    if not a.cover_only:
        w = imageio.get_writer(media / a.video_name, fps=24, codec='libx264', quality=8, pixelformat='yuv420p',
                               macro_block_size=8)
        for k in list(range(n)) * a.beats:
            upd(k)
            fig.canvas.draw()
            w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        w.close()
    kc = int(np.argmin(np.abs(cases[0].phase - a.cover_phase)))
    upd(kc)
    fig.savefig(media / a.cover_name, dpi=100, facecolor=st['page'])
    plt.close(fig)


if __name__ == '__main__':
    main()
