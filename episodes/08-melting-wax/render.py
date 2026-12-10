"""
Render the 1080x1080 video, cover and style options for episode 08 (melting wax).

A square block of solid wax at its melting point, heated from the left; the right wall is held at the melting point.
Left: heat conduction only, the exact Neumann solution (flat front at s = 2 lambda sqrt(Fo)).
Right: the 2D lattice Boltzmann run with buoyant flow in the melt (Ra = 1e6, Pr = 50, Ste = 0.1).
Underneath: melted share of the block against time for both cases.

Look: melt coloured by temperature with soft relief shading and a glow on the hottest melt; solid wax with a fixed
crystalline texture; the melt front as a glowing line; flow paths in the melt as streamfunction contours at a fixed
spacing (closer lines = faster flow) with arrowheads where each path crosses the cavity's centre lines, pointing
along the local velocity.

Usage:
  python render.py --media ../media                                   (video and cover)
  python render.py --media ../media/options --style ember --cover_only --cover_name A.png
"""
import argparse
import json
import sys
from math import sqrt
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe                   # noqa: E402
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.colors import LightSource, LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.collections import PolyCollection     # noqa: E402
from matplotlib.patches import FancyBboxPatch         # noqa: E402
from scipy.ndimage import gaussian_filter, map_coordinates, zoom  # noqa: E402
from scipy.special import erf                         # noqa: E402

for up in Path(__file__).resolve().parents:           # shared style: the repository root holds style/
    if (up / 'style' / 'brand.py').exists():
        sys.path.insert(0, str(up)); break
    if (up / 'github' / 'flow-physics-in-simulation' / 'style').exists():
        sys.path.insert(0, str(up / 'github' / 'flow-physics-in-simulation')); break
from style import brand                               # noqa: E402
from style.brand import COPPER, FONT, SIZE, AUTHOR, rich, spaced  # noqa: E402
from style.logo import draw_badge, draw_mark, logo_axes  # noqa: E402

from melt_lbm import neumann_lambda                   # noqa: E402

L = 0.06
# Typography for everything except the title and subtitle: labels, emphasised labels, muted notes, and a size
# factor that evens out x-heights between families.
_FB = FONT['sans'][1:]
TYPE = dict(label=['Jost Medium'] + _FB, strong=['Jost SemiBold'] + _FB, note=['Fraunces Text Italic'] + _FB,
            scale=1.08, lead=0.82, math='cm')                 # numbers and equations: Computer Modern
TITLE = ('Why does flow ', 'speed up melting?')
UP = 3                                                # display upsampling of the 128 x 128 frames

LIGHT_PAGE = dict(page='#ffffff', ink='#0b1f3a', text='#1e293b', muted='#475569', frame='#d6dde6', dark=False)
DARK_PAGE = dict(page='#0a1324', ink='#f1f5f9', text='#e2e8f0', muted='#a3b1c6', frame='#24324a', dark=True)
EMBER = ['#2b0b3f', '#6a1b6e', '#b83266', '#ec6a3c', '#fbb040', '#fff1b0']

STYLES = {
    'ember': dict(LIGHT_PAGE, melt=EMBER, solid='#f1f4f8', grain=0.03, flow='#ffffff', flow_alpha=0.75,
                  arrow='#ffffff', arrow_edge='#2b0b3f', front='#fde047', glow='#fde047', hot='#ff5a1f', cold='#60a5fa',
                  ins='#cbd5e1', conv='#c2410c', cond='#64748b', shade=0.55, bloom=0.45),
    'midnight': dict(DARK_PAGE, melt=EMBER, solid='#22324d', grain=0.16, flow='#f8fafc', flow_alpha=0.7,
                     arrow='#ffffff', arrow_edge='#0a1324', front='#fde68a', glow='#fbbf24', hot='#ff5a1f', cold='#38bdf8',
                     ins='#334155', conv='#fb923c', cond='#94a3b8', shade=0.55, bloom=0.6),
    'icelava': dict(LIGHT_PAGE, melt=['#4a0808', '#9c1518', '#d93a1c', '#f47b20', '#ffc857', '#fff3c4'],
                    solid='#d3e6f6', grain=0.10, flow='#fff7ed', flow_alpha=0.8, arrow='#ffffff',
                    arrow_edge='#4a0808', front='#ffffff', glow='#38bdf8', hot='#ef4444', cold='#0ea5e9', ins='#cbd5e1',
                    conv='#dc2626', cond='#0369a1', shade=0.6, bloom=0.4),
    'copper': dict(LIGHT_PAGE, melt=['#24150e', '#5c3119', '#9a5a2c', '#c98a4b', '#e9be86', '#fbeacb'],
                   solid='#f5efe4', grain=0.07, flow='#fffaf0', flow_alpha=0.75, arrow='#fffaf0', arrow_edge='#24150e',
                   front='#0b1f3a', glow='#b87333', hot='#b45309', cold='#64748b', ins='#d6d3d1',
                   conv='#b45309', cond='#64748b', shade=0.55, bloom=0.3),
}


class Data:
    def __init__(self, folder, Ste):
        f = np.load(Path(folder) / 'frames_N256.npz')
        self.Fo = f['Fo']
        self.T = f['T'].astype(np.float32)
        self.phi = f['phi'].astype(np.float32)
        self.u = f['u']
        self.v = f['v']
        self.n = len(self.Fo)
        m = self.T.shape[1]
        dy = 1.0 / m
        self.psi = np.cumsum(self.u, axis=2) * dy - 0.5 * self.u * dy          # psi_y = u, zero on the bottom wall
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


class Look:
    """Field -> image: melt colour with relief shading and glow, textured solid."""

    def __init__(self, st, m):
        self.st = st
        self.cmap = LinearSegmentedColormap.from_list('melt', st['melt'])
        rng = np.random.default_rng(8)
        fine = gaussian_filter(rng.normal(size=(m, m)), 0.8)
        mottle = gaussian_filter(rng.normal(size=(m, m)), 7)
        cloud = gaussian_filter(rng.normal(size=(m, m)), 22)
        g = 0.25 * fine / fine.std() + 0.7 * mottle / mottle.std() + 0.8 * cloud / cloud.std()
        sheen = np.linspace(-0.5, 0.5, m)[:, None] * np.ones((1, m))          # lighter towards the top (rows = y)
        self.solid = np.clip(np.array(to_rgb(st['solid']))[None, None]
                             * (1 + st['grain'] * (g[..., None] / 2 + 0.35 * sheen[..., None])), 0, 1)
        self.ls = LightSource(azdeg=315, altdeg=40)

    def melt_rgb(self, T):
        return self.cmap(np.clip(T, 0, 1))[..., :3]

    def __call__(self, T, phi):
        """T, phi as images (rows = y)."""
        liq = self.melt_rgb(T)
        if self.st['shade'] > 0:
            liq = self.ls.shade_rgb(liq, gaussian_filter(T, 1.0), fraction=self.st['shade'], blend_mode='soft',
                                    vert_exag=60, dx=1, dy=1)
        p = np.clip(phi, 0, 1)[..., None]
        rgb = p * liq + (1 - p) * self.solid
        if self.st['bloom'] > 0:                                               # glow of the hottest melt
            lum = np.clip((T - 0.55) / 0.45, 0, 1) * np.clip(phi, 0, 1)
            b = gaussian_filter(lum, 6)[..., None] * np.array(to_rgb(self.st['melt'][-2]))[None, None]
            rgb = 1 - (1 - rgb) * (1 - self.st['bloom'] * b)
        return np.clip(rgb, 0, 1)


def polylines(path):
    """Split a contour path into its pieces at MOVETO codes (raw vertices, no simplification)."""
    if path.codes is None or len(path.vertices) == 0:
        return [path.vertices] if len(path.vertices) else []
    starts = np.nonzero(path.codes == 1)[0]
    return [path.vertices[i:j] for i, j in zip(starts, np.r_[starts[1:], len(path.vertices)])]


def glow(color, widths=(9, 5)):
    return [pe.Stroke(linewidth=widths[0], foreground=color, alpha=0.18),
            pe.Stroke(linewidth=widths[1], foreground=color, alpha=0.35), pe.Normal()]


def shadow(fig, rect, page_dark, spread=0.018, dy=0.008):
    """Soft drop shadow under a panel (static)."""
    x, y, w, h = rect
    ax = fig.add_axes([x - spread, y - spread - dy, w + 2 * spread, h + 2 * spread], zorder=0)
    ax.set_axis_off()
    n = 200
    mask = np.zeros((n, n))
    k = int(n * spread / (w + 2 * spread))
    mask[k:n - k, k:n - k] = 1
    mask = gaussian_filter(mask, k / 2.2)
    rgba = np.zeros((n, n, 4))
    rgba[..., 3] = mask * (0.55 if page_dark else 0.22)
    ax.imshow(rgba, extent=[0, 1, 0, 1], interpolation='bilinear')


class Cavity:
    """One square block with its walls. kind 'cond' (exact conduction-only solution) or 'conv' (simulation)."""

    def __init__(self, fig, rect, D, kind, st, look, labels=True):
        self.D, self.kind, self.st, self.look = D, kind, st, look
        shadow(fig, rect, st['dark'])
        ax = self.ax = fig.add_axes(rect, zorder=2)
        ax.patch.set_visible(False)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        m = D.T.shape[1] * UP
        self.xd = (np.arange(m) + 0.5) / m
        self.im = ax.imshow(np.zeros((m, m, 3)), origin='lower', extent=[0, 1, 0, 1], interpolation='bilinear')
        clip = FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=0.035', transform=ax.transAxes,
                              fc='none', ec='none')
        ax.add_patch(clip)
        self.im.set_clip_path(clip)
        fw, fh = fig.get_size_inches()
        x, y, w, h = rect
        bw = 0.010
        gw = 0.030                                                            # hot wall with a soft glow
        gax = fig.add_axes([x - 0.002 - bw - gw, y, gw, h], zorder=1); gax.set_axis_off()
        prof = np.exp(-((1 - np.linspace(0, 1, 64)) / 0.35) ** 2)
        yy = np.sin(np.linspace(0, np.pi, 64)) ** 0.3
        rgba = np.zeros((64, 64, 4)); rgba[..., :3] = to_rgb(st['hot'])
        rgba[..., 3] = 0.45 * prof[None, :] * yy[:, None]
        gax.imshow(rgba, extent=[0, 1, 0, 1], aspect='auto', interpolation='bilinear')
        fig.add_artist(FancyBboxPatch((x - bw - 0.002, y + 0.004), bw, h - 0.008, transform=fig.transFigure,
                                      boxstyle='round,pad=0,rounding_size=0.004', fc=st['hot'], ec='none', zorder=3))
        fig.add_artist(FancyBboxPatch((x + w + 0.002, y + 0.004), bw, h - 0.008, transform=fig.transFigure,
                                      boxstyle='round,pad=0,rounding_size=0.004', fc=st['cold'], ec='none', zorder=3))
        if labels:
            lab = dict(fontsize=11, fontfamily=TYPE['strong'], rotation=90, va='center', ha='center')
            fig.text(x - 0.046, y + h / 2, spaced('HOT WALL'), color=st['hot'], **lab)
            fig.text(x + w + 0.026, y + h / 2, spaced('MELTING POINT'), color=st['cold'], **lab)
        self.front = self.lines = self.arrows = None

    def update(self, k):
        D, st = self.D, self.st
        Fo = D.Fo[k]
        if self.kind == 'cond':
            s = D.liquid_cond(Fo)
            X = np.broadcast_to(self.xd[None, :], (len(self.xd), len(self.xd)))   # rows = y
            dx = self.xd[1] - self.xd[0]
            phi = np.clip((s - X) / dx + 0.5, 0, 1)
            T = 1 - erf(X / (2 * sqrt(Fo))) / erf(D.lam) if Fo > 0 else np.zeros_like(X)
            T = np.where(X < s, T, 0.0)
            self.im.set_data(self.look(T, phi))
            if self.front is None:
                self.front, = self.ax.plot([], [], color=st['front'], lw=1.8, path_effects=glow(st['glow']))
            self.front.set_data([s, s], [0, 1]) if s > 0.004 else self.front.set_data([], [])
            return
        T = zoom(D.T[k], UP, order=1).T
        phi = zoom(D.phi[k], UP, order=1).T
        self.im.set_data(self.look(T, phi))
        for a in (self.front, self.lines, self.arrows):
            if a is not None:
                a.remove()
        self.front = self.lines = self.arrows = None
        if D.phi[k].max() > 0.5:
            self.front = self.ax.contour(D.x, D.x, D.phi[k].T, levels=[0.5], colors=[st['front']], linewidths=1.8)
            self.front.set_path_effects(glow(st['glow']))
        psi = np.ma.masked_where(D.phi[k] < 0.5, D.psi[k])
        step = D.psi_max / 9
        lv = np.arange(-9, 10) * step
        lv = lv[lv != 0]
        if np.ma.count(psi) > 20 and np.abs(psi).max() > step:
            self.lines = self.ax.contour(D.x, D.x, psi.T, levels=lv, colors=[st['flow']], linewidths=0.9,
                                         alpha=st['flow_alpha'], linestyles='solid')
            self.lines.set_path_effects([pe.Stroke(linewidth=2.4, foreground=st['arrow_edge'], alpha=0.22),
                                         pe.Normal()])
            self.arrows = self.add_arrows(k)

    def add_arrows(self, k):
        """Arrowheads on every third flow path (fixed streamfunction levels, so the choice never changes between
        frames) where it crosses the fixed lines x = 0.3, x = 0.7 and y = 0.5, pointing along the local velocity."""
        D = self.D
        pts = []
        step = D.psi_max / 9
        pairs = sorted(zip(self.lines.get_paths(), np.asarray(self.lines.levels) / step), key=lambda q: abs(q[1]))
        for path, lev in pairs:
            if int(round(abs(lev))) not in (2, 5, 8):
                continue
            for poly in polylines(path):
                if len(poly) < 8 or np.sum(np.hypot(*np.diff(poly, axis=0).T)) < 0.2:
                    continue
                for ax_i, c0 in ((0, 0.3013), (0, 0.7013), (1, 0.5013)):       # off the grid lines
                    sx = poly[:, ax_i] - c0
                    for i in np.nonzero(np.sign(sx[:-1]) * np.sign(sx[1:]) < 0)[0]:
                        t = sx[i] / (sx[i] - sx[i + 1])
                        q = poly[i] + t * (poly[i + 1] - poly[i])
                        if all(np.hypot(*(q - r)) > 0.035 for r in pts):           # outer paths first win
                            pts.append(q)
        if not pts:
            return None
        P = np.array(pts)
        m = D.u.shape[1]
        ij = [P[:, 0] * m - 0.5, P[:, 1] * m - 0.5]
        u = map_coordinates(D.u[k], ij, order=1, mode='nearest')
        v = map_coordinates(D.v[k], ij, order=1, mode='nearest')
        sp = np.hypot(u, v)
        ok = sp > 1e-9
        if not ok.any():
            return None
        P, d = P[ok], np.c_[u[ok], v[ok]] / sp[ok, None]
        n = np.c_[-d[:, 1], d[:, 0]]
        a, b, c = 0.020, 0.010, 0.012                                          # tip, back, half width
        tris = np.stack([P + a * d, P - b * d + c * n, P - 0.3 * b * d, P - b * d - c * n], axis=1)
        pc = PolyCollection(tris, facecolors=self.st['arrow'], edgecolors=self.st['arrow_edge'], linewidths=0.7,
                            zorder=5)
        self.ax.add_collection(pc)
        return pc


class Chart:
    """Melted share against time: with flow (simulation) and conduction only (exact), with the 50 % times."""

    def __init__(self, fig, rect, D, st, fs=12.5):
        self.D, self.st = D, st
        ax = self.ax = fig.add_axes(rect)
        ax.set_facecolor(st['page'])
        ax.set_xlim(0, 2.0); ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels([r'$0\,\%$', r'$50\,\%$', r'$100\,\%$'])
        ax.set_xticks([0, 0.5, 1, 1.5, 2]); ax.set_xticklabels([f'${v:.1f}$' for v in (0, 0.5, 1, 1.5, 2)])
        ax.tick_params(labelsize=fs - 0.5, colors=st['text'], length=0, pad=6)
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontfamily(TYPE['label'])
        for nm, sp in ax.spines.items():
            sp.set_visible(nm == 'bottom'); sp.set_color(st['frame'])
        for yy in (0.5, 1.0):
            ax.axhline(yy, color=st['frame'], lw=0.8, zorder=0)
        ax.set_xlabel(r'Time,  $\mathrm{Fo} = \kappa t\,/\,H^2$', fontsize=fs, color=st['text'], fontfamily=TYPE['label'], labelpad=6)
        ax.set_ylabel('Melted share', fontsize=fs, color=st['text'], fontfamily=TYPE['label'], labelpad=8)
        F = np.linspace(0, 2, 400)
        self.Fc = F
        self.cc = np.array([D.liquid_cond(f) for f in F])
        self.cv = np.array([D.liquid(f) for f in F])
        ax.plot(F, self.cc, color=st['cond'], lw=1.0, ls=(0, (3, 2)), alpha=0.35)
        ax.plot(F, self.cv, color=st['conv'], lw=1.0, alpha=0.3)
        self.fill = None
        self.l_conv, = ax.plot([], [], color=st['conv'], lw=2.8, path_effects=glow(st['conv'], (8, 5)),
                               solid_capstyle='round')
        self.l_cond, = ax.plot([], [], color=st['cond'], lw=2.4, ls=(0, (3, 2)))
        self.d_conv, = ax.plot([], [], 'o', ms=9, color=st['conv'], mec=st['page'], mew=1.6)
        self.d_cond, = ax.plot([], [], 'o', ms=9, color=st['cond'], mec=st['page'], mew=1.6)
        ax.text(1.03, D.liquid(2.0), 'with flow\nin the melt', transform=ax.get_yaxis_transform(), fontsize=fs + 0.5,
                color=st['conv'], va='center', fontfamily=TYPE['strong'], linespacing=1.1 * TYPE['lead'])
        ax.text(1.03, D.liquid_cond(2.0), 'conduction\nonly', transform=ax.get_yaxis_transform(), fontsize=fs + 0.5,
                color=st['cond'], va='center', fontfamily=TYPE['strong'], linespacing=1.1 * TYPE['lead'])
        self.f50 = (D.fo_at(0.5), D.fo_at(0.5, cond=True))
        self.marks = []
        for f50, c in zip(self.f50, (st['conv'], st['cond'])):
            v = ax.plot([f50, f50], [0, 0.5], color=c, lw=1.0, ls=':', visible=False)[0]
            t = ax.text(f50, 0.05, rf'$\mathrm{{Fo}} = {f50:.2f}$', ha='center', va='bottom', fontsize=fs - 1, color=c,
                        fontfamily=TYPE['strong'],
                        bbox=dict(boxstyle='round,pad=0.25', fc=st['page'], ec='none'), visible=False)
            self.marks.append((f50, v, t))
        r = self.f50[1] / self.f50[0]
        self.ratio = ax.annotate('', xy=(self.f50[1], 0.5), xytext=(self.f50[0], 0.5),
                                 arrowprops=dict(arrowstyle='<->', color=st['ink'], lw=1.3, shrinkA=6, shrinkB=6),
                                 visible=False)
        self.ratio_t = ax.text(1.97, 0.31, 'half melted\n' + rf'${r:.1f}{{\times}}$ sooner with flow', ha='right', va='center',
                               fontsize=fs + 0.5, color=st['ink'], fontfamily=TYPE['strong'], linespacing=1.2 * TYPE['lead'],
                               visible=False)

    def update(self, k):
        D = self.D
        Fo = D.Fo[k]
        sel = self.Fc <= Fo
        F = np.r_[self.Fc[sel], Fo]
        cv = np.r_[self.cv[sel], D.liquid(Fo)]
        cc = np.r_[self.cc[sel], D.liquid_cond(Fo)]
        self.l_conv.set_data(F, cv)
        self.l_cond.set_data(F, cc)
        if self.fill is not None:
            self.fill.remove()
        self.fill = self.ax.fill_between(F, cc, cv, color=self.st['conv'], alpha=0.14, lw=0, zorder=1)
        self.d_conv.set_data([Fo], [D.liquid(Fo)])
        self.d_cond.set_data([Fo], [D.liquid_cond(Fo)])
        for f50, v, t in self.marks:
            v.set_visible(Fo >= f50); t.set_visible(Fo >= f50)
        done = Fo >= self.f50[1]
        self.ratio.set_visible(done); self.ratio_t.set_visible(done)


def header(fig, st, sub):
    n0, fs = len(fig.texts), 12.5 * TYPE['scale']                      # number set apart, in the equation font
    rich(fig, L, 0.940, [(spaced('FLOW PHYSICS IN SIMULATION') + '   ·   ' + spaced('Nº') + '  ', TYPE['strong'], fs,
                          COPPER), (r'$\mathbf{08}$', TYPE['strong'], fs * 1.08, COPPER)])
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
    fig.text(1 - L, 0.016, r'$\mathrm{2D}$ lattice Boltzmann with phase change, Python', color=st['muted'], fontsize=12.5,
             ha='right', fontfamily=TYPE['note'])


def swatch(fig, x, y, w=0.040, h=0.022):
    ax = fig.add_axes([x, y - h / 2, w, h]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    return ax


def key(fig, y, st, look, D):
    """One-row graphical legend: solid, front, melt temperature bar, flow direction."""
    fs = 12.5
    tx = dict(fontsize=fs, color=st['text'], va='center', fontfamily=TYPE['label'])
    x = L
    s = swatch(fig, x, y)
    s.imshow(look.solid[:40, :80], extent=[0, 1, 0, 1], aspect='auto')
    fig.text(x + 0.050, y, 'solid wax', **tx)
    x = L + 0.175
    s = swatch(fig, x, y)
    s.imshow(look.solid[:40, :80], extent=[0, 1, 0, 1], aspect='auto')
    s.plot([0.5, 0.5], [0, 1], color=st['front'], lw=1.8, path_effects=glow(st['glow'], (7, 4)))
    fig.text(x + 0.050, y, 'melt front', **tx)
    x = L + 0.355
    w = 0.25
    cax = fig.add_axes([x, y - 0.010, w, 0.020])
    v = np.linspace(0, 1, 300)[None].repeat(8, 0)
    cax.imshow(look.melt_rgb(v), aspect='auto', extent=[0, 1, 0, 1])
    cax.set_axis_off()
    fig.text(x + w / 2, y + 0.022, 'melt temperature', ha='center', va='bottom', fontsize=fs, color=st['ink'],
             fontfamily=TYPE['strong'])
    fig.text(x, y - 0.020, 'melting point', fontsize=fs - 1.5, color=st['muted'], va='top', fontfamily=TYPE['note'])
    fig.text(x + w, y - 0.020, 'hot wall', fontsize=fs - 1.5, color=st['muted'], va='top', ha='right',
             fontfamily=TYPE['note'])
    x = L + 0.655
    s = swatch(fig, x, y)
    s.imshow(look.melt_rgb(np.full((4, 8), 0.65)), extent=[0, 1, 0, 1], aspect='auto')
    s.plot([0.05, 0.95], [0.5, 0.5], color=st['flow'], lw=1.0, alpha=st['flow_alpha'])
    s.add_patch(plt.Polygon([[0.72, 0.5], [0.42, 0.88], [0.5, 0.5], [0.42, 0.12]], fc=st['arrow'],
                            ec=st['arrow_edge'], lw=0.7))
    fig.text(x + 0.050, y + 0.008, 'flow direction', **tx)
    fig.text(x + 0.050, y - 0.016, 'closer lines: faster', fontsize=fs - 1.5, color=st['muted'], va='center',
             fontfamily=TYPE['note'])


def panel_title(fig, st, x, y, title, desc, size=15, dsize=12.5):
    n0, sc = len(fig.texts), TYPE['scale']                                # scaled here, so the gap is measured
    tw = rich(fig, x, y, [(title, TYPE['strong'], size * sc, st['ink'])])
    if desc:
        fig.text(x + tw + 0.010, y, desc, fontsize=dsize * sc, color=st['muted'], va='baseline',
                 fontfamily=TYPE['note'])
    for t in fig.texts[n0:]:
        t._noscale = True


def clock(fig, st, x, y):
    t = fig.text(x, y, '', fontsize=17, color=st['ink'], ha='right', va='baseline', fontfamily=TYPE['strong'])
    fig.text(x, y - 0.027, r'time in units of $H^2/\kappa$, the time heat takes to cross the block', fontsize=11.5,
             color=st['muted'], ha='right', va='baseline', fontfamily=TYPE['note'])
    return t


MATH = {                                              # equation typefaces (matplotlib mathtext)
    'stix': dict(fontset='stix'),                     # STIX: the Times-style face of journal equations (OFL, ships with matplotlib)
    'cm': dict(fontset='cm'),                         # Computer Modern: the LaTeX default (ships with matplotlib)
}


def set_math():
    plt.rcParams.update({f'mathtext.{k}': v for k, v in MATH[TYPE['math']].items()})


def scale_type(fig):
    """Multiply the size of every label set in the TYPE families by TYPE['scale'] (title and subtitle untouched)."""
    if TYPE['scale'] == 1.0:
        return
    fams = {TYPE[k][0] for k in ('label', 'strong', 'note')}
    texts = list(fig.texts)
    for ax in fig.axes:
        texts += ax.texts + ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label]
    for t in texts:
        if not getattr(t, '_noscale', False) and t.get_fontfamily()[0] in fams:
            t.set_fontsize(t.get_fontsize() * TYPE['scale'])


def build(fig, D, st):
    set_math()
    m = D.T.shape[1] * UP
    look = Look(st, m)
    header(fig, st, 'A block of wax heated from the left. Same block, same heating: conduction only, or with flow.')
    w, y0 = 0.285, 0.425
    xs = (L + 0.085, 1 - L - 0.065 - w)
    t = clock(fig, st, 1 - L, 0.790)
    cs = []
    for x, kind, ttl, desc in ((xs[0], 'cond', 'Conduction only', 'melt held still'),
                               (xs[1], 'conv', 'With flow in the melt', 'warm melt rises')):
        panel_title(fig, st, x - 0.012, y0 + w + 0.022, ttl, desc)
        cs.append(Cavity(fig, [x, y0, w, w], D, kind, st, look))
    ch = Chart(fig, [L + 0.095, 0.205, 0.60, 0.160], D, st)
    key(fig, 0.082, st, look, D)
    footer(fig, st)
    scale_type(fig)

    def upd(k):
        for c in cs:
            c.update(k)
        ch.update(k)
        t.set_text(rf'$\mathrm{{Fo}} = \kappa t\,/\,H^2 = {D.Fo[k]:.2f}$')
    return upd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='run_melt')
    ap.add_argument('--media', required=True)
    ap.add_argument('--style', default='midnight', choices=sorted(STYLES))
    ap.add_argument('--Ste', type=float, default=0.1)
    ap.add_argument('--cover_only', action='store_true')
    ap.add_argument('--cover_Fo', type=float, default=1.5)
    ap.add_argument('--cover_name', default='cover.png')
    ap.add_argument('--video_name', default='melting_wax.mp4')
    ap.add_argument('--every', type=int, default=1)
    a = ap.parse_args()
    media = Path(a.media); media.mkdir(parents=True, exist_ok=True)
    brand.apply()
    st = STYLES[a.style]
    D = Data(a.data, a.Ste)
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor=st['page'])
    upd = build(fig, D, st)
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
    fig.savefig(media / a.cover_name, dpi=100, facecolor=st['page'])
    plt.close(fig)


if __name__ == '__main__':
    main()
