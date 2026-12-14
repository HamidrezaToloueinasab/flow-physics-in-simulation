"""
Render the cover and layout options for episode 10 (is your mesh fine enough?).

Lid-driven square cavity at Re = 1000 from the lattice Boltzmann runs in cavity_lbm.py on six grids (64 to 384 cells
across), with the grid convergence index (Celik et al. 2008) for every triplet of consecutive grids, and the
spectral answer of Botella & Peyret (1998) as the reference.

Look: flow coloured by speed with soft relief shading; flow paths as streamfunction contours (main vortex at a fixed
spacing, the two small counter-rotating corner eddies in a second colour); a round lens on the lid's right-hand
corner shows the actual cells of that grid, pixel by pixel, with the mesh lines drawn.

Usage:
  python render.py --layout A --out ../media/options/A.png
  python render.py --video ../media/grid_convergence.mp4 --out ../media/cover.png        (layout B, animated)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe                   # noqa: E402
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.colors import LightSource, LinearSegmentedColormap, PowerNorm, to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402
from scipy.ndimage import gaussian_filter, zoom       # noqa: E402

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
TYPE = dict(label=['Jost Medium'] + _FB, strong=['Jost SemiBold'] + _FB, note=['Fraunces Text Italic'] + _FB)
TITLE = ('Is your mesh ', 'fine enough?')
GRIDS = [64, 96, 128, 192, 256, 384]
REF = 0.1189366                                       # Botella & Peyret (1998), |psi| at the main-vortex centre
REF_C = (0.5308, 0.5652)
LENS = (0.86, 1.0)                                    # lens window on the lid's right-hand corner, both axes

ST = dict(page='#0a1324', ink='#f1f5f9', text='#e2e8f0', muted='#a3b1c6', frame='#24324a',
          flow=['#0b0620', '#3a1257', '#8a2462', '#d9523c', '#f9a63f', '#fff0b3'],
          line='#f8fafc', eddy='#7dd3fc', arrow='#ffffff', mesh='#0a1324',
          pt='#f8fafc', band='#38bdf8', miss='#ff4d8d', ext='#fbbf24', ref='#a7f3d0', sharp='#38bdf8',
          smooth='#fbbf24')


def glow(color, widths=(8, 4.5), a=(0.16, 0.32)):
    return [pe.Stroke(linewidth=widths[0], foreground=color, alpha=a[0]),
            pe.Stroke(linewidth=widths[1], foreground=color, alpha=a[1]), pe.Normal()]


def m(s):
    """Numbers and symbols in Computer Modern."""
    return f'${s}$'


class Grid:
    def __init__(self, folder, N):
        d = np.load(Path(folder) / f'cavity_N{N}.npz')
        r = json.load(open(Path(folder) / f'cavity_N{N}.json'))
        self.N = N
        self.u, self.v, self.psi = (d[k].astype(float) for k in ('u', 'v', 'psi'))
        self.speed = np.hypot(self.u, self.v)
        self.val = -r['psi_min']
        self.err = (self.val - REF) / REF
        self.c = (r['x'], r['y'])


class Look:
    def __init__(self):
        self.cmap = LinearSegmentedColormap.from_list('flow', ST['flow'])
        self.norm = PowerNorm(0.55, vmin=0, vmax=1.0)
        self.ls = LightSource(azdeg=315, altdeg=40)

    def rgb(self, s, shade=True):
        c = self.cmap(self.norm(np.clip(s, 0, 1)))[..., :3]
        if shade:
            c = self.ls.shade_rgb(c, gaussian_filter(s, 1.0), fraction=0.45, blend_mode='soft', vert_exag=30)
        return c


def fine(a, n=768):
    """Cell-centred field -> smooth field on n x n points over [0, 1]^2 (rows = y), for display."""
    N = a.shape[0]
    p = np.pad(a, 1, mode='edge')
    z = zoom(p, (n + 2 * n / N) / (N + 2), order=3)
    k = int(round(n / N))
    return z[k:k + n, k:k + n].T


def arrow_at(ax, x, y, dx, dy, size=0.022, col=None, z=6):
    n = np.hypot(dx, dy); dx, dy = dx / n, dy / n
    px, py = -dy, dx
    a, b, c = size, size * 0.48, size * 0.35
    pts = [[x + a * dx, y + a * dy], [x - b * dx + c * px, y - b * dy + c * py], [x - 0.15 * b * dx, y - 0.15 * b * dy],
           [x - b * dx - c * px, y - b * dy - c * py]]
    return ax.add_patch(plt.Polygon(pts, fc=col or ST['arrow'], ec=ST['page'], lw=0.6, zorder=z))


def cavity(fig, rect, G, look, lens=True, lens_r=0.30, arrows=True, label=True, lw=0.9, arrow_size=0.03,
           lens_at=(0.80, -0.02), flow=True):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off(); ax.set_aspect('equal')
    if flow:
        layers(ax, G, look, arrows=arrows, lw=lw, arrow_size=arrow_size)
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, ec='#94a3b8', lw=1.2, zorder=8))
    ax.plot([0, 1], [1, 1], color=COPPER, lw=4.5, solid_capstyle='butt', zorder=9, path_effects=glow(COPPER))
    if lens:
        draw_lens(fig, ax, rect, G, look, lens_r, lens_at)
    return ax


def layers(ax, G, look, arrows=True, lw=0.9, arrow_size=0.03, mesh=False):
    """Flow picture of one grid in ax; returns its artists (to switch grids in the video)."""
    out = []
    n = 768
    s = np.clip(fine(G.speed, n), 0, 1)
    out.append(ax.imshow(look.rgb(s), extent=[0, 1, 0, 1], origin='lower', interpolation='bilinear', zorder=1))
    if mesh and G.N <= 128:                                 # the grid itself, faint, where it can still be seen
        e = np.arange(1, G.N) / G.N
        a = 0.30 * (64 / G.N)
        out.append(ax.vlines(e, 0, 1, color=ST['mesh'], lw=0.45, alpha=a, zorder=2))
        out.append(ax.hlines(e, 0, 1, color=ST['mesh'], lw=0.45, alpha=a, zorder=2))
    psi = gaussian_filter(fine(G.psi, n), 0.8)
    xs = (np.arange(n) + 0.5) / n
    lev = np.linspace(-0.112, -0.008, 11)
    cs = ax.contour(xs, xs, psi, levels=lev, colors=ST['line'], linewidths=lw, alpha=0.75, linestyles='solid',
                    zorder=3)
    out += [cs, ax.contour(xs, xs, psi, levels=[1e-5, 2e-4, 8e-4, 1.4e-3], colors=ST['eddy'], linewidths=lw * 0.85,
                           alpha=0.9, linestyles='solid', zorder=3)]
    if arrows:
        # clockwise main vortex: rightwards on top, down on the right, leftwards at the bottom, up on the left
        sides = [(1, +1, (1.0, 0.0)), (0, +1, (0.0, -1.0)), (1, -1, (-1.0, 0.0)), (0, -1, (0.0, 1.0))]
        for k, seg in enumerate(cs.allsegs):
            if k % 2 or not seg:
                continue
            P = max(seg, key=len)
            if len(P) < 3:
                continue
            c, sg, d = sides[(k // 2) % 4]
            i = int(np.argmax(sg * P[:, c]))
            out.append(arrow_at(ax, P[i, 0], P[i, 1], *d, size=arrow_size))
    out += ax.plot(*G.c, marker='+', ms=9, mew=1.6, color=ST['ink'], zorder=7)
    return out


def draw_lens(fig, ax, rect, G, look, r, at=(0.80, -0.02)):
    """Round lens on the lid's right-hand corner: the grid's own cells, unsmoothed, with mesh lines."""
    x, y, w, h = rect
    a0, a1 = LENS
    ax.add_patch(plt.Rectangle((a0, a0), a1 - a0, a1 - a0, fill=False, ec=ST['ink'], lw=0.9, ls=(0, (2, 2)),
                               zorder=10))
    d = w * r
    cx, cy = x + w * at[0], y + h * at[1]
    lx = fig.add_axes([cx - d / 2, cy - d / 2, d, d])
    lx.set_axis_off(); lx.set_xlim(a0, a1); lx.set_ylim(a0, a1); lx.set_aspect('equal')
    N = G.N
    i0 = int(np.floor(a0 * N))
    sub = G.speed[i0:, i0:].T
    ext = [i0 / N, 1, i0 / N, 1]
    im = lx.imshow(look.rgb(sub, shade=False), extent=ext, origin='lower', interpolation='nearest', zorder=1)
    circ = Circle((0.5 * (a0 + a1), 0.5 * (a0 + a1)), 0.5 * (a1 - a0), transform=lx.transData)
    im.set_clip_path(circ)
    if N <= 256:
        e = np.arange(i0, N + 1) / N
        for k in e:
            for l in (lx.plot([k, k], [a0, 1], color=ST['mesh'], lw=0.5, alpha=0.55, zorder=2)[0],
                      lx.plot([a0, 1], [k, k], color=ST['mesh'], lw=0.5, alpha=0.55, zorder=2)[0]):
                l.set_clip_path(circ)
    lx.add_patch(Circle((0.5 * (a0 + a1), 0.5 * (a0 + a1)), 0.5 * (a1 - a0), fill=False, ec=ST['ink'], lw=1.6,
                        zorder=5))
    lid = lx.plot([a0, 1], [1 - 0.002, 1 - 0.002], color=COPPER, lw=4, zorder=4)[0]
    lid.set_clip_path(circ)
    return lx


def lid_label(fig, rect, size=12):
    x, y, w, h = rect
    fig.text(x + w * 0.02, y + h + 0.010, 'lid moves', fontsize=size, color=COPPER, fontfamily=TYPE['strong'],
             va='bottom')
    from matplotlib.patches import FancyArrowPatch
    yy = y + h + 0.010 + 0.0055
    fig.add_artist(FancyArrowPatch((x + w * 0.02 + 0.078, yy), (x + w * 0.02 + 0.135, yy), transform=fig.transFigure,
                                   arrowstyle='-|>', mutation_scale=13, color=COPPER, lw=2))


def grid_caption(fig, rect, G, size=13, err=True):
    x, y, w, h = rect
    rich(fig, x, y - 0.032, [(m(rf'{G.N}\times{G.N}'), TYPE['strong'], size + 1, ST['ink']),
                             ('  cells', TYPE['label'], size, ST['muted'])])
    if err:
        rich(fig, x, y - 0.058, [('off by ', TYPE['note'], size - 0.5, ST['muted']),
                                 (m(rf'{100 * abs(G.err):.1f}\,\%'), TYPE['label'], size, ST['ink'])])


def gci_rows(folder):
    return json.load(open(Path(folder) / 'gci.json'))['triplets']


def chart(fig, rect, Gs, rows, big=False, notes=True, handles=False):
    ax = fig.add_axes(rect, facecolor='none')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(ST['frame']); ax.spines[sp].set_linewidth(1.1)
    ax.set_xscale('log')
    ax.set_xlim(54, 470)
    ax.set_ylim(0.1035, 0.1225)
    ax.xaxis.set_major_locator(FixedLocator(GRIDS)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: m(f'{int(v)}')))
    yt = [0.105, 0.110, 0.115, 0.120]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: m(f'{v:.3f}')))
    ax.tick_params(colors=ST['muted'], labelsize=13 if big else 12, length=4, width=0.8)
    for yy in yt:
        ax.axhline(yy, color=ST['frame'], lw=0.6, alpha=0.6, zorder=0)
    N = np.array([g.N for g in Gs]); V = np.array([g.val for g in Gs])
    ax.axhline(REF, color=ST['ref'], lw=1.6, ls=(0, (6, 3)), zorder=2)
    ax.text(57, REF + 0.0004, r'exact answer (spectral)  $0.11894$', color=ST['ref'], fontsize=12.5,
            fontfamily=TYPE['label'], va='bottom')
    H = dict(bands=[], pts=[], line=None, ax=ax)
    for r in rows:
        Nf = r['grids'][2]; f1 = r['psi_fine']; g = r['gci']
        hb = []
        lo, hi = -f1 * (1 - g), -f1 * (1 + g)
        col = ST['band'] if r['contains_ref'] else ST['miss']
        hb += ax.plot([Nf, Nf], [lo, hi], color=col, lw=3.2, solid_capstyle='butt', zorder=3, alpha=0.9,
                      path_effects=glow(col, (9, 5), (0.12, 0.25)))
        for yy in (lo, hi):
            hb += ax.plot([Nf / 1.035, Nf * 1.035], [yy, yy], color=col, lw=2.0, zorder=3)
        hb += ax.plot([Nf * 1.10], [-r['ext']], marker='D', ms=6.5, mfc='none', mec=ST['ext'], mew=1.6, zorder=5)
        H['bands'].append(dict(N=Nf, c=-f1, lo=lo, hi=hi, art=hb))
        if notes:
            ax.text(Nf, lo - 0.0005, m(rf'p={r["p"]:.2f}'), color=ST['muted'], fontsize=11.5, ha='center', va='top')
    H['line'], = ax.plot(N, V, color=ST['pt'], lw=1.4, alpha=0.55, zorder=4)
    for n_, v_ in zip(N, V):
        H['pts'] += ax.plot([n_], [v_], 'o', ms=8, color=ST['pt'], mec=ST['page'], mew=1.6, zorder=6)
    ax.set_xlabel('cells across the cavity', fontsize=13, color=ST['text'], fontfamily=TYPE['label'], labelpad=4)
    ax.set_ylabel(r'strength of the main vortex', fontsize=13, color=ST['text'], fontfamily=TYPE['label'])
    return (ax, H) if handles else ax


def chart_key(fig, x, y, fs=12.5, step=0.205):
    items = [('pt', 'one mesh', 'o'), ('band', 'GCI band from 3 meshes', '|'), ('miss', 'band just misses', '!'),
             ('ext', 'extrapolated', 'D')]
    xs = np.cumsum([0, 0.15, 0.27, 0.21]) * step / 0.205
    for k, (c, t, mk) in enumerate(items):
        xx = x + xs[k]
        ax = fig.add_axes([xx, y - 0.012, 0.024, 0.024]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        if mk == 'o':
            ax.plot([0.5], [0.5], 'o', ms=8, color=ST['pt'], mec=ST['page'])
        elif mk in '|!':
            col = ST['band'] if mk == '|' else ST['miss']
            ax.plot([0.5, 0.5], [0.05, 0.95], color=col, lw=3.2, path_effects=glow(col, (9, 5)))
        else:
            ax.plot([0.5], [0.5], 'D', ms=6.5, mfc='none', mec=ST['ext'], mew=1.6)
        fig.text(xx + 0.028, y, t, fontsize=fs, color=ST['text'], va='center', fontfamily=TYPE['label'])


def header(fig, sub):
    n0, fs = len(fig.texts), 13.5
    rich(fig, L, 0.940, [(spaced('FLOW PHYSICS IN SIMULATION') + '   ·   ' + spaced('Nº') + '  ', TYPE['strong'], fs,
                          COPPER), (r'$\mathbf{10}$', TYPE['strong'], fs * 1.08, COPPER)])
    rich(fig, L, 0.872, [(TITLE[0], FONT['display'], SIZE['title'], ST['ink']),
                         (TITLE[1], FONT['display_it'], SIZE['title'], COPPER)])
    fig.text(L, 0.832, sub, color=ST['muted'], fontsize=SIZE['sub'], fontfamily=FONT['serif_it'])
    bw = 0.072; bh = bw * 1.48 / 1.96
    draw_badge(logo_axes(fig, [1 - L - bw, 0.958 - bh, bw, bh], kind='badge'), lw=0.55)


def footer(fig):
    fig.add_artist(plt.Line2D([L, 1 - L], [0.042, 0.042], color=ST['frame'], lw=1))
    mh = 0.024; mw = mh * 1.66 / 1.18
    draw_mark(logo_axes(fig, [L, 0.010, mw, mh], kind='mark'), lw=0.45, light=True)
    fig.text(L + mw + 0.010, 0.016, AUTHOR, color=ST['ink'], fontsize=13, fontfamily=TYPE['strong'])
    fig.text(1 - L, 0.016, r'$\mathrm{2D}$ lattice Boltzmann, $\mathrm{Re}=1000$, Python', color=ST['muted'],
             fontsize=12.5, ha='right', fontfamily=TYPE['note'])


def section(fig, x, y, text, size=15.5):
    fig.text(x, y, text, fontsize=size, color=ST['ink'], fontfamily=TYPE['strong'])


SUB = r'A stirred square at $\mathrm{Re}=1000$ on six meshes, against an answer known to seven digits.'


def layout_A(fig, Gs, rows, look):
    """Mesh ladder: three cavities in a row, chart below."""
    header(fig, SUB)
    w = 0.268; gap = (1 - 2 * L - 3 * w) / 2; y = 0.455
    for k, N in enumerate((64, 128, 384)):
        G = next(g for g in Gs if g.N == N)
        rect = [L + k * (w + gap), y, w, w]
        cavity(fig, rect, G, look, lens_r=0.40, lw=0.8, arrow_size=0.04, lens_at=(0.82, -0.03))
        grid_caption(fig, rect, G)
    lid_label(fig, [L, y, w, w])
    section(fig, L, 0.345, 'Does the error band from three meshes catch the answer?')
    chart(fig, [L + 0.075, 0.115, 1 - 2 * L - 0.085, 0.175], Gs, rows)
    chart_key(fig, L + 0.075, 0.312, fs=12)


def layout_B(fig, Gs, rows, look, flow=True):
    """One large cavity on the finest mesh with three lenses (64 / 128 / 384) down the side; chart below."""
    header(fig, SUB)
    G = Gs[-1]
    s = 0.43; rect = [L, 0.355, s, s]
    ax = cavity(fig, rect, G, look, lens=False, lw=1.0, flow=flow)
    lid_label(fig, rect)
    a0, a1 = LENS
    ax.add_patch(plt.Rectangle((a0, a0), a1 - a0, a1 - a0, fill=False, ec=ST['ink'], lw=1.0, ls=(0, (2, 2)), zorder=10))
    fig.text(L + s + 0.035, 0.770, 'The corner where the lid meets the wall,', fontsize=13.5, color=ST['ink'],
             fontfamily=TYPE['strong'])
    fig.text(L + s + 0.035, 0.748, 'cell by cell on three meshes', fontsize=13.5, color=ST['muted'],
             fontfamily=TYPE['note'])
    d = 0.125; rings = {}
    for k, N in enumerate((64, 128, 384)):
        g = next(q for q in Gs if q.N == N)
        cx = L + s + 0.035 + d / 2 + k * (d + 0.020); cy = 0.62
        rings[N] = lens_only(fig, [cx - d / 2, cy - d / 2, d, d], g, look)
        rich(fig, cx, cy - d / 2 - 0.030, [(m(rf'{N}^2'), TYPE['strong'], 15, ST['ink'])], ha='center')
        rich(fig, cx, cy - d / 2 - 0.055, [('off by ', TYPE['note'], 12, ST['muted']),
                                           (m(rf'{100 * abs(g.err):.1f}\,\%'), TYPE['label'], 13, ST['ink'])],
             ha='center')
    n0 = len(fig.texts)
    fig.text(L + s + 0.035, 0.430, 'Two meshes that agree within', fontsize=13, color=ST['text'],
             fontfamily=TYPE['note'])
    rich(fig, L + s + 0.035, 0.405, [(m(r'0.6\,\%'), TYPE['label'], 14, ST['ink']),
                                      (' can still be ', TYPE['note'], 13, ST['text']),
                                      (m(r'1.2\,\%'), TYPE['label'], 14, ST['miss']),
                                      (' off the answer.', TYPE['note'], 13, ST['text'])])
    n1 = len(fig.texts)
    section(fig, L, 0.300, 'Error band from three meshes against the exact answer', size=15)
    cax, H = chart(fig, [L + 0.075, 0.105, 0.56, 0.170], Gs, rows, notes=False, handles=True)
    chart_key_col(fig, L + 0.70, 0.235)
    return dict(ax=ax, rect=rect, chart=H, rings=rings, msg=fig.texts[n0:n1])


def lens_only(fig, rect, G, look):
    lx = fig.add_axes(rect)
    a0, a1 = LENS
    lx.set_axis_off(); lx.set_xlim(a0, a1); lx.set_ylim(a0, a1); lx.set_aspect('equal')
    N = G.N; i0 = int(np.floor(a0 * N))
    im = lx.imshow(look.rgb(G.speed[i0:, i0:].T, shade=False), extent=[i0 / N, 1, i0 / N, 1], origin='lower',
                   interpolation='nearest')
    circ = Circle((0.5 * (a0 + a1),) * 2, 0.5 * (a1 - a0), transform=lx.transData)
    im.set_clip_path(circ)
    if N <= 256:
        for k in np.arange(i0, N + 1) / N:
            for l in (lx.plot([k, k], [a0, 1], color=ST['mesh'], lw=0.6, alpha=0.6)[0],
                      lx.plot([a0, 1], [k, k], color=ST['mesh'], lw=0.6, alpha=0.6)[0]):
                l.set_clip_path(circ)
    lid = lx.plot([a0, 1], [0.998, 0.998], color=COPPER, lw=5)[0]; lid.set_clip_path(circ)
    return lx.add_patch(Circle((0.5 * (a0 + a1),) * 2, 0.5 * (a1 - a0), fill=False, ec=ST['ink'], lw=1.6))


def chart_key_col(fig, x, y, fs=12.5):
    items = [('o', 'one mesh'), ('|', 'GCI band, 3 meshes'), ('!', 'band just misses'), ('D', 'extrapolated'),
             ('-', 'exact answer')]
    for k, (mk, t) in enumerate(items):
        yy = y - k * 0.034
        ax = fig.add_axes([x, yy - 0.012, 0.024, 0.024]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        if mk == 'o':
            ax.plot([0.5], [0.5], 'o', ms=8, color=ST['pt'], mec=ST['page'])
        elif mk in '|!':
            col = ST['band'] if mk == '|' else ST['miss']
            ax.plot([0.5, 0.5], [0.05, 0.95], color=col, lw=3.2, path_effects=glow(col, (9, 5)))
        elif mk == 'D':
            ax.plot([0.5], [0.5], 'D', ms=6.5, mfc='none', mec=ST['ext'], mew=1.6)
        else:
            ax.plot([0, 1], [0.5, 0.5], color=ST['ref'], lw=1.6, ls=(0, (4, 2)))
        fig.text(x + 0.030, yy, t, fontsize=fs, color=ST['text'], va='center', fontfamily=TYPE['label'])


def layout_C(fig, Gs, rows, look):
    """Chart as the hero; a small cavity above every mesh point."""
    header(fig, SUB)
    rect = [L + 0.085, 0.160, 1 - 2 * L - 0.095, 0.350]
    ax = chart(fig, rect, Gs, rows, big=True)
    x0, x1 = np.log(54), np.log(470)
    s = 0.128; gap = (1 - 2 * L - 6 * s) / 5
    for k, g in enumerate(Gs):
        tx = L + k * (s + gap) + s / 2
        r = [tx - s / 2, 0.600, s, s]
        cavity(fig, r, g, look, lens=False, arrows=False, lw=0.55)
        rich(fig, tx, 0.600 - 0.027, [(m(rf'{g.N}^2'), TYPE['strong'], 14, ST['ink'])], ha='center')
        fx = rect[0] + rect[2] * (np.log(g.N) - x0) / (x1 - x0)
        fy = rect[1] + rect[3] * (g.val - 0.1035) / (0.1225 - 0.1035)
        fig.add_artist(plt.Line2D([tx, tx, fx, fx], [0.562, 0.545, rect[1] + rect[3] + 0.004, fy + 0.012],
                                  color=ST['muted'], lw=0.8, alpha=0.5, ls=(0, (2, 3))))
    section(fig, L, 0.765, 'Six meshes of the same flow', size=15)
    fig.text(L + 0.285, 0.765, 'the lid (top edge) drags the fluid round', fontsize=12.5, color=ST['muted'],
             fontfamily=TYPE['note'])
    chart_key(fig, L + 0.085, 0.072, fs=12.5, step=0.22)


def layout_D(fig, Gs, rows, look, smooth_rows):
    """Cavity with the corner lens on the left; two charts on the right: the band, and the order of accuracy."""
    header(fig, SUB)
    G = Gs[-1]
    s = 0.40; rect = [L, 0.385, s, s]
    cavity(fig, rect, G, look, lens_r=0.40, lw=1.0, arrow_size=0.032, lens_at=(0.80, -0.06))
    lid_label(fig, rect)
    fig.text(L, 0.205, 'Where the moving lid meets the fixed wall,', fontsize=13, color=ST['ink'],
             fontfamily=TYPE['strong'])
    fig.text(L, 0.180, 'the speed drops from the lid speed to zero at a point.', fontsize=13, color=ST['muted'],
             fontfamily=TYPE['note'])
    fig.text(L, 0.155, 'Every mesh smears that jump, and the whole answer', fontsize=13, color=ST['muted'],
             fontfamily=TYPE['note'])
    fig.text(L, 0.130, 'converges more slowly than the textbook says.', fontsize=13, color=ST['muted'],
             fontfamily=TYPE['note'])
    x = L + s + 0.095; w = 1 - L - x
    section(fig, x - 0.075, 0.785, 'Error band against the exact answer', size=14.5)
    chart(fig, [x, 0.475, w, 0.280], Gs, rows, notes=False)
    section(fig, x - 0.075, 0.375, 'Order of accuracy, triplet by triplet', size=14.5)
    order_chart(fig, [x, 0.110, w, 0.230], rows, smooth_rows)


def order_chart(fig, rect, rows, srows):
    ax = fig.add_axes(rect, facecolor='none')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(ST['frame'])
    ax.set_xscale('log'); ax.set_xlim(54, 470); ax.set_ylim(0.6, 3.0)
    ax.xaxis.set_major_locator(FixedLocator(GRIDS)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: m(f'{int(v)}')))
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 3]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: m(f'{int(v)}')))
    ax.tick_params(colors=ST['muted'], labelsize=12)
    ax.axhline(2, color=ST['muted'], lw=1.0, ls=(0, (5, 3)))
    ax.text(470 / 1.03, 2.06, 'textbook order', color=ST['muted'], fontsize=12, ha='right', va='bottom',
            fontfamily=TYPE['note'])
    for rr, col, lab in ((rows, ST['sharp'], 'real lid, sharp corners'), (srows, ST['smooth'], 'smooth lid')):
        Nf = [r['grids'][2] for r in rr]; p = [r['p'] for r in rr]
        ax.plot(Nf, p, '-o', color=col, lw=2.0, ms=7, mec=ST['page'], mew=1.4)
        up = col == ST['smooth']
        ax.text(Nf[0], p[0] + (0.22 if up else -0.22), lab, color=col, fontsize=12.5, va='bottom' if up else 'top',
                fontfamily=TYPE['label'])
    ax.set_xlabel('finest of the three meshes', fontsize=12.5, color=ST['text'], fontfamily=TYPE['label'])
    ax.set_ylabel(m('p'), fontsize=15, color=ST['text'], rotation=0, labelpad=10)


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def video_B(fig, Gs, rows, look, mp4, cover, fps=24, seg=2.0, hold=3.5, fade=0.45):
    import imageio.v2 as imageio
    h = layout_B(fig, Gs, rows, look, flow=False)
    ax, H = h['ax'], h['chart']
    groups = [layers(ax, G, look, lw=1.0, arrow_size=0.03, mesh=True) for G in Gs]
    base = [[a.get_alpha() if a.get_alpha() is not None else 1.0 for a in g] for g in groups]
    x, y, w, hh = h['rect']
    lab = fig.text(x + w, y + hh + 0.012, '', ha='right', va='bottom', fontsize=14, color=ST['ink'],
                   fontfamily=TYPE['label'])
    N = np.array([g.N for g in Gs]); V = np.array([g.val for g in Gs])
    band_of = {b['N']: b for b in H['bands']}

    def set_group(k, a):
        for art, b0 in zip(groups[k], base[k]):
            art.set_visible(a > 0)
            art.set_alpha(b0 * a)

    def frame(k, t):
        """Mesh k shown, t seconds into its segment (t >= seg: final hold)."""
        a = ease(t / fade)
        for j in range(len(Gs)):
            set_group(j, 1.0 if j == k else (1 - a if j == k - 1 and a < 1 else 0.0))
        for j in range(len(Gs)):                        # incoming grid drawn over the outgoing one
            for art in groups[j]:
                art.set_zorder(art.get_zorder() % 10 + (10 if j == k else 0))
        G = Gs[k]
        lab.set_text(rf'${G.N}\times{G.N}$ cells     off by ${100 * abs(G.err):.1f}\,\%$')
        for j, p in enumerate(H['pts']):
            p.set_visible(j < k or (j == k and t >= 0.45))
        kk = k + 1 if t >= 0.45 else k
        H['line'].set_data(N[:kk], V[:kk])
        for b in H['bands']:
            j = int(np.searchsorted(N, b['N']))
            e = 1.0 if j < k else (ease((t - 0.7) / 0.8) if j == k else 0.0)
            b['art'][0].set_visible(e > 0)
            b['art'][0].set_ydata([b['c'] - e * (b['c'] - b['lo']), b['c'] + e * (b['hi'] - b['c'])])
            for art in b['art'][1:3]:
                art.set_visible(e >= 1)
            b['art'][3].set_visible(j < k or (j == k and t >= 1.55))
        for Nr, ring in h['rings'].items():
            on = Nr == G.N
            ring.set_edgecolor(COPPER if on else ST['ink']); ring.set_linewidth(3.0 if on else 1.6)
        m_a = ease((t - seg) / 0.8) if k == len(Gs) - 1 else 0.0
        for tx in h['msg']:
            tx.set_alpha(m_a)

    wr = imageio.get_writer(mp4, fps=fps, codec='libx264', quality=8, pixelformat='yuv420p', macro_block_size=8)
    nseg = int(round(seg * fps))
    plan = [(k, i / fps) for k in range(len(Gs)) for i in range(nseg)]
    plan += [(len(Gs) - 1, seg + i / fps) for i in range(int(round(hold * fps)))]
    for k, t in plan:
        frame(k, t)
        fig.canvas.draw()
        wr.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    wr.close()
    fig.savefig(cover, facecolor=ST['page'])
    print('saved', mp4, cover, len(plan), 'frames')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='run')
    ap.add_argument('--smooth', default='run_smooth')
    ap.add_argument('--layout', default='A', choices='ABCD')
    ap.add_argument('--out', help='cover / option image')
    ap.add_argument('--video', help='layout B as a video: path of the mp4 (the cover goes to --out)')
    a = ap.parse_args()
    brand.apply()
    plt.rcParams.update({'mathtext.fontset': 'cm'})
    Gs = [Grid(a.data, N) for N in GRIDS]
    rows = gci_rows(a.data)
    look = Look()
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor=ST['page'])
    if a.video:
        footer(fig)
        video_B(fig, Gs, rows, look, a.video, a.out)
        return
    if a.layout == 'D':
        if not (Path(a.smooth) / 'gci.json').exists():
            raise SystemExit('run "python cavity_lbm.py gci --out run_smooth" first')
        layout_D(fig, Gs, rows, look, gci_rows(a.smooth))
    else:
        dict(A=layout_A, B=layout_B, C=layout_C)[a.layout](fig, Gs, rows, look)
    footer(fig)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, facecolor=ST['page'])
    print('saved', a.out)


if __name__ == '__main__':
    main()
