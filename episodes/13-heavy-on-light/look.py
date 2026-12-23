"""Look of episode 13: the page, the colours, and the heavy fluid as a lit solid with cut faces."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from style import brand                              # noqa: E402
from style.brand import AUTHOR, COPPER, FONT, SIZE, rich, spaced  # noqa: E402
from style.logo import draw_badge, draw_mark, logo_axes  # noqa: E402
from cast3d import halve, load                       # noqa: E402

brand.apply(); plt.rcParams.update({'mathtext.fontset': 'cm'}); _FB = FONT['sans'][1:]
T = dict(label=['Jost Medium'] + _FB, strong=['Jost SemiBold'] + _FB, note=['Fraunces Text Italic'] + _FB)
L, BOX = .06, (.0, .285, 1., .53)                    # page margin; place of the 3D picture on the page
INK, TEXT, MUTED, PAGE, FRAME, GLOW, CURVE, DOT, EDGE = '#f4efe6', '#e3dfe0', '#a9a3b0', '#1c100b', '#4a3226', '#4a2c1c', '#f3dcb8', '#fff6e6', '#c79a72'
RAMP = LinearSegmentedColormap.from_list('cream', ['#2a130a', '#6b3a1f', '#b9794a', '#eccfa3', '#fff5e2'], 1024)
cm = lambda x: RAMP(np.clip(x, 0, 1))[..., :3]       # noqa: E731
LIGHT = np.array([-.35, -.62, .7]); LIGHT /= np.linalg.norm(LIGHT)


def hero(q, e, zr, ss=2, scale=1., bands=6):
    """Colour and cover (0 to 1) of the picture at saved time q, seen by e, box from zr[0] to zr[1]; shaded in bands to save memory."""
    nw, nh = int(2160 * BOX[2] * scale) * ss, int(2160 * BOX[3] * scale) * ss; C, S = load(q)
    o = e.surface(C, S, nw, nh, (0, 0, zr[0]), (160, 160, zr[1]), 0., 1, LIGHT); b = np.linspace(0, nh // 2, bands + 1).astype(int) * 2
    return np.vstack([shade(o[i:j], e) for i, j in zip(b[:-1], b[1:])])


def shade(o, e):
    kind, n, f, sh, op = o[..., 0], o[..., 1:4], o[..., 7], o[..., 8], np.clip(o[..., 9], 0, 1); l = LIGHT; h = l - e.ez; h /= np.linalg.norm(h)
    df = np.clip((n * l).sum(-1), 0, 1) * sh; wrap = np.clip(((n * l).sum(-1) + .5) / 1.5, 0, 1); sp = np.clip((n * h).sum(-1), 0, 1) ** 60 * sh
    c1 = cm(.64 + .36 * (.55 * wrap + .45 * df)) * (.30 + .45 * wrap + .35 * df)[..., None] * (.35 + .65 * op ** 1.2)[..., None] * [1.04, 1., .95] + .28 * sp[..., None]
    c2 = cm(.5 + .5 * np.clip(f, 0, 1) ** .8) * .96 * np.where(n[..., 0] > .5, .80, .98)[..., None]      # cut face: colour is the share of heavy fluid
    on, cut = kind == 1, kind == 2; col = np.where(on[..., None], c1, np.where(cut[..., None], c2, 0)); A = (on | cut).astype(float)
    return halve(np.dstack([np.clip(col, 0, 1) * A[..., None], A])).astype(np.float32)


def page():
    fig = plt.figure(figsize=(10.8, 10.8), dpi=200, facecolor=PAGE); yy, xx = np.mgrid[0:2160, 0:2160] / 2160; b, g = np.array(to_rgb(PAGE)), np.array(to_rgb(GLOW)); z = np.exp(-((xx - .5) ** 2 / .16 + (yy - .44) ** 2 / .07))[..., None]
    ax = fig.add_axes([0, 0, 1, 1], zorder=-5); ax.axis('off'); ax.imshow(np.clip(b + (g - b) * z + np.random.default_rng(1).normal(0, 1.2 / 255, (2160, 2160, 1)), 0, 1), interpolation='none', aspect='auto')
    rich(fig, L, .940, [(spaced('FLOW PHYSICS IN SIMULATION') + '   ·   ' + spaced('Nº') + '  ', T['strong'], 13.5, COPPER), (r'$\mathbf{13}$', T['strong'], 14.6, COPPER)])
    rich(fig, L, .872, [('When heavy ', FONT['display'], SIZE['title'], INK), ('sits on light', FONT['display_it'], SIZE['title'], COPPER)])
    fig.text(L, .832, 'One tiny ripple is enough. The middle sizes win.', color=MUTED, fontsize=SIZE['sub'] - 1, fontfamily=FONT['serif_it'])
    bw = .072; bh = bw * 1.48 / 1.96; draw_badge(logo_axes(fig, [1 - L - bw, .958 - bh, bw, bh], kind='badge'), lw=.55)
    fig.add_artist(plt.Line2D([L, 1 - L], [.042, .042], color=FRAME, lw=1)); mh = .024; mw = mh * 1.66 / 1.18
    draw_mark(logo_axes(fig, [L, .010, mw, mh], kind='mark'), lw=.45, light=True)
    fig.text(L + mw + .01, .016, AUTHOR, color=INK, fontsize=13, fontfamily=T['strong']); fig.text(1 - L, .016, r'$\mathrm{3D}$ spectral solver, small density difference, Python', color=MUTED, fontsize=12.5, ha='right', fontfamily=T['note'])
    return fig
