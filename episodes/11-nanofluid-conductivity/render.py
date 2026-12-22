"""Figures for #11: heat through a suspension of particles, dispersed, clustered and in chains.

  python render.py --data run --layout A --out media/cover.png       # the cover (layout A, coolwarm)
  python render.py --data run --layout B --theme dark --out B.png     # other layouts and themes tried for it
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
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402
from scipy.ndimage import zoom                        # noqa: E402

for up in Path(__file__).resolve().parents:           # shared style: the repository root holds style/
    if (up / 'style' / 'brand.py').exists():
        sys.path.insert(0, str(up)); break
    if (up / 'github' / 'flow-physics-in-simulation' / 'style').exists():
        sys.path.insert(0, str(up / 'github' / 'flow-physics-in-simulation')); break
from style import brand                               # noqa: E402
from style.brand import COPPER, FONT, SIZE, AUTHOR, rich, spaced  # noqa: E402
from style.logo import draw_badge, draw_mark, logo_axes  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from conduct import maxwell_2d, hs_upper_2d           # noqa: E402

L = 0.06
DPI = 200                                             # 10.8 in: 2160 x 2160 pixels
_FB = FONT['sans'][1:]
TYPE = dict(label=['Jost Medium'] + _FB, strong=['Jost SemiBold'] + _FB, note=['Fraunces Text Italic'] + _FB)
TITLE = ('Nanofluids: anomalous ', 'or arranged?')
SUB = 'One fluid, one particle loading, three arrangements, three conductivities.'
KINDS = ('dispersed', 'clustered', 'chains')
NAMES = dict(dispersed='dispersed', clustered='clustered', chains='in chains')

THEMES = dict(
    dark=dict(page='#0a1324', ink='#f1f5f9', text='#e2e8f0', muted='#a3b1c6', frame='#24324a',
              flux=['#070a1c', '#1b1446', '#4a1766', '#8a2462', '#d9523c', '#f9a63f', '#fff0b3'],
              line='#f8fafc', line_a=0.85, rim='#fde7c7', rim_a=0.55, hot='#f97316', cold='#38bdf8',
              disp='#7dd3fc', clu='#c4b5fd', chain='#fbbf24', maxwell='#f8fafc', bound='#64748b', mark_light=True),
    # light: paper page; heat flux from paper white through apricot and coral to deep plum; ink-blue heat paths
    light=dict(page='#ffffff', ink='#0b1f3a', text='#334155', muted='#64748b', frame='#d6dde6',
               flux=['#fffdf9', '#fdeedd', '#f9cf9f', '#f29b6b', '#d9604f', '#a8324e', '#5b1a45'],
               line='#16233d', line_a=0.62, rim='#16233d', rim_a=0.45, hot='#e8590c', cold='#1c7ed6',
               disp='#0c8599', clu='#7048e8', chain='#d6336c', maxwell='#0b1f3a', bound='#94a3b8',
               mark_light=False))
_LIGHT = dict(page='#ffffff', ink='#0b1f3a', text='#334155', muted='#64748b', frame='#d6dde6', line='#16233d',
              line_a=0.58, rim='#16233d', rim_a=0.45, maxwell='#0b1f3a', bound='#94a3b8', mark_light=False)
THEMES['apricot'] = THEMES['light']
THEMES['ocean'] = dict(_LIGHT, flux=['#fbfdff', '#e3f0fb', '#b5d6f2', '#6fa8dc', '#2f6fb3', '#1b3f7a', '#0d1f45'],
                       hot='#e03131', cold='#1c7ed6', disp='#2f9e44', clu='#ae3ec9', chain='#f08c00')
THEMES['sage'] = dict(_LIGHT, flux=['#fdfefb', '#eef5e6', '#cfe3bf', '#94c39a', '#4f9a7f', '#23695f', '#0f3b3a'],
                      hot='#e8590c', cold='#1c7ed6', disp='#1c7ed6', clu='#7048e8', chain='#e8590c')
THEMES['copper'] = dict(_LIGHT, flux=['#fffdfa', '#f6ece0', '#e7cfb1', '#d3a676', '#b87333', '#7f4a1f', '#3d2410'],
                        hot='#c2410c', cold='#1c7ed6', disp='#0c8599', clu='#7048e8', chain='#c2255c')
THEMES['aurora'] = dict(_LIGHT, flux=['#fffff2', '#f3f6c4', '#bde3a0', '#6cc3a0', '#2a9d9f', '#2b6c99', '#3b3a74'],
                        hot='#e8590c', cold='#1c7ed6', disp='#e67700', clu='#c2255c', chain='#5f3dc4')
# diverging: blue where heat flows less than through the plain fluid, red where it crowds in
THEMES['coolwarm'] = dict(_LIGHT, flux=['#1f5fa8', '#6ea6d8', '#c9dff0', '#f7f7f5', '#f6c0a0', '#d6604d', '#8c1d2f'],
                          div=True, hot='#d6604d', cold='#1f5fa8', disp='#0c8599', clu='#7048e8', chain='#e67700')
ST = dict(THEMES['dark'])
COL = {}
CMAP = None
NORM = LogNorm(0.2, 14)


def use_theme(name):
    global CMAP
    ST.clear(); ST.update(THEMES[name])
    COL.update(dispersed=ST['disp'], clustered=ST['clu'], chains=ST['chain'])
    CMAP = LinearSegmentedColormap.from_list('flux', ST['flux'])


use_theme('dark')


def m(s):
    return f'${s}$'


def glow(color, widths=(7, 3.5), a=(0.12, 0.28)):
    return [pe.Stroke(linewidth=widths[0], foreground=color, alpha=a[0]),
            pe.Stroke(linewidth=widths[1], foreground=color, alpha=a[1]), pe.Normal()]


class Field:
    def __init__(self, folder, kind):
        z = np.load(Path(folder) / f'field_{kind}.npz')
        self.kind = kind
        self.T, self.qx, self.qy, self.H = z['T'], z['qx'], z['qy'], z['H']
        self.q = np.hypot(self.qx, self.qy)
        self.P, self.r, self.keff, self.f, self.ratio = z['centres'], float(z['r']), float(z['keff']), float(z['f']), float(z['ratio'])
        self.N = self.T.shape[0]


def cell(fig, rect, F, lines=22, isotherms=False, ends=True, lw=0.75, label=None, number=False, fs=13, frame=True):
    """One periodic cell: heat-flux magnitude (colour), heat-flux lines (equal heat between neighbours), particles."""
    ax = fig.add_axes(rect); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal'); ax.axis('off')
    img = zoom(F.q, 2, order=1)
    if ST.get('div'):                                    # centred on the flux through the plain fluid (= 1)
        from matplotlib.colors import TwoSlopeNorm
        ax.imshow(np.log10(img).T, origin='lower', extent=(0, 1, 0, 1), cmap=CMAP,
                  norm=TwoSlopeNorm(0.0, np.log10(0.2), np.log10(14)), interpolation='bicubic', zorder=1)
    else:
        ax.imshow(img.T, origin='lower', extent=(0, 1, 0, 1), cmap=CMAP, norm=NORM, interpolation='bicubic', zorder=1)
    N = F.N; h = 1.0 / N
    xs = (np.arange(N) + 1.0) * h; ys = (np.arange(N) + 1.0) * h
    dH = F.keff / lines
    lev = dH * (np.arange(np.floor(F.H.min() / dH), np.ceil(F.H.max() / dH) + 1) + 0.5)
    ax.contour(xs, ys, F.H.T, levels=lev, colors=ST['line'], linewidths=lw, alpha=ST['line_a'], zorder=3,
               negative_linestyles='solid')
    if isotherms:
        xc = (np.arange(N) + 0.5) * h
        ax.contour(xc, xc, F.T.T, levels=np.linspace(-0.95, -0.05, 10), colors=ST['muted'], linewidths=0.5,
                   alpha=0.55, linestyles=(0, (2, 2)), zorder=2)
    for cx, cy in F.P:                                    # particle rims, with periodic copies
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                x, y = cx + dx, cy + dy
                if -F.r < x < 1 + F.r and -F.r < y < 1 + F.r:
                    ax.add_patch(Circle((x, y), F.r, fill=False, ec=ST['rim'], lw=0.6, alpha=ST['rim_a'], zorder=4))
    if frame:
        ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=ST['frame'], lw=1.0, zorder=5, clip_on=False))
    if ends:
        ax.add_patch(Rectangle((-0.035, 0), 0.022, 1, color=ST['hot'], zorder=5, clip_on=False))
        ax.add_patch(Rectangle((1.013, 0), 0.022, 1, color=ST['cold'], zorder=5, clip_on=False))
    if label:
        fig.text(rect[0], rect[1] + rect[3] + 0.012, label, fontsize=fs + 1.5, color=COL[F.kind],
                 fontfamily=TYPE['strong'])
    if number:
        g = 100 * (F.keff - 1)
        fig.text(rect[0] + rect[2], rect[1] + rect[3] + 0.012, m(r'+%d\,\%%' % round(g)), fontsize=fs + 4,
                 color=ST['ink'], ha='right')
    return ax


def susp_stats(folder):
    d = json.load(open(Path(folder) / 'suspensions.json'))
    R = [r for r in d['rows'] if r['cpd'] == 24]
    out = {}
    for f in sorted({r['f'] for r in R}):
        for k in KINDS:
            rr = [r for r in R if r['f'] == f and r['kind'] == k]
            kx = np.array([r['kx'] for r in rr]); ky = np.array([r['ky'] for r in rr])
            if k == 'clustered':
                v = (kx + ky) / 2
                out[(f, k)] = (v.mean(), v.std(ddof=1))
            else:
                out[(f, k)] = (kx.mean(), kx.std(ddof=1))
            if k == 'chains':
                out[(f, 'across')] = (ky.mean(), ky.std(ddof=1))
    return out


def chart(fig, rect, S, fs=12.5, key=True, alpha=None):
    """Gain over the fluid (k_eff/k_f - 1) against area fraction: Maxwell line and the three arrangements."""
    ax = fig.add_axes(rect); ax.set_facecolor(ST['page'])
    fs_ = np.linspace(0, 0.115, 100)
    ax.plot(fs_, 100 * (maxwell_2d(fs_, 60) - 1), color=ST['maxwell'], lw=1.6, ls=(0, (5, 3)), zorder=3)
    fr = sorted({f for f, _ in S})
    for k, dx in zip(KINDS + ('across',), (-0.0015, 0, 0.0015, 0.003)):
        if k == 'across':
            continue
        y = [100 * (S[(f, k)][0] - 1) for f in fr]; e = [100 * S[(f, k)][1] for f in fr]
        al = 1.0 if alpha is None else alpha.get(k, 1.0)
        if al <= 0:
            continue
        ax.errorbar(np.array(fr) + dx, y, yerr=e, fmt='o', ms=7.5, color=COL[k], mec=ST['page'], mew=1.2,
                    elinewidth=1.4, capsize=0, zorder=5, alpha=al)
        ax.plot(np.array(fr) + dx, y, color=COL[k], lw=1.0, alpha=0.5 * al, zorder=4)
    ax.set_xlim(0, 0.115); ax.set_ylim(0, 110)
    ax.set_xticks([0, 0.02, 0.05, 0.10]); ax.set_xticklabels([m(r'0'), m(r'2\,\%'), m(r'5\,\%'), m(r'10\,\%')])
    ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels([m(r'0'), '', m(r'+50\,\%'), '', m(r'+100\,\%')])
    ax.tick_params(labelsize=fs, colors=ST['text'], length=0, pad=6)
    for nm, sp in ax.spines.items():
        sp.set_visible(nm == 'bottom'); sp.set_color(ST['frame'])
    for yy in (25, 50, 75, 100):
        ax.axhline(yy, color=ST['frame'], lw=0.6, zorder=0)
    ax.text(0.074, 100 * (maxwell_2d(0.074, 60) - 1) - 3.5, 'Maxwell', color=ST['maxwell'], fontsize=fs,
            fontfamily=TYPE['note'], ha='left', va='top')
    ax.text(0.0, 104, 'gain in conductivity over the fluid', color=ST['muted'], fontsize=fs, fontfamily=TYPE['note'])
    ax.text(0.0, 97, 'points: mean and spread of five arrangements', color=ST['muted'], fontsize=fs - 1.5,
            fontfamily=TYPE['note'], ha='left', va='top')
    ax.text(0.115, -17, 'particles, share of the area', color=ST['muted'], fontsize=fs, fontfamily=TYPE['note'],
            ha='right')
    return ax


def key_row(fig, x, y, fs=12.5, step=0.19, kinds=KINDS):
    for i, k in enumerate(kinds):
        xx = x + i * step
        fig.add_artist(plt.Line2D([xx], [y], marker='o', ms=8, color=COL[k], mec=ST['page'], transform=fig.transFigure))
        fig.text(xx + 0.014, y, NAMES[k], fontsize=fs, color=ST['text'], va='center', fontfamily=TYPE['label'])


def header(fig, sub=SUB):
    fs = 13.5
    rich(fig, L, 0.940, [(spaced('FLOW PHYSICS IN SIMULATION') + '   ·   ' + spaced('Nº') + '  ', TYPE['strong'], fs,
                          COPPER), (r'$\mathbf{11}$', TYPE['strong'], fs * 1.08, COPPER)])
    rich(fig, L, 0.872, [(TITLE[0], FONT['display'], SIZE['title'], ST['ink']),
                         (TITLE[1], FONT['display_it'], SIZE['title'], COPPER)])
    fig.text(L, 0.832, sub, color=ST['muted'], fontsize=SIZE['sub'] - 1, fontfamily=FONT['serif_it'])
    bw = 0.072; bh = bw * 1.48 / 1.96
    draw_badge(logo_axes(fig, [1 - L - bw, 0.958 - bh, bw, bh], kind='badge'), lw=0.55)


def footer(fig):
    fig.add_artist(plt.Line2D([L, 1 - L], [0.042, 0.042], color=ST['frame'], lw=1))
    mh = 0.024; mw = mh * 1.66 / 1.18
    draw_mark(logo_axes(fig, [L, 0.010, mw, mh], kind='mark'), lw=0.45, light=ST['mark_light'])
    fig.text(L + mw + 0.010, 0.016, AUTHOR, color=ST['ink'], fontsize=13, fontfamily=TYPE['strong'])
    fig.text(1 - L, 0.016, r'$\mathrm{2D}$ steady conduction, finite volumes, Python', color=ST['muted'],
             fontsize=12.5, ha='right', fontfamily=TYPE['note'])


def ends_note(fig, x, y, fs=12.5):
    fig.add_artist(Rectangle((x, y - 0.007), 0.010, 0.014, color=ST['hot'], transform=fig.transFigure))
    fig.text(x + 0.016, y, 'hot', fontsize=fs, color=ST['text'], va='center', fontfamily=TYPE['label'])
    fig.add_artist(Rectangle((x + 0.07, y - 0.007), 0.010, 0.014, color=ST['cold'], transform=fig.transFigure))
    fig.text(x + 0.086, y, 'cold', fontsize=fs, color=ST['text'], va='center', fontfamily=TYPE['label'])
    fig.text(x + 0.15, y, 'lines: heat paths, equal heat between neighbours', fontsize=fs, color=ST['muted'],
             va='center', fontfamily=TYPE['note'])
    if ST.get('div'):
        color_key(fig, 0.700, y, fs)


def color_key(fig, x, y, fs=12.5, w=0.24):
    """Key for the diverging colours: heat flow relative to the plain fluid."""
    ax = fig.add_axes([x, y - 0.006, w, 0.012]); ax.axis('off')
    from matplotlib.colors import TwoSlopeNorm
    v = np.linspace(np.log10(0.2), np.log10(14), 256)
    ax.imshow(v[None, :], aspect='auto', cmap=CMAP, norm=TwoSlopeNorm(0.0, v[0], v[-1]), extent=(v[0], v[-1], 0, 1))
    ax.set_xlim(v[0], v[-1])
    ax.add_patch(Rectangle((v[0], 0), v[-1] - v[0], 1, fill=False, ec=ST['frame'], lw=0.8))
    fig.text(x, y + 0.017, 'less heat', fontsize=fs - 1.5, color=ST['cold'], fontfamily=TYPE['note'])
    fig.text(x + w, y + 0.017, 'more heat', fontsize=fs - 1.5, color=ST['hot'], fontfamily=TYPE['note'], ha='right')
    x0 = x + w * (0 - v[0]) / (v[-1] - v[0])
    fig.text(x0, y - 0.022, 'as in plain fluid', fontsize=fs - 2, color=ST['muted'], fontfamily=TYPE['note'],
             ha='center')


def layout_A(fig, Fs, S, labels=None, alpha=None):
    """Three cells in a row, chart below. labels / alpha: optional overrides used by the video."""
    header(fig)
    w = 0.268; gap = (1 - 2 * L - 3 * w) / 2; y = 0.465
    for i, F in enumerate(Fs):
        cell(fig, [L + i * (w + gap), y, w, w], F, label=None if labels else NAMES[F.kind])
        if labels:
            text, kind = labels[i]
            fig.text(L + i * (w + gap), y + w + 0.012, text, fontsize=14.5, color=COL[kind], fontfamily=TYPE['strong'])
    ends_note(fig, L, 0.425)
    chart(fig, [L + 0.055, 0.105, 0.60, 0.255], S, alpha=alpha)
    x0 = 0.735
    fig.text(x0, 0.335, 'Same amount of particles,', fontsize=14, color=ST['ink'], fontfamily=TYPE['strong'])
    fig.text(x0, 0.305, 'different heat paths.', fontsize=14, color=ST['ink'], fontfamily=TYPE['strong'])
    for i, k in enumerate(KINDS):
        yy = 0.262 - i * 0.034
        fig.add_artist(plt.Line2D([x0 + 0.006], [yy], marker='o', ms=8, color=COL[k], mec=ST['page'],
                                  transform=fig.transFigure))
        fig.text(x0 + 0.022, yy, NAMES[k], fontsize=12.5, color=ST['text'], va='center', fontfamily=TYPE['label'])
    fig.text(x0, 0.128, 'dashed: Maxwell, for well\nseparated particles', fontsize=12, color=ST['muted'],
             fontfamily=TYPE['note'], linespacing=1.25)
    ub = 100 * (hs_upper_2d(0.1, 60) - 1)
    fig.text(x0, 0.066, 'upper bound for any\narrangement at ' + m(r'10\,\%') + ': ' + m(r'+%d\,\%%' % round(ub)),
             fontsize=12, color=ST['muted'], fontfamily=TYPE['note'], linespacing=1.25)


def layout_B(fig, Fs, S):
    """Hero cell (chains) with two small cells beside it; bar strip below."""
    header(fig)
    big = 0.485; y = 0.285
    cell(fig, [L + 0.012, y, big, big], Fs[2], lines=26, label=NAMES['chains'], fs=15)
    sw = 0.215; x1 = 1 - L - sw - 0.012
    cell(fig, [x1, y + big - sw, sw, sw], Fs[0], lines=14, label=NAMES['dispersed'], lw=0.6, fs=12)
    cell(fig, [x1, y, sw, sw], Fs[1], lines=14, label=NAMES['clustered'], lw=0.6, fs=12)
    ends_note(fig, L, 0.245)
    bars(fig, [L + 0.01, 0.075, 1 - 2 * L - 0.02, 0.14], S)


def bars(fig, rect, S, f=0.10, fs=12.5):
    """Gain at one area fraction as horizontal bars, with the Maxwell value as a tick."""
    ax = fig.add_axes(rect); ax.set_facecolor(ST['page']); ax.axis('off')
    items = [('dispersed', S[(f, 'dispersed')][0]), ('clustered', S[(f, 'clustered')][0]),
             ('chains', S[(f, 'chains')][0])]
    mx = 100 * (maxwell_2d(f, 60) - 1)
    ax.set_xlim(-38, 105); ax.set_ylim(-0.6, len(items) - 0.4)
    for i, (k, v) in enumerate(items[::-1]):
        g = 100 * (v - 1)
        ax.add_patch(FancyBboxPatch((0, i - 0.22), g, 0.44, boxstyle='round,pad=0,rounding_size=0.2',
                                    color=COL[k], lw=0, alpha=0.9))
        ax.text(-2, i, NAMES[k], color=ST['text'], fontsize=fs, ha='right', va='center', fontfamily=TYPE['label'])
        ax.text(g + 1.5, i, m(r'+%d\,\%%' % round(g)), color=ST['ink'], fontsize=fs + 1, va='center')
    ax.plot([mx, mx], [-0.5, len(items) - 0.5], color=ST['maxwell'], lw=1.3, ls=(0, (4, 3)))
    ax.text(mx + 1, len(items) - 0.45, 'Maxwell', color=ST['maxwell'], fontsize=fs - 0.5, fontfamily=TYPE['note'])
    ax.text(105, -0.55, 'gain over the fluid, mean of five arrangements, ' + m(r'10\,\%') + ' particles by area', color=ST['muted'],
            fontsize=fs - 0.5, fontfamily=TYPE['note'], ha='right')


def ruler(fig, rect, S, f=0.10, fs=12.5):
    """Log ruler of k_eff/k_f from the fluid to the upper bound, with the arrangements marked."""
    ax = fig.add_axes(rect); ax.set_facecolor(ST['page']); ax.axis('off')
    lo, hi = 1.0, hs_upper_2d(f, 60)
    X = lambda v: np.log(v) / np.log(hi)                                       # noqa: E731
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-1, 1)
    xx = np.linspace(0, 1, 300)
    for a_, w_ in ((0.10, 14), (0.25, 7), (1.0, 2.2)):
        ax.plot(xx, 0 * xx, color=COPPER, lw=w_, alpha=a_, solid_capstyle='round')
    marks = [('fluid', lo, ST['muted'], -1, 7),
             ('dispersed ' + m('%.2f' % S[(f, 'dispersed')][0]) + '\nMaxwell ' + m('%.2f' % maxwell_2d(f, 60)),
              S[(f, 'dispersed')][0], COL['dispersed'], 1, 10),
             ('clustered\n' + m('%.2f' % S[(f, 'clustered')][0]), S[(f, 'clustered')][0], COL['clustered'], -1, 10),
             ('in chains\n' + m('%.2f' % S[(f, 'chains')][0]), S[(f, 'chains')][0], COL['chains'], -1, 10),
             ('upper bound\n' + m('%.2f' % hi), hi, ST['bound'], 1, 7)]
    ax.plot([X(maxwell_2d(f, 60))], [0], '|', ms=18, mew=2, color=ST['maxwell'], zorder=6)
    for name, v, c, side, ms in marks:
        ax.plot([X(v)], [0], 'o', ms=ms, color=c, mec=ST['page'], mew=1.5, zorder=5)
        ax.text(X(v), 0.35 * side, name, color=c, fontsize=fs, ha='center', va='bottom' if side > 0 else 'top',
                fontfamily=TYPE['label'], linespacing=1.2)
    ax.text(-0.02, 1.15, r'conductivity of the mixture over the fluid, mean of five arrangements, $10\,\%$ particles (log scale)',
            color=ST['muted'], fontsize=fs - 1, ha='left', fontfamily=TYPE['note'])


def layout_C(fig, Fs, S):
    """Two big cells (dispersed, chains) side by side; ruler below."""
    header(fig)
    w = 0.415; gap = 1 - 2 * L - 2 * w; y = 0.345
    cell(fig, [L, y, w, w], Fs[0], lines=22, label=NAMES['dispersed'], fs=15)
    cell(fig, [L + w + gap, y, w, w], Fs[2], lines=22, label=NAMES['chains'], fs=15)
    ends_note(fig, L, 0.305)
    ruler(fig, [L + 0.02, 0.075, 1 - 2 * L - 0.04, 0.17], S)


def layout_D(fig, Fs, S):
    """Chart first, three round cell insets along the right."""
    header(fig)
    chart(fig, [L + 0.06, 0.15, 0.52, 0.58], S, fs=13.5)
    d = 0.205; x = 1 - L - d - 0.02
    for i, F in enumerate(Fs[::-1]):
        yy = 0.565 - i * (d + 0.045)
        ax = cell(fig, [x, yy, d, d], F, lines=12, ends=False, lw=0.55, label=NAMES[F.kind], fs=12, frame=False)
        clip = Circle((0.5, 0.5), 0.5, transform=ax.transData)
        for art in ax.get_children():
            if hasattr(art, 'set_clip_path') and not isinstance(art, matplotlib.spines.Spine):
                try:
                    art.set_clip_path(clip)
                except Exception:
                    pass
        ax.add_patch(Circle((0.5, 0.5), 0.5, fill=False, ec=COL[F.kind], lw=2.0, zorder=6))
    ends_note(fig, L, 0.795)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='run')
    ap.add_argument('--layout', default='A', choices='ABCD')
    ap.add_argument('--out', required=True)
    ap.add_argument('--theme', default='coolwarm', choices=tuple(THEMES))
    ap.set_defaults(theme='coolwarm')
    a = ap.parse_args()
    use_theme(a.theme)
    brand.apply()
    plt.rcParams.update({'mathtext.fontset': 'cm'})
    Fs = [Field(a.data, k) for k in KINDS]
    S = susp_stats(a.data)
    fig = plt.figure(figsize=(10.8, 10.8), dpi=DPI, facecolor=ST['page'])
    dict(A=layout_A, B=layout_B, C=layout_C, D=layout_D)[a.layout](fig, Fs, S)
    footer(fig)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=DPI, facecolor=ST['page'])
    print('saved', a.out)


if __name__ == '__main__':
    main()
