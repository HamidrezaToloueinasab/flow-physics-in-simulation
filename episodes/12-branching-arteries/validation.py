"""First-comment figure of episode 12, drawn from the run summaries.

  python validation.py --data results --out media/checks.png
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from style import brand                              # noqa: E402
from style.brand import AUTHOR, COPPER, FONT, SIZE, rich, spaced  # noqa: E402
from style.logo import draw_badge, draw_mark, logo_axes  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--data', default='results'); ap.add_argument('--out', default='media/checks.png'); a = ap.parse_args(); DATA = Path(a.data)
brand.apply(); plt.rcParams.update({'mathtext.fontset': 'cm'}); _FB = FONT['sans'][1:]
T = dict(label=['Jost Medium'] + _FB, strong=['Jost SemiBold'] + _FB, note=['Fraunces Text Italic'] + _FB)
L, M = .06, 2 ** (-1 / 3)
m = lambda s: f'${s}$'                               # noqa: E731
INK, TXT, MUT, FR, RED, BLUE = '#0b1f3a', '#334155', '#64748b', '#d5dbe1', '#d6604d', '#1f5fa8'
FS = 12.5
pipe = json.load(open(DATA / 'pipe.json')); J = [json.load(open(p)) for p in glob.glob(str(DATA / 'j_*.json'))]
grid = sorted([j for j in J if abs(j['ratio'] - M) < 1e-3], key=lambda j: j['R']); fine = [max((j for j in J if j['ratio'] == r), key=lambda j: j['R']) for r in sorted({j['ratio'] for j in J})]

fig = plt.figure(figsize=(10.8, 10.8), dpi=200, facecolor='white')
rich(fig, L, .940, [(spaced('FLOW PHYSICS IN SIMULATION') + '   ·   ' + spaced('Nº') + '  ', T['strong'], 13.5, COPPER), (r'$\mathbf{12}$', T['strong'], 14.6, COPPER)])
rich(fig, L, .872, [('Why arteries branch ', FONT['display'], SIZE['title'], INK), ('the way they do', FONT['display_it'], SIZE['title'], COPPER)])
fig.text(L, .832, 'How far the numbers can be trusted.', color=MUT, fontsize=SIZE['sub'] - 1, fontfamily=FONT['serif_it'])
bw = .072; bh = bw * 1.48 / 1.96; draw_badge(logo_axes(fig, [1 - L - bw, .958 - bh, bw, bh], kind='badge'), lw=.55)
fig.add_artist(plt.Line2D([L, 1 - L], [.042, .042], color=FR, lw=1)); mh = .024; mw = mh * 1.66 / 1.18
draw_mark(logo_axes(fig, [L, .010, mw, mh], kind='mark'), lw=.45, light=False); fig.text(L + mw + .01, .016, AUTHOR, color=INK, fontsize=13, fontfamily=T['strong'])
fig.text(1 - L, .016, r'$\mathrm{3D}$ lattice Boltzmann, steady flow, $Re = 30$, Python', color=MUT, fontsize=FS, ha='right', fontfamily=T['note'])


def panel(rect, title, ylab, xlab, x0):
    fig.text(x0, rect[1] + rect[3] + .040, title, color=INK, fontsize=15.5, fontfamily=T['strong']); ax = fig.add_axes(rect); ax.patch.set_alpha(0)
    ax.set_xlabel(xlab, color=MUT, fontsize=FS, fontfamily=T['note'], labelpad=6); fig.text(x0, rect[1] + rect[3] + .014, ylab, color=MUT, fontsize=FS, fontfamily=T['note'])
    for n, s in ax.spines.items(): s.set_visible(n in ('left', 'bottom')); s.set_color(FR)
    ax.tick_params(labelsize=FS, colors=TXT, length=0, pad=6); return ax


def ticks(ax, x, xl, y, yl): ax.set_xticks(x); ax.set_xticklabels([m(k) for k in xl]); ax.set_yticks(y); ax.set_yticklabels([m(k) for k in yl]); ax.minorticks_off()


kw = dict(ms=8.5, mec='white', mew=1.2, lw=1.6)
ax = panel([.125, .475, .345, .255], 'Straight pipe against the exact solution', 'error', 'cells per radius', L); R = [p['R'] for p in pipe]
ax.set_xscale('log'); ax.set_yscale('log'); ax.plot(R, [abs(p['dp_error']) * 100 for p in pipe], 'o-', color=BLUE, **kw); ax.plot(R, [abs(p['shear_error']) * 100 for p in pipe], 's-', color=RED, **kw)
ax.axhline(1, color=INK, lw=1.2, ls=(0, (5, 4))); ax.text(24, 1.12, 'pass line', color=INK, fontsize=FS, ha='right', fontfamily=T['note']); ax.set_xlim(7.2, 27); ax.set_ylim(.01, 2)
ticks(ax, R, [str(r) for r in R], [.01, .1, 1], [r'0.01\,\%', r'0.1\,\%', r'1\,\%'])
ax.text(7.7, .030, 'pressure drop', color=BLUE, fontsize=FS, fontfamily=T['note']); ax.text(7.7, .017, 'wall shear stress', color=RED, fontsize=FS, fontfamily=T['note'])

ax = panel([.600, .475, .340, .255], 'Finer grids do not change the result', 'pumping power against the finest grid', 'cells per parent radius', .555); R = [j['R'] for j in grid]
ax.axhspan(-2, 2, color='#eef2f5', lw=0); ax.axhline(0, color=FR, lw=1); ax.set_xscale('log'); ax.plot(R, [100 * (j['power'] / grid[-1]['power'] - 1) for j in grid], 'o-', color=BLUE, **kw)
ax.text(33.5, 1.62, 'pass band', color=INK, fontsize=FS, ha='right', fontfamily=T['note']); ax.set_xlim(7.2, 36); ax.set_ylim(-2.6, 2.6); ticks(ax, R, [str(r) for r in R], [-2, -1, 0, 1, 2], [r'-2\,\%', r'-1\,\%', '0', r'+1\,\%', r'+2\,\%'])

ax = panel([.125, .110, .345, .235], 'Wall shear stress against theory', 'branch over parent', 'branch radius, as a share of the parent\'s', L); q = np.linspace(.58, 1.02, 200)
ax.plot(q, 1 / (2 * q ** 3), color=INK, lw=1.5); ax.plot([j['ratio'] for j in fine], [j['shear_daughter'] / j['shear_parent'] for j in fine], 'o', color=RED, **kw); ax.axhline(1, color=FR, lw=1, zorder=0)
ax.set_xlim(.57, 1.03); ax.set_ylim(0, 2.7); ticks(ax, [.6, .7, M, .9, 1], ['0.6', '0.7', '0.794', '0.9', '1'], [0, 1, 2], ['0', '1', '2'])
ax.text(.735, 2.25, 'line: theory', color=INK, fontsize=FS, fontfamily=T['note']); ax.text(.735, 1.92, 'dots: simulation', color=RED, fontsize=FS, fontfamily=T['note'])

fig.text(.555, .385, 'Other checks', color=INK, fontsize=15.5, fontfamily=T['strong']); y = .335
for lines in (['Flow in = flow out: within ' + m(r'0.1\,\%')], ['Pumping power = viscous dissipation:', 'within ' + m(r'0.5\,\%')], ['Lowest cost, whole junction: ' + m('0.796'), 'leaving out any one inner size: ' + m('0.795') + ' to ' + m('0.797')], ['Lowest cost, straight branches: ' + m('0.794') + ',', 'the value Murray\'s rule gives']):
    for t in lines: fig.text(.555, y, t, color=TXT, fontsize=13, fontfamily=T['note']); y -= .0265
    y -= .017
fig.savefig(a.out); print('saved', a.out)
