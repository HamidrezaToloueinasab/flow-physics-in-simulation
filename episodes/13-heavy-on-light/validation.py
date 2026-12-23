"""First-comment figure of episode 13, drawn from the saved results.

  python validation.py --data results --out media/checks.png
"""
import argparse
import json
from pathlib import Path

from look import AUTHOR, COPPER, FONT, L, SIZE, T, draw_badge, draw_mark, logo_axes, np, plt, rich, spaced
from theory import growth

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--data', default='results'); ap.add_argument('--out', default='media/checks.png'); a = ap.parse_args(); DATA = Path(a.data)
INK, TXT, MUT, FR, RED, BLUE, TAN = '#0b1f3a', '#334155', '#64748b', '#d5dbe1', '#c0563f', '#1f5fa8', '#c79a62'
FS = 12.5; m = lambda s: f'${s}$'                    # noqa: E731
G = json.load(open(DATA / 'growth.json')); B = json.load(open(DATA / 'budget.json')); A, C = (json.load(open(DATA / f'film_{n}_stats.json')) for n in (128, 192))

fig = plt.figure(figsize=(10.8, 10.8), dpi=200, facecolor='white')
rich(fig, L, .940, [(spaced('FLOW PHYSICS IN SIMULATION') + '   ·   ' + spaced('Nº') + '  ', T['strong'], 13.5, COPPER), (r'$\mathbf{13}$', T['strong'], 14.6, COPPER)])
rich(fig, L, .872, [('When heavy ', FONT['display'], SIZE['title'], INK), ('sits on light', FONT['display_it'], SIZE['title'], COPPER)])
fig.text(L, .832, 'How far the numbers can be trusted.', color=MUT, fontsize=SIZE['sub'] - 1, fontfamily=FONT['serif_it'])
bw = .072; bh = bw * 1.48 / 1.96; draw_badge(logo_axes(fig, [1 - L - bw, .958 - bh, bw, bh], kind='badge'), lw=.55)
fig.add_artist(plt.Line2D([L, 1 - L], [.042, .042], color=FR, lw=1)); mh = .024; mw = mh * 1.66 / 1.18
draw_mark(logo_axes(fig, [L, .010, mw, mh], kind='mark'), lw=.45, light=False); fig.text(L + mw + .01, .016, AUTHOR, color=INK, fontsize=13, fontfamily=T['strong'])
fig.text(1 - L, .016, r'$\mathrm{3D}$ spectral solver, small density difference, Python', color=MUT, fontsize=FS, ha='right', fontfamily=T['note'])


def panel(rect, title, ylab, xlab, x0):
    fig.text(x0, rect[1] + rect[3] + .040, title, color=INK, fontsize=15.5, fontfamily=T['strong']); ax = fig.add_axes(rect); ax.patch.set_alpha(0)
    ax.set_xlabel(xlab, color=MUT, fontsize=FS, fontfamily=T['note'], labelpad=6); fig.text(x0, rect[1] + rect[3] + .014, ylab, color=MUT, fontsize=FS, fontfamily=T['note'])
    for n, s in ax.spines.items(): s.set_visible(n in ('left', 'bottom')); s.set_color(FR)
    ax.tick_params(labelsize=FS, colors=TXT, length=0, pad=6); return ax


def ticks(ax, x, xl, y, yl): ax.set_xticks(x); ax.set_xticklabels([m(k) for k in xl]); ax.set_yticks(y); ax.set_yticklabels([m(k) for k in yl]); ax.minorticks_off()


note = lambda ax, x, y, s, c, **k: ax.text(x, y, s, color=c, fontsize=FS, fontfamily=T['note'], **k)      # noqa: E731
ax = panel([.125, .475, .345, .255], 'Tiny ripples against theory', 'growth rate', 'width of the ripple', L); w = np.geomspace(9.2, 125, 60); y = [growth(2 * np.pi / q, 2., 1., 75., 140) for q in w]
ax.set_xscale('log'); ax.plot(w, y, color=INK, lw=1.6); ax.plot([2 * np.pi / g['k'] for g in G], [g['simulation'] for g in G], 'o', color=RED, ms=8.5, mec='white', mew=1.2); ax.set_xlim(9, 130); ax.set_ylim(0, .35)
ticks(ax, [10, 20, 50, 100], ['10', '20', '50', '100'], [0, .1, .2, .3], ['0', '0.1', '0.2', '0.3']); note(ax, 24, .115, 'line: theory', INK); note(ax, 24, .075, 'dots: 3D simulation', RED); note(ax, 24, .035, 'largest difference ' + m(r'0.03\,\%'), TXT)

ax = panel([.600, .475, .340, .255], 'A finer grid changes nothing', 'depth of the mixing layer', 'time', .555)
ax.plot([s['t'] for s in C], [s['h'] for s in C], color=BLUE, lw=5, alpha=.35); ax.plot([s['t'] for s in A], [s['h'] for s in A], color=RED, lw=1.8, ls=(0, (4, 3))); ax.set_xlim(0, 60); ax.set_ylim(0, 200)
ticks(ax, [0, 20, 40, 60], ['0', '20', '40', '60'], [0, 50, 100, 150, 200], ['0', '50', '100', '150', '200']); note(ax, 3, 172, 'band: ' + m('192') + ' cells across', BLUE); note(ax, 3, 148, 'dashes: ' + m('128') + ' cells across', RED); note(ax, 3, 124, 'after time ' + m('10') + ': same within ' + m(r'0.01\,\%'), TXT)

ax = panel([.125, .110, .345, .235], 'Where the energy goes', 'share of the energy released at the end of the test', 'time', L); t, ke, pe, ep, di = (np.array([b[k] for b in B]) for k in ('t', 'ke', 'pe', 'eps', 'dif')); c = lambda q: np.r_[0, np.cumsum((q[1:] + q[:-1]) / 2 * np.diff(t))]      # noqa: E731
r = (pe[0] - pe); s = 100 / r[-1]; b0 = (ke - ke[0]) * s; b1 = b0 + c(ep) * s; b2 = b1 + c(di) * s; ax.fill_between(t, 0, b0, color=TAN, lw=0, alpha=.85); ax.fill_between(t, b0, b1, color=RED, lw=0, alpha=.75); ax.fill_between(t, b1, b2, color=BLUE, lw=0, alpha=.7); ax.plot(t, r * s, color=INK, lw=2, ls=(0, (2, 2)))
ax.set_xlim(15, 42.5); ax.set_ylim(0, 108); ticks(ax, [20, 30, 40], ['20', '30', '40'], [0, 50, 100], ['0', r'50\,\%', r'100\,\%'])
for v, q, col in ((100, 'dashed: energy released', INK), (86, 'blue: diffusion', BLUE), (72, 'red: friction', RED), (58, 'tan: motion', '#96703c')): note(ax, 16, v, q, col, va='center')

fig.text(.555, .385, 'Other checks', color=INK, fontsize=15.5, fontfamily=T['strong']); y = .345
for lines in (['Energy released = motion + friction', '+ diffusion: within ' + m(r'0.001\,\%') + ' (test),', m(r'0.03\,\%') + ' (video run)'], ['Amount of heavy fluid: constant to ' + m('10^{-8}')], ['Theory solver against the exact formula', 'for a sharp interface: within ' + m(r'0.22\,\%')], ['Units: width ' + m(r'(\nu^2/Ag)^{1/3}') + ', time ' + m(r'(\nu/(Ag)^2)^{1/3}')]):
    for q in lines: fig.text(.555, y, q, color=TXT, fontsize=13, fontfamily=T['note']); y -= .0265
    y -= .017
fig.savefig(a.out)
