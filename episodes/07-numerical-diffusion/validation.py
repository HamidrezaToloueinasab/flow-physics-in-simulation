"""
First-comment figure for episode 07 (numerical diffusion).

Top: the 1D test profile (square pulse, Gaussian, triangle) after five laps of a periodic line, 200 cells, Courant
number 0.5, one strip per scheme against the exact profile; values below 0 and above 1 filled in the video's colours.
Bottom: error against grid size on a smooth sine wave after one lap (from checks.json), with the measured orders.

Usage:
  python validation.py --run run --media ../media
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402

from advect import cell_avg, profile, run_1d          # noqa: E402

for up in Path(__file__).resolve().parents:           # shared style: the repository root holds style/
    if (up / 'style' / 'brand.py').exists():
        sys.path.insert(0, str(up)); break
    if (up / 'github' / 'flow-physics-in-simulation' / 'style').exists():
        sys.path.insert(0, str(up / 'github' / 'flow-physics-in-simulation')); break
from style import brand                               # noqa: E402
from style.brand import INK, TEXT, MUTED, FRAME, FONT, AUTHOR  # noqa: E402

SCHEMES = [('upwind', None, 'Upwind', '#c2410c'),
           ('lw', None, 'Lax–Wendroff', '#7c3aed'),
           ('tvd', 'vanleer', 'Limiter: van Leer', '#0284c7'),
           ('tvd', 'superbee', 'Limiter: superbee', '#059669'),
           ('weno5', None, 'WENO5', INK)]
UNDER, OVER = '#38bdf8', '#ff2e88'
N, C, LAPS = 200, 0.5, 5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='folder with checks.json')
    ap.add_argument('--media', required=True)
    ap.add_argument('--name', default='profile_check.png')
    a = ap.parse_args()
    order = json.loads((Path(a.run) / 'checks.json').read_text())['order']
    media = Path(a.media); media.mkdir(parents=True, exist_ok=True)

    x = (np.arange(N) + 0.5) / N
    c0 = cell_avg(profile, N)
    nsteps = int(round(LAPS / (C / N)))
    xf = np.linspace(0, 1, 4001)
    exact = profile(xf)

    brand.apply()
    fig = plt.figure(figsize=(10, 13.5), dpi=120, facecolor='white')
    fig.text(0.06, 0.972, 'The same five schemes in 1D', fontfamily=FONT['serif'][0], fontsize=19, color=INK,
             va='top')
    fig.text(0.06, 0.942, f'A square, a Gaussian and a triangle carried five times around a periodic line '
             f'({N} cells, Courant number {C:g}).', fontsize=11, color=MUTED, va='top')

    top, hgt, gap = 0.905, 0.068, 0.014
    for k, (s, lim, label, col) in enumerate(SCHEMES):
        c = run_1d(c0, C, nsteps, s, lim or 'vanleer')
        y0 = top - (k + 1) * hgt - k * gap
        ax = fig.add_axes([0.06, y0, 0.70, hgt])
        ax.axhspan(1, 1.35, color=OVER, alpha=0.08, lw=0)
        ax.axhspan(-0.35, 0, color=UNDER, alpha=0.10, lw=0)
        ax.plot(xf, exact, color=MUTED, lw=1.1, ls=(0, (4, 2.5)))
        ax.stairs(c, np.r_[0, (x[:-1] + x[1:]) / 2, 1], color=col, lw=1.8, baseline=None)
        ax.fill_between(x, 1, np.maximum(c, 1), color=OVER, step='mid', lw=0)
        ax.fill_between(x, 0, np.minimum(c, 0), color=UNDER, step='mid', lw=0)
        ax.set_xlim(0, 1); ax.set_ylim(-0.32, 1.32)
        ax.set_yticks([0, 1]); ax.set_xticks([])
        ax.tick_params(labelsize=9.5, colors=TEXT, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.axhline(0, color=FRAME, lw=0.6); ax.axhline(1, color=FRAME, lw=0.6)
        fig.text(0.78, y0 + hgt * 0.66, label, fontsize=12.5, color=col, fontfamily=FONT['sans_med'], va='center')
        fig.text(0.78, y0 + hgt * 0.30, f'min {c.min():.3f}   max {c.max():.3f}'.replace('-', '−'), fontsize=10.5, color=TEXT,
                 va='center')
    # key for the strips, drawn with the marks themselves
    ky = top - 5 * hgt - 4 * gap - 0.03
    kx = 0.06
    for txt, kind in [('exact profile', 'exact'), ('scheme', 'line'), ('above 1: impossible', 'over'),
                      ('below 0: impossible', 'under')]:
        if kind == 'exact':
            fig.add_artist(plt.Line2D([kx, kx + 0.035], [ky, ky], color=MUTED, lw=1.1, ls=(0, (4, 2.5))))
        elif kind == 'line':
            fig.add_artist(plt.Line2D([kx, kx + 0.035], [ky, ky], color=INK, lw=1.8))
        else:
            fig.add_artist(plt.Rectangle((kx, ky - 0.007), 0.035, 0.014, color=OVER if kind == 'over' else UNDER,
                                         transform=fig.transFigure))
        fig.text(kx + 0.045, ky, txt, fontsize=10.5, color=TEXT, va='center')
        kx += 0.06 + 0.0105 * len(txt)

    # convergence on a smooth sine wave
    ax = fig.add_axes([0.10, 0.065, 0.60, 0.29])
    ends = []
    for s, lim, label, col in SCHEMES:
        rows = order[s if lim is None else f'{s}-{lim}']
        Ns = np.array([r['N'] for r in rows]); e = np.array([r['L1'] for r in rows])
        ax.loglog(Ns, e, 'o-', color=col, lw=2, ms=5)
        p, pm = rows[-1]['order_L1'], rows[-1]['order_Linf']
        note = f'{label}: order {p:.2f}'
        if s == 'tvd':
            note += f'\n   in the largest error: {pm:.2f}'
        ends.append([np.log10(e[-1]), Ns[-1], e[-1], note, col, 2 if s == 'tvd' else 1])
    lo, hi = np.log10(ax.get_ylim())
    ends.sort(key=lambda r: -r[0])
    ys, prev, prev_lines = [], None, 1
    for r in ends:                                    # spread labels so they never overlap (axes fraction)
        y = (r[0] - lo) / (hi - lo)
        if prev is not None:
            y = min(y, prev - 0.04 * (prev_lines + r[5]) / 2 - 0.02)
        ys.append(y); prev, prev_lines = y, r[5]
    for r, y in zip(ends, ys):
        ax.annotate(r[3], (r[1], r[2]), xytext=(1.06, y), textcoords='axes fraction', fontsize=10.5, color=r[4],
                    va='center', multialignment='left', fontfamily=FONT['sans_med'], annotation_clip=False,
                    arrowprops=dict(arrowstyle='-', color=r[4], lw=0.8, shrinkA=2, shrinkB=4))
    ax.set_xlabel('Cells across the domain', fontsize=11.5)
    ax.set_ylabel('Average error after one lap', fontsize=11.5)
    ax.set_xticks([20, 40, 80, 160, 320, 640]); ax.set_xticklabels(['20', '40', '80', '160', '320', '640'])
    ax.minorticks_off()
    ax.tick_params(labelsize=10, colors=TEXT, length=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(FRAME)
    ax.grid(alpha=0.25)
    fig.text(0.06, 0.43, 'Accuracy on a smooth wave', fontfamily=FONT['serif'][0], fontsize=16, color=INK, va='top')
    fig.text(0.06, 0.405, 'One lap of a sine wave, grid doubled five times. Order = slope: each doubling of the '
             'grid divides the error by 2 to that power.', fontsize=10.5, color=MUTED, va='top')
    fig.text(0.99, 0.012, f'{AUTHOR} | 1D finite-volume advection, Python', ha='right', fontsize=9, color=MUTED)
    fig.savefig(media / a.name); plt.close(fig)
    print('saved', media / a.name)


if __name__ == '__main__':
    main()
