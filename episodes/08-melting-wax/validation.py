"""
First-comment figure for episode 08 (melting wax).

Top left: 1D melting, front position against the exact Neumann solution for Ste = 0.01, 0.1 and 1 (400 cells).
Top right: largest front error against the number of cells, with the measured order.
Bottom: 2D melting (Ra = 1e6, Pr = 50, Ste = 0.1), melted share against time on three grids, with the exact
conduction-only curve.

Usage:
  python validation.py --media ../media
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402

for up in Path(__file__).resolve().parents:           # shared style: the repository root holds style/
    if (up / 'style' / 'brand.py').exists():
        sys.path.insert(0, str(up)); break
    if (up / 'github' / 'flow-physics-in-simulation' / 'style').exists():
        sys.path.insert(0, str(up / 'github' / 'flow-physics-in-simulation')); break
from style import brand                               # noqa: E402
from style.brand import INK, TEXT, MUTED, FRAME, FONT, AUTHOR  # noqa: E402

from melt_lbm import neumann_lambda                   # noqa: E402

STE = [(0.01, '#0284c7'), (0.1, '#c2410c'), (1.0, '#059669')]
GRIDS = [(128, '#cbd5e1', 1.6), (192, '#94a3b8', 1.8), (256, '#c2410c', 2.4)]


def style_axes(ax):
    ax.tick_params(labelsize=10, colors=TEXT, length=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(FRAME)
    ax.grid(alpha=0.25)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='run')
    ap.add_argument('--melt', default='run_melt')
    ap.add_argument('--media', required=True)
    ap.add_argument('--name', default='melt_check.png')
    a = ap.parse_args()
    neu = json.loads((Path(a.run) / 'neumann.json').read_text())['runs']
    media = Path(a.media); media.mkdir(parents=True, exist_ok=True)

    brand.apply()
    fig = plt.figure(figsize=(10, 12), dpi=120, facecolor='white')
    fig.text(0.06, 0.972, 'Checking the melting model', fontfamily=FONT['serif'][0], fontsize=19, color=INK, va='top')
    fig.text(0.06, 0.944, 'Fixed grid, no front tracking: the front is wherever the wax has taken up its latent heat.',
             fontsize=11, color=MUTED, va='top')

    # 1. front position against the exact solution
    fig.text(0.06, 0.900, '1D: front against the exact solution', fontfamily=FONT['sans_semi'][0], fontsize=13,
             color=INK, va='top')
    fig.text(0.06, 0.878, 'Points: simulation, 400 cells. Lines: Neumann, s = 2λ√Fo.', fontsize=10, color=MUTED,
             va='top')
    ax = fig.add_axes([0.10, 0.575, 0.34, 0.27])
    for Ste, col in STE:
        r = next(r for r in neu if r['Ste'] == Ste and r['N'] == 400)
        lam = neumann_lambda(Ste)
        h = r['history']
        rf = np.sqrt([r['kappa'] * p['t'] / r['N'] ** 2 for p in h])
        sn = [p['s_num'] / r['N'] for p in h]
        x = np.linspace(0, rf.max() * 1.02, 100)
        ax.plot(x, 2 * lam * x, color=col, lw=1.6)
        ax.plot(rf, sn, 'o', color=col, ms=6, mec='white', mew=1)
    ax.set_xscale('log'); ax.set_yscale('log')
    for i, (Ste, col) in enumerate(STE):                                    # key, drawn with the marks themselves
        yk = 0.31 - 0.07 * i
        ax.plot([0.58, 0.64], [yk, yk], color=col, lw=1.6, transform=ax.transAxes)
        ax.plot([0.61], [yk], 'o', color=col, ms=6, mec='white', mew=1, transform=ax.transAxes)
        ax.text(0.67, yk, f'Ste = {Ste:g}', color=col, fontsize=10.5, fontfamily=FONT['sans_med'][0], va='center',
                transform=ax.transAxes)
    ax.text(0.58, 0.10, 'Ste = cΔT / latent heat', color=MUTED, fontsize=9.5, va='top', transform=ax.transAxes)
    ax.set_xlabel('√Fo   (Fo = κt / L²)', fontsize=11)
    ax.set_ylabel('Front position, share of the length', fontsize=11)
    ax.minorticks_off()
    style_axes(ax)

    # 2. order of accuracy
    fig.text(0.56, 0.900, '1D: error as the grid is refined', fontfamily=FONT['sans_semi'][0], fontsize=13, color=INK,
             va='top')
    fig.text(0.56, 0.878, 'Largest front error over the run.', fontsize=10, color=MUTED, va='top')
    ax = fig.add_axes([0.60, 0.575, 0.27, 0.27])
    for Ste, col in STE:
        rs = [r for r in neu if r['Ste'] == Ste]
        Ns = np.array([r['N'] for r in rs]); e = np.array([abs(r['front_err_max']) for r in rs])
        ax.loglog(Ns, e, 'o-', color=col, lw=2, ms=5)
        ax.text(Ns[-1] * 1.12, e[-1], f'order {rs[-1]["order_front"]:.2f}', color=col, fontsize=10.5,
                fontfamily=FONT['sans_med'][0], va='center')
    n = np.array([50, 400])
    ax.loglog(n, 1.2e-3 * 50 / n, ls=(0, (3, 2)), color=MUTED, lw=1.2)
    ax.text(420, 1.2e-3 * 50 / 400, '  slope 1', color=MUTED, fontsize=10, va='center')
    ax.set_xticks([50, 100, 200, 400]); ax.set_xticklabels(['50', '100', '200', '400'])
    ax.set_xlabel('Cells along the length', fontsize=11)
    ax.set_ylabel('Front error, share of the length', fontsize=11)
    ax.minorticks_off()
    style_axes(ax)

    # 3. 2D grid study
    fig.text(0.06, 0.465, '2D: the run in the video, on three grids', fontfamily=FONT['sans_semi'][0], fontsize=13,
             color=INK, va='top')
    fig.text(0.06, 0.443, 'Ra = 10⁶, Pr = 50, Ste = 0.1. The two finest grids differ by at most 1 % in the melted share.',
             fontsize=10, color=MUTED, va='top')
    ax = fig.add_axes([0.10, 0.075, 0.66, 0.33])
    lam = neumann_lambda(0.1)
    F = np.linspace(0, 2, 400)
    ax.plot(F, np.minimum(2 * lam * np.sqrt(F), 1), color=MUTED, lw=2, ls=(0, (3, 2)))
    ends = []
    for N, col, lw in GRIDS:
        h = json.loads((Path(a.melt) / f'melt_N{N}.json').read_text())['history']
        Fo = [0] + [r['Fo'] for r in h]; L = [0] + [r['liquid'] for r in h]
        ax.plot(Fo, L, color=col, lw=lw)
        ends.append((Fo[-1], L[-1], f'{N} × {N}', col))
    for (f, l, txt, col), xy in zip(ends, ((1.62, 0.80), (2.06, 0.91), (2.06, 1.0))):
        ax.annotate(txt, (f, l), xytext=xy, textcoords='data', fontsize=10.5,
                    color=col if col != '#cbd5e1' else MUTED, va='center', fontfamily=FONT['sans_med'][0],
                    annotation_clip=False, arrowprops=dict(arrowstyle='-', color=col, lw=0.8, shrinkA=2, shrinkB=3))
    ax.text(1.62, 0.75, '(run to Fo 1.5)', fontsize=9.5, color=MUTED, va='center')
    ax.text(1.03, 2 * lam * np.sqrt(2.0), 'conduction only\n(exact)', transform=ax.get_yaxis_transform(),
            fontsize=10.5, color=MUTED, va='center', fontfamily=FONT['sans_med'][0])
    ax.set_xlim(0, 2); ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(['0 %', '25 %', '50 %', '75 %', '100 %'])
    ax.set_xlabel('Time, Fo = κt / H²', fontsize=11)
    ax.set_ylabel('Melted share of the block', fontsize=11)
    style_axes(ax)
    fig.text(0.99, 0.012, f'{AUTHOR} | lattice Boltzmann with phase change, Python', ha='right', fontsize=9,
             color=MUTED)
    fig.savefig(media / a.name); plt.close(fig)
    print('saved', media / a.name)


if __name__ == '__main__':
    main()
