"""First-comment figure for episode 11 (nanofluids: anomalous or arranged?).

Top left: square array of cylinders, error of the solver against Rayleigh's multipole solution, against cells per
particle diameter.
Top right: every suspension run (five arrangements per point, particles 60 times more conductive than the fluid)
between the lower (Maxwell) and upper Hashin-Shtrikman bounds.
Bottom: the benchmark exercise (Buongiorno et al. 2009, Tables VI and VII): measured conductivity ratio against the
3D Maxwell formula computed from the tabulated inputs.

Usage:  python validation.py --data run --out media/checks.png
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import render as R
from conduct import maxwell_2d, hs_upper_2d


def axes_style(ax, fs=12):
    ax.set_facecolor(R.ST['page'])
    ax.tick_params(labelsize=fs, colors=R.ST['text'], length=0, pad=5)
    for nm, sp in ax.spines.items():
        sp.set_visible(nm in ('bottom', 'left')); sp.set_color(R.ST['frame'])


def note(ax, x, y, s, **kw):
    kw.setdefault('fontsize', 12); kw.setdefault('color', R.ST['muted'])
    ax.text(x, y, s, fontfamily=R.TYPE['note'], transform=ax.transAxes, **kw)


def title(fig, x, y, s):
    fig.text(x, y, s, fontsize=15, color=R.ST['ink'], fontfamily=R.TYPE['strong'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='run')
    ap.add_argument('--out', default='../media/checks.png')
    a = ap.parse_args()
    R.use_theme('coolwarm'); R.brand.apply()
    plt.rcParams.update({'mathtext.fontset': 'cm'})
    ST, COL, L, m = R.ST, R.COL, R.L, R.m
    C = json.load(open(Path(a.data) / 'checks.json'))
    Srows = json.load(open(Path(a.data) / 'suspensions.json'))['rows']
    inp = json.load(open(Path(a.data) / 'inpbe_maxwell.json'))
    gap = json.load(open(Path(a.data) / 'contact_gap.json'))

    fig = plt.figure(figsize=(10.8, 10.8), dpi=200, facecolor=ST['page'])
    R.header(fig, sub='How far the numbers can be trusted.')
    R.footer(fig)

    # 1. square array against the exact solution
    title(fig, L, 0.765, 'Square array: solver against the exact solution')
    ax = fig.add_axes([L + 0.05, 0.47, 0.37, 0.26]); axes_style(ax)
    marks = {0.05: 'o', 0.2: 's', 0.5: 'D'}; cols = {10.0: ST['cold'], 60.0: ST['hot']}
    for f in (0.05, 0.2, 0.5):
        for k in (10.0, 60.0):
            rr = sorted([r for r in C['square_array'] if r['f'] == f and r['ratio'] == k], key=lambda r: r['cpd'])
            ax.plot([r['cpd'] for r in rr], [100 * abs(r['err']) for r in rr], marker=marks[f], ms=6, lw=1.2,
                    color=cols[k], mec=ST['page'])
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xticks([8, 16, 32, 64]); ax.set_xticklabels([m(str(v)) for v in (8, 16, 32, 64)])
    ax.minorticks_off()
    ax.set_yticks([0.01, 0.1, 1]); ax.set_yticklabels([m(r'0.01\,\%'), m(r'0.1\,\%'), m(r'1\,\%')])
    ax.set_ylim(0.01, 5)
    ax.axhline(1, color=ST['maxwell'], lw=1.0, ls=(0, (4, 3)))
    note(ax, 0.98, 0.765, 'pass line', ha='right', color=ST['maxwell'], fontsize=11)
    note(ax, 0.5, -0.16, 'cells per particle diameter', ha='center')
    note(ax, 0.02, 1.02, 'error in conductivity', fontsize=11.5)
    note(ax, 0.02, 0.04, 'blue: particles $10\\times$ the fluid   red: $60\\times$\n'
         'circle, square, diamond: $5$, $20$, $50\\,\\%$ particles', fontsize=10.5, linespacing=1.3)

    # 2. suspensions between the bounds
    title(fig, 0.555, 0.765, 'Every suspension run lies inside the bounds')
    ax = fig.add_axes([0.60, 0.47, 0.34, 0.26]); axes_style(ax)
    fs_ = np.linspace(0, 0.11, 100)
    ax.fill_between(fs_, maxwell_2d(fs_, 60), hs_upper_2d(fs_, 60), color=ST['frame'], alpha=0.35, lw=0)
    ax.plot(fs_, maxwell_2d(fs_, 60), color=ST['maxwell'], lw=1.3, ls=(0, (4, 3)))
    ax.plot(fs_, hs_upper_2d(fs_, 60), color=ST['muted'], lw=1.0)
    R24 = [r for r in Srows if r['cpd'] == 24]
    for k, dx in zip(R.KINDS, (-0.0025, 0, 0.0025)):
        x = [r['f'] + dx for r in R24 if r['kind'] == k]
        y = [(r['kx'] + r['ky']) / 2 if k == 'clustered' else r['kx'] for r in R24 if r['kind'] == k]
        ax.plot(x, y, 'o', ms=5, color=COL[k], mec=ST['page'], mew=0.8, alpha=0.9)
    xa = [r['f'] + 0.005 for r in R24 if r['kind'] == 'chains']; ya = [r['ky'] for r in R24 if r['kind'] == 'chains']
    ax.plot(xa, ya, 'o', ms=5, mfc=ST['page'], mec=COL['chains'], mew=1.2)
    ax.set_yscale('log'); ax.minorticks_off()
    ax.set_yticks([1, 1.5, 2, 3, 4]); ax.set_yticklabels([m(v) for v in ('1', '1.5', '2', '3', '4')])
    ax.set_xlim(0, 0.11); ax.set_ylim(0.98, 4.6)
    ax.set_xticks([0, 0.02, 0.05, 0.10]); ax.set_xticklabels([m(r'0'), m(r'2\,\%'), m(r'5\,\%'), m(r'10\,\%')])
    note(ax, 0.02, 1.02, 'conductivity over the fluid', fontsize=11.5)
    note(ax, 0.27, 0.88, 'upper bound', fontsize=11)
    note(ax, 0.5, -0.16, 'particles, share of the area', ha='center')
    note(ax, 0.03, 0.47, 'dashed: Maxwell = lower bound', fontsize=10.5, color=ST['maxwell'])
    note(ax, 0.03, 0.57, 'open: chains\nacross the flow', fontsize=10.5, color=COL['chains'], linespacing=1.15)

    # 3. benchmark exercise against Maxwell
    title(fig, L, 0.355, 'The 2009 benchmark: measured against Maxwell (3D)')
    ax = fig.add_axes([L + 0.05, 0.10, 0.37, 0.22]); axes_style(ax)
    names = ['alumina 1 %', 'alumina 3 %', 'gold', 'silica 31 %', 'ferrite']
    y = np.arange(len(inp))[::-1]
    for yy, d, nm in zip(y, inp, names):
        ax.plot([d['maxwell_3d']], [yy], '|', ms=16, mew=2, color=ST['maxwell'])
        ax.errorbar([d['measured']], [yy], xerr=[2 * d['se']], fmt='o', ms=7, color=ST['hot'], mec=ST['page'],
                    elinewidth=1.4, capsize=0)
        ax.text(0.985, yy, nm, ha='right', va='center', fontsize=11.5, color=ST['text'], fontfamily=R.TYPE['label'])
    ax.set_xlim(0.92, 1.34); ax.set_ylim(-0.7, len(inp) - 0.3); ax.set_yticks([])
    ax.set_xticks([1.0, 1.1, 1.2, 1.3]); ax.set_xticklabels([m(v) for v in ('1.0', '1.1', '1.2', '1.3')])
    note(ax, 0.5, -0.24, 'conductivity over the base fluid', ha='center')
    note(ax, 0.98, 1.03, 'dot: measured (two standard errors)   bar: Maxwell', ha='right', fontsize=10.5)

    # 4. other checks, as text
    x0 = 0.555; yy = 0.355
    title(fig, x0, yy, 'Other checks')
    d = C['dilute']
    lines = [
        'Single particle against Maxwell: within ' + m(r'%.3f\,\%%' % (100 * max(abs(r['err_maxwell']) for r in d))),
        'Heat in = heat out: imbalance below ' + m(r'10^{-10}'),
        'Grid doubled (24 to 48 cells per diameter):\nchange ' + m(r'0.07') + ' to ' + m(r'0.22\,\%'),
        'Chains, gap of ' + m(r'1\,\%') + ' of a diameter between particles:\n' + m(r'+%d\,\%%' % round(100 * (gap['0.01'] - 1)))
        + ' instead of ' + m(r'+%d\,\%%' % round(100 * (gap['0.0'] - 1))) + ' (finer grid: ' + m(r'+%d\,\%%' % round(100 * (gap['0.01_cpd48'] - 1))) + ')',
        'Lattice sums match Godin (2012): ' + m(r'S_4 = %.5f' % C['lattice_sums']['S4']),
    ]
    yy -= 0.045
    for s in lines:
        fig.text(x0, yy, s, fontsize=12, color=ST['text'], fontfamily=R.TYPE['note'], va='top', linespacing=1.3)
        yy -= 0.033 + 0.022 * s.count('\n')
    fig.savefig(a.out, dpi=200, facecolor=ST['page'])
    print('saved', a.out)


if __name__ == '__main__':
    main()
