"""
First-comment figure for episode 10 (is your mesh fine enough?).

Top left: error of the main-vortex strength against the number of cells. Real lid: against the spectral answer of
Botella & Peyret (1998). Smooth lid (speed 16 x^2 (1 - x)^2, no corner jump): against its own extrapolated value.
Top right: iterative convergence on every grid, change of the vortex strength per lid pass.
Bottom: for each set of three meshes, the GCI band (Celik et al. 2008) with the measured order, the same with the
textbook order p = 2, and the true error of the finest mesh.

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
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

for up in Path(__file__).resolve().parents:           # shared style: the repository root holds style/
    if (up / 'style' / 'brand.py').exists():
        sys.path.insert(0, str(up)); break
    if (up / 'github' / 'flow-physics-in-simulation' / 'style').exists():
        sys.path.insert(0, str(up / 'github' / 'flow-physics-in-simulation')); break
from style import brand                               # noqa: E402
from style.brand import INK, TEXT, MUTED, FRAME, FONT, AUTHOR  # noqa: E402

from cavity_lbm import REF, gci_triplet               # noqa: E402

SHARP, SMOOTH, BAND, P2, TRUE = '#0284c7', '#c2410c', '#0284c7', '#94a3b8', '#be123c'
GRIDS = [64, 96, 128, 192, 256, 384]


def style_axes(ax):
    ax.tick_params(labelsize=11, colors=TEXT, length=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(FRAME)
    ax.grid(alpha=0.25)


def m(s):
    return f'${s}$'


def load(folder):
    R = {}
    for f in Path(folder).glob('cavity_N*.json'):
        if f.stem[8:].isdigit():
            r = json.loads(f.read_text()); R[r['N']] = r
    return dict(sorted(R.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='run')
    ap.add_argument('--smooth', default='run_smooth')
    ap.add_argument('--media', required=True)
    ap.add_argument('--name', default='gci_check.png')
    a = ap.parse_args()
    R, S = load(a.data), load(a.smooth)
    rows = json.loads((Path(a.data) / 'gci.json').read_text())['triplets']
    srows = json.loads((Path(a.smooth) / 'gci.json').read_text())['triplets']
    ref = -REF['psi']

    brand.apply()
    plt.rcParams.update({'mathtext.fontset': 'cm'})
    fig = plt.figure(figsize=(10, 11), dpi=120, facecolor='white')
    fig.text(0.06, 0.972, 'Checking the grid study', fontfamily=FONT['serif'][0], fontsize=19, color=INK, va='top')
    fig.text(0.06, 0.944, r'Lid-driven square cavity, $\mathrm{Re}=1000$, lattice Boltzmann (TRT), six meshes.',
             fontsize=11.5, color=MUTED, va='top')
    lg = FixedLocator(GRIDS); lf = FuncFormatter(lambda v, _: m(f'{int(v)}'))
    dec = FuncFormatter(lambda v, _: m(f'10^{{{int(round(np.log10(v)))}}}') if v > 0 else '')

    # 1. error against cells
    fig.text(0.06, 0.900, 'Error of the main-vortex strength', fontfamily=FONT['sans_semi'][0], fontsize=13,
             color=INK, va='top')
    fig.text(0.06, 0.878, 'Real lid: vs the spectral answer. Smooth lid: vs its extrapolation.',
             fontsize=10, color=MUTED, va='top')
    ax = fig.add_axes([0.10, 0.575, 0.36, 0.270])
    N = np.array(list(R)); e = np.array([abs(-R[n]['psi_min'] - ref) / ref for n in N])
    ax.loglog(N, e, 'o-', color=SHARP, lw=2, ms=6)
    ext = -srows[-1]['ext']
    Ns = np.array(list(S)); es = np.array([abs(-S[n]['psi_min'] - ext) / ext for n in Ns])
    ax.loglog(Ns, es, 'o-', color=SMOOTH, lw=2, ms=6)
    nn = np.array([64, 384])
    ax.loglog(nn, 0.15 * (64 / nn), ls=(0, (3, 2)), color=MUTED, lw=1.1)
    ax.loglog(nn, 0.006 * (64 / nn) ** 2, ls=(0, (3, 2)), color=MUTED, lw=1.1)
    ax.text(380, 0.15 * 64 / 380 * 1.25, 'slope 1', color=MUTED, fontsize=10, ha='right', va='bottom')
    ax.text(200, 0.006 * (64 / 200) ** 2 * 0.62, 'slope 2', color=MUTED, fontsize=10, ha='left', va='top')
    ax.text(N[1], e[1] * 0.62, 'real lid', va='top', color=SHARP, fontsize=10.5, fontfamily=FONT['sans_med'][0])
    ax.text(Ns[-1] * 1.07, es[-1], 'smooth lid', color=SMOOTH, fontsize=10.5, fontfamily=FONT['sans_med'][0], va='center')
    ax.xaxis.set_major_locator(lg); ax.xaxis.set_major_formatter(lf); ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(dec)
    ax.set_xlabel('Cells across the cavity', fontsize=11)
    ax.set_ylabel('Relative error', fontsize=11)
    style_axes(ax)

    # 2. iterative convergence
    fig.text(0.56, 0.900, 'Steady state reached on every mesh', fontfamily=FONT['sans_semi'][0], fontsize=13,
             color=INK, va='top')
    fig.text(0.56, 0.878, 'Change of the vortex strength per lid pass.', fontsize=10, color=MUTED, va='top')
    ax = fig.add_axes([0.62, 0.575, 0.33, 0.270])
    cm = plt.get_cmap('Blues')
    for i, n in enumerate(N):
        h = np.array([r for r in R[n]['history'] if r[4] is not None], dtype=float)
        ax.semilogy(h[:, 0], h[:, 4], color=cm(0.35 + 0.6 * i / (len(N) - 1)), lw=1.4)
    ax.axhline(1e-7, color=TRUE, lw=1.1, ls=(0, (4, 2)))
    ax.text(5, 1.4e-7, 'stop: below this 3 passes in a row', color=TRUE, fontsize=9.5, va='bottom')
    ax.text(160, 3e-2, 'light: 64 cells', color=cm(0.45), fontsize=10, ha='right')
    ax.text(160, 1.2e-2, 'dark: 384 cells', color=cm(0.95), fontsize=10, ha='right')
    ax.yaxis.set_major_formatter(dec)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: m(f'{int(v)}')))
    ax.set_xlabel('Lid passes (lid travel / cavity side)', fontsize=11)
    ax.set_ylabel('Relative change', fontsize=11)
    style_axes(ax)

    # 3. GCI against true error
    fig.text(0.06, 0.470, 'Error band from three meshes against the true error', fontfamily=FONT['sans_semi'][0],
             fontsize=13, color=INK, va='top')
    fig.text(0.06, 0.448, r'Celik et al. (2008): $\mathrm{GCI} = 1.25\,|\phi_1-\phi_2|\,/\,(|\phi_1|\,(r^p-1))$, '
             r'band on the finest mesh of each set; both as a share of its value.', fontsize=10.5, color=MUTED, va='top')
    ax = fig.add_axes([0.10, 0.100, 0.56, 0.305])
    x = np.arange(len(rows)); wd = 0.26
    g = [100 * r['gci'] for r in rows]
    g2 = []
    for r in rows:
        fine_n, mid_n = r['grids'][2], r['grids'][1]
        ea = abs((r['psi_fine'] - R[mid_n]['psi_min']) / r['psi_fine'])
        g2.append(100 * 1.25 * ea / ((fine_n / mid_n) ** 2 - 1))
    t = [100 * abs(-r['psi_fine'] - ref) / abs(r['psi_fine']) for r in rows]     # same normalisation as the GCI
    ax.bar(x - wd, g, wd, color=BAND, label='GCI, measured order')
    ax.bar(x, g2, wd, color=P2, label='GCI, textbook order 2')
    ax.bar(x + wd, t, wd, color=TRUE, label='true error, finest mesh')
    for i in range(len(rows)):
        ax.text(x[i] + wd, t[i] + 0.06, m(f'{t[i]:.2f}'), ha='center', va='bottom', fontsize=9.5, color=TRUE)
        ax.text(x[i] - wd, g[i] / 2, m(f'{g[i]:.2f}'), ha='center', va='center', fontsize=9.5, color='white', rotation=90)
    for i, r in enumerate(rows):
        ax.text(x[i] - wd, g[i] + 0.06, m(f'p={r["p"]:.2f}'), ha='center', va='bottom', fontsize=10, color=BAND)
    ax.set_xticks(x)
    ax.set_xticklabels([m('/'.join(str(n) for n in r['grids'])) for r in rows], fontsize=11)
    ax.set_ylim(0, 4.6); ax.yaxis.set_major_locator(FixedLocator([0, 1, 2, 3, 4]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: m(f'{v:.0f}\\,\\%')))
    ax.set_xlabel('Meshes (cells across)', fontsize=11)
    style_axes(ax)
    ax.grid(axis='x', visible=False)
    ax.legend(frameon=False, fontsize=10.5, loc='upper right')

    # 4. notes
    n64 = {t_: json.loads((Path(a.data) / f'cavity_N64{t_}.json').read_text())['psi_min'] for t_ in ('', '_U05', '_U025')}
    spread = 100 * (max(n64.values()) - min(n64.values())) / abs(n64[''])
    c = R[384]
    notes = [('Spectral answer', m(r'0.1189366') + r' at $(0.5308,\ 0.5652)$'),
             ('Finest mesh, 384', m(f"{-c['psi_min']:.7f}") + rf" at $({c['x']:.4f},\ {c['y']:.4f})$"),
             ('Extrapolated, 192/256/384', m(f"{-rows[-1]['ext']:.7f}") + rf" $({100 * rows[-1]['ext_err']:.2f}\,\%)$"),
             ('Lid speed halved twice (64)', rf'answer moves ${spread:.3f}\,\%$'),
             ('GCI routine', 'reproduces Celik et al. Table 1'),
             ('Smooth lid, measured order', rf"$p={srows[0]['p']:.2f},\ {srows[1]['p']:.2f}$")]
    y = 0.395
    for k, v in notes:
        fig.text(0.715, y, k, fontsize=10.5, color=INK, fontfamily=FONT['sans_semi'][0], va='top')
        fig.text(0.715, y - 0.020, v, fontsize=11, color=TEXT, va='top')
        y -= 0.052
    fig.text(0.99, 0.012, f'{AUTHOR} | lattice Boltzmann, Python', ha='right', fontsize=9, color=MUTED)
    media = Path(a.media); media.mkdir(parents=True, exist_ok=True)
    fig.savefig(media / a.name); plt.close(fig)
    print('saved', media / a.name)


if __name__ == '__main__':
    main()
