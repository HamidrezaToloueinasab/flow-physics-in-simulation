"""
First-comment figure for episode 09 (narrowed artery).

Top left: pulsatile flow in a straight channel against the exact Womersley solution, velocity profiles at eight
moments of the last period (32 cells across; computed here once and cached in run/womersley_profiles.npz).
Top right: steady channel flow, error against the number of cells, Newtonian and Carreau.
Bottom: the chart from the video (share of the beat with backward wall shear) on three grids, simple fluid, and on
the finest grid for shear-thinning blood.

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

import sten_lbm as S                                  # noqa: E402

NEWT, CARR = '#0284c7', '#c2410c'


def style_axes(ax):
    ax.tick_params(labelsize=10, colors=TEXT, length=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(FRAME)
    ax.grid(alpha=0.25)


def womersley_profiles(path, ny=32, Re=150.0, U=0.025, A=0.6, alpha=3.76, cycles=10):
    if path.exists():
        return np.load(path)
    D = float(ny); nu = U * D / Re
    omega = nu * (2 * alpha / D) ** 2
    b = D / 2; k = np.sqrt(1j * omega / nu)
    G0 = 12 * nu * U / D ** 2
    G1c = 1j * omega * A * U / (1 - np.tanh(k * b) / (k * b))
    F = S.Flow(4, ny, nu, U, periodic=True)
    T = int(round(2 * np.pi / omega)); y = np.arange(ny) + 0.5
    sim, ex, ph = [], [], []
    for cyc in range(cycles):
        for j in range(T):
            F.Fx = G0 + float(np.real(G1c * np.exp(1j * omega * (F.t + 0.5))))
            F.advance(1)
            if cyc == cycles - 1 and j % (T // 8) == 0 and len(ph) < 8:
                sim.append(F.ux[1] / U); ex.append(S.womersley_profile(y, D, U, A, omega, nu, F.t) / U)
                ph.append(j / T)
    np.savez(path, y=y / D, sim=np.array(sim), ex=np.array(ex), phase=np.array(ph))
    return np.load(path)


def share_backwards(w):
    """Share of the beat with backward wall shear at each wall point, from frames spread evenly over one periodic beat;
    the shear is taken linear between frames (same as render.back_share)."""
    w0, w1 = w, np.roll(w, -1, axis=0)
    both = (w0 < 0) & (w1 < 0)
    cross = (w0 < 0) != (w1 < 0)
    part = np.where(cross, np.abs(np.where(w0 < 0, w0, w1)) / (np.abs(w0) + np.abs(w1) + 1e-30), 0.0)
    return (both + part).mean(0)


def wall_summary(run):
    """Per run, along the lower wall (x in D from the throat): share of the last beat with backward wall shear and the
    beat-averaged wall shear magnitude in Pa. Built from the pulse_*.npz frames when present, cached as JSON."""
    out = run / 'wall_summary.json'
    if out.exists():
        return json.loads(out.read_text())
    res = {}
    for f in sorted(run.glob('pulse_*_N*.npz')):
        d = np.load(f)
        n = len(d['y'])
        w = d['wss'][:, 0].astype(float) * 10.5                    # rho U^2 = 10.5 Pa (D = 5 mm, U = 0.1 m/s)
        res[f.stem[6:]] = dict(x=np.round(d['xw'] + 0.5 / n, 5).tolist(), back_share=np.round(share_backwards(w), 5).tolist(),
                               tawss_Pa=np.round(np.abs(w).mean(0), 5).tolist())
    out.write_text(json.dumps(res))
    return res


def back_share(ws, tag):
    return np.array(ws[tag]['x']), np.array(ws[tag]['back_share'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='run')
    ap.add_argument('--media', required=True)
    ap.add_argument('--name', default='artery_check.png')
    a = ap.parse_args()
    run = Path(a.run)
    media = Path(a.media); media.mkdir(parents=True, exist_ok=True)
    W = womersley_profiles(run / 'womersley_profiles.npz')
    ws = wall_summary(run)
    e64 = json.loads((run / 'w64' / 'womersley.json').read_text())[0]['max_rel_err']   # 64 cells, 10 periods

    brand.apply()
    fig = plt.figure(figsize=(10, 12), dpi=120, facecolor='white')
    fig.text(0.06, 0.972, 'Checking the artery model', fontfamily=FONT['serif'][0], fontsize=19, color=INK, va='top')
    fig.text(0.06, 0.944, 'Exact solutions first, then the same quantity as in the video on three grids.',
             fontsize=11, color=MUTED, va='top')

    # 1. pulsatile channel vs Womersley
    fig.text(0.06, 0.900, 'Pulsing flow, straight channel', fontfamily=FONT['sans_semi'][0], fontsize=13, color=INK,
             va='top')
    e32 = float(np.abs(W['sim'] - W['ex']).max() / (1.5 + 0.6))                        # share of the peak speed
    fig.text(0.06, 0.878, 'Eight moments of one period. Points: simulation, 32 cells. Lines: exact.', fontsize=10,
             color=MUTED, va='top')
    fig.text(0.06, 0.860, f'Largest error, share of peak speed: {e32:.1e} (32 cells), {e64:.1e} (64 cells).',
             fontsize=10, color=MUTED, va='top')
    ax = fig.add_axes([0.10, 0.575, 0.36, 0.255])
    cm = plt.get_cmap('twilight')
    for i in range(len(W['phase'])):
        col = cm(0.08 + 0.84 * W['phase'][i])
        ax.plot(W['ex'][i], W['y'], color=col, lw=1.6)
        ax.plot(W['sim'][i][::2], W['y'][::2], 'o', color=col, ms=4.5, mec='white', mew=0.8)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Speed / mean speed', fontsize=11)
    ax.set_ylabel('Position across the channel, y / D', fontsize=11)
    style_axes(ax)

    # 2. steady channel, order of accuracy
    fig.text(0.56, 0.900, 'Steady channel: error as the grid is refined', fontfamily=FONT['sans_semi'][0], fontsize=13,
             color=INK, va='top')
    fig.text(0.56, 0.878, 'Velocity profile against the exact solution (L2).', fontsize=10, color=MUTED, va='top')
    ax = fig.add_axes([0.60, 0.575, 0.25, 0.27])
    for fn, col, lab in (('channel_newtonian.json', NEWT, 'simple fluid'),
                         ('channel_carreau_Cu1.json', CARR, 'Carreau, Cu = 1'),
                         ('channel_carreau_Cu138.json', '#7c3aed', 'Carreau, Cu = 138')):
        rs = json.loads((run / fn).read_text())
        n = np.array([r['ny'] for r in rs]); e = np.array([r['l2_rel'] for r in rs])
        ax.loglog(n, e, 'o-', color=col, lw=2, ms=5)
        o = np.log(e[-2] / e[-1]) / np.log(n[-1] / n[-2])
        ax.text(n[-1] * 1.12, e[-1], f'{lab}\norder {o:.2f}', color=col, fontsize=9.5, fontfamily=FONT['sans_med'][0],
                va='center', linespacing=1.1)
    nn = np.array([16, 64])
    ax.loglog(nn, 6e-3 * (16 / nn) ** 2, ls=(0, (3, 2)), color=MUTED, lw=1.2)
    ax.text(15, 6e-3 * 1.25, 'slope 2', color=MUTED, fontsize=10, va='bottom')
    ax.set_xticks([16, 32, 64]); ax.set_xticklabels(['16', '32', '64'])
    ax.set_xlabel('Cells across the channel', fontsize=11)
    ax.set_ylabel('Relative error', fontsize=11)
    ax.minorticks_off()
    style_axes(ax)

    # 3. grid study of the quantity in the video
    fig.text(0.06, 0.465, 'Narrowed vessel: the chart in the video, on three grids', fontfamily=FONT['sans_semi'][0],
             fontsize=13, color=INK, va='top')
    fig.text(0.06, 0.443, 'Share of each beat with backward wall shear, lower wall. Re = 150, Womersley number 3.76.',
             fontsize=10, color=MUTED, va='top')
    ax = fig.add_axes([0.10, 0.075, 0.66, 0.33])
    for N, col, lw in ((64, '#bae6fd', 1.6), (96, '#7dd3fc', 1.8), (128, NEWT, 2.4)):
        x, b = back_share(ws, f'newtonian_N{N}')
        ax.plot(x, b, color=col, lw=lw)
    x, b = back_share(ws, 'carreau_N128')
    ax.plot(x, b, color=CARR, lw=2.4)
    ax.set_xlim(-1.5, 12); ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(['0 %', '25 %', '50 %', '75 %', '100 %'])
    ax.set_xlabel('Distance behind the narrowest point, in vessel widths D', fontsize=11)
    ax.set_ylabel('Share of the beat', fontsize=11)
    style_axes(ax)
    tx = dict(fontsize=10.5, fontfamily=FONT['sans_med'][0], va='center')
    fig.text(0.785, 0.205, 'simple fluid,', color=NEWT, **tx)
    fig.text(0.785, 0.185, '64 / 96 / 128 cells', color=NEWT, **tx)
    fig.text(0.785, 0.100, 'shear-thinning,', color=CARR, **tx)
    fig.text(0.785, 0.080, '128 cells', color=CARR, **tx)
    fig.text(0.99, 0.012, f'{AUTHOR} | lattice Boltzmann, pulsatile, Python', ha='right', fontsize=9, color=MUTED)
    fig.savefig(media / a.name); plt.close(fig)
    print('saved', media / a.name)


if __name__ == '__main__':
    main()
