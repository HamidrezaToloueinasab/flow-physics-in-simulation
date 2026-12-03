"""
Checks for episode 07 (numerical diffusion), written to <out>/checks.json.

1  Modified equation: upwind spreads a Gaussian like a diffusivity D = u dx (1 - C) / 2, so its variance grows by
   2 D t; Lax-Wendroff adds no variance (its leading error is dispersive).
2  Order of accuracy: sine wave, one period of travel, grid doubled from 20 to 640 cells.
3  New extrema: profile with a square pulse, a Gaussian and a triangle, five periods of travel.
4  Total variation: largest growth over any single step (zero for upwind and TVD by construction).
5  2D slotted disk (Zalesak), one turn: mass, extrema and error.

Usage: python checks.py --out run
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from advect import cell_avg, cell_avg_sine, profile, rotate_2d, run_1d, total_variation, zalesak

SCHEMES = [('upwind', None), ('lw', None), ('tvd', 'minmod'), ('tvd', 'vanleer'), ('tvd', 'superbee'),
           ('weno5', None)]


def name(s, lim):
    return s if lim is None else f'{s}-{lim}'


def check_modified_equation(N=400, C=0.5, t=0.4, sigma=0.03):
    x = (np.arange(N) + 0.5) / N
    dx = 1 / N
    c0 = np.exp(-((x - 0.3) / sigma) ** 2 / 2)
    nsteps = int(round(t / (C * dx)))
    out = {}
    for s in ('upwind', 'lw'):
        c = run_1d(c0, C, nsteps, s)
        m0, m1 = c0.sum(), c.sum()
        mu0, mu1 = (x * c0).sum() / m0, (x * c).sum() / m1
        v0 = ((x - mu0) ** 2 * c0).sum() / m0
        v1 = ((x - mu1) ** 2 * c).sum() / m1
        D = 1.0 * dx * (1 - C) / 2
        out[s] = dict(N=N, C=C, t=t, shift=mu1 - mu0, shift_exact=t, variance_growth=v1 - v0,
                      predicted_upwind=2 * D * t, ratio_to_upwind_prediction=(v1 - v0) / (2 * D * t))
    return out


def check_order(Ns=(20, 40, 80, 160, 320, 640), C=0.5):
    out = {}
    for s, lim in SCHEMES:
        rows = []
        for N in Ns:
            c0 = cell_avg_sine(N)
            dx = 1 / N
            if s == 'weno5':                                   # dt ~ dx^(5/3) so RK3 time error stays below
                nsteps = int(np.ceil(1 / (C * dx * (dx / (1 / Ns[0])) ** (2 / 3))))
            else:
                nsteps = int(round(1 / (C * dx)))
            Ceff = (1 / nsteps) / dx
            c = run_1d(c0, Ceff, nsteps, s, lim or 'vanleer')
            e = c - c0
            rows.append(dict(N=N, C=Ceff, L1=float(np.abs(e).mean()), Linf=float(np.abs(e).max())))
        for a, b in zip(rows, rows[1:]):
            b['order_L1'] = float(np.log2(a['L1'] / b['L1']))
            b['order_Linf'] = float(np.log2(a['Linf'] / b['Linf']))
        out[name(s, lim)] = rows
    return out


def check_profile(N=200, C=0.5, periods=5):
    c0 = cell_avg(profile, N)
    nsteps = int(round(periods / (C / N)))
    out = {}
    for s, lim in SCHEMES:
        c, tv_up = run_1d(c0, C, nsteps, s, lim or 'vanleer', record_tv=True)
        out[name(s, lim)] = dict(min=float(c.min()), max=float(c.max()), L1=float(np.abs(c - c0).mean()),
                                 mass_change=float(c.sum() - c0.sum()), tv_start=total_variation(c0),
                                 tv_end=total_variation(c), largest_tv_increase_in_one_step=tv_up,
                                 square_peak=float(c[(np.arange(N) + 0.5) / N < 0.35].max()),
                                 gauss_peak=float(c[np.abs((np.arange(N) + 0.5) / N - 0.5) < 0.1].max()),
                                 width_10_90=front_width(c, N))
    out['_settings'] = dict(N=N, C=C, periods=periods, exact_min=float(c0.min()), exact_max=float(c0.max()),
                            exact_width_10_90=front_width(c0, N))
    return out


def front_width(c, N):
    """Width of the square pulse's rising edge (x near 0.1) between the 10 % and 90 % levels, in cells."""
    x = (np.arange(N) + 0.5) / N
    sel = (x > 0.0) & (x < 0.2)
    xs, cs = x[sel], c[sel]
    def cross(level):
        k = np.where((cs[:-1] < level) & (cs[1:] >= level))[0]
        if len(k) == 0:
            return np.nan
        k = k[-1]
        return xs[k] + (level - cs[k]) / (cs[k + 1] - cs[k]) * (xs[k + 1] - xs[k])
    return float((cross(0.9) - cross(0.1)) * N)


def check_2d(n=100, turns=1, pad=None):
    pad = n // 4 if pad is None else pad                      # 25 cells each side at n = 100
    c0, h = zalesak(n, pad=pad)
    steps = int(round(2 * np.pi / (0.01 * h)))                # 628 steps per turn at n = 100; Courant 0.5 at x, y = 0, 100
    out = dict(_settings=dict(n=n, pad=pad, h=h, steps_per_turn=steps, turns=turns, mass=float(c0.sum() * h * h),
                              largest_courant=float(2 * np.pi / steps * (50 + pad * h) / h)))
    for s, lim in SCHEMES:
        t0 = time.time()
        c = rotate_2d(c0, h, s, steps, turns, lim or 'vanleer', pad=pad)
        edge = np.concatenate([c[:3].ravel(), c[-3:].ravel(), c[:, :3].ravel(), c[:, -3:].ravel()])
        out[name(s, lim)] = dict(min=float(c.min()), max=float(c.max()),
                                 mass_rel_change=float((c.sum() - c0.sum()) / c0.sum()),
                                 L1_rel=float(np.abs(c - c0).sum() / c0.sum()), largest_at_edge=float(np.abs(edge).max()),
                                 secs=round(time.time() - t0, 1))
        np.save(Path(OUT) / f'disk_{name(s, lim)}_n{n}.npy', c)
    np.save(Path(OUT) / f'disk_exact_n{n}.npy', c0)
    return out


OUT = 'run'


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='run')
    ap.add_argument('--only', nargs='*', default=['1', '2', '3', '5'])
    a = ap.parse_args()
    OUT = a.out
    Path(OUT).mkdir(parents=True, exist_ok=True)
    f = Path(OUT) / 'checks.json'
    res = json.loads(f.read_text()) if f.exists() else {}
    if '1' in a.only:
        res['modified_equation'] = check_modified_equation()
    if '2' in a.only:
        res['order'] = check_order()
    if '3' in a.only:
        res['profile'] = check_profile()
    if '5' in a.only:
        res['disk_100'] = check_2d(100)
    f.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
