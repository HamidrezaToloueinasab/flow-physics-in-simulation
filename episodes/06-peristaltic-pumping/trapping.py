"""Amplitude ratio at which trapping starts (free pumping): stagnation points appear on the centreline in the wave frame.

Wave-frame centreline velocity u0(xi) = psi_y at eta = 0; trapping when max u0 > 0 somewhere (fluid on the axis
moves with the wave there). Found by bisection in phi. Usage: python trapping.py --out run
"""
import argparse
import json
from pathlib import Path

import numpy as np

from stokes import Channel


def max_axis_u(phi, lam, nx=96, ny=32):
    c = Channel(phi, lam, nx, ny)
    _, dp0 = c.solve(0.0)
    _, dp1 = c.solve(1.0)
    Qh = -dp0 / (dp1 - dp0)                                     # free pumping
    psi, _ = c.solve(Qh)
    u0 = (c.Dy @ psi)[c.rows['axis']]
    return float(u0.max()), Qh + 1


def onset(lam, lo=0.3, hi=0.9, tol=1e-5, **kw):
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if max_axis_u(mid, lam, **kw)[0] > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='run'); a = ap.parse_args()
    rows = []
    for lam in (200.0, 50.0, 25.0, 12.5, 10.0, 8.0, 6.25):
        p = onset(lam)
        rows.append(dict(lam=lam, phi_onset=p))
        print(json.dumps(rows[-1]), flush=True)
    p_fine = onset(10.0, nx=128, ny=40)
    rows.append(dict(lam=10.0, phi_onset=p_fine, grid='128x40'))
    print(json.dumps(rows[-1]), 'lubrication theory:', np.sqrt(13) - 3)
    Path(a.out, 'trapping.json').write_text(json.dumps(rows, indent=1))
