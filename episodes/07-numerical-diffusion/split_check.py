"""
Check that the 2D rotation (alternating x/y splitting) converges at the schemes' order on a smooth problem:
a Gaussian hump (width 5, centred at (50, 70), 1e-8 at the domain edge) rotated one turn about (50, 50), grids 50, 100, 200.
Writes <out>/split_check.json.

Usage: python -u split_check.py --out run
"""
import argparse
import json
from pathlib import Path

import numpy as np

from advect import rotate_2d


def hump(n, sub=8):
    h = 100 / n
    s = (np.arange(n * sub) + 0.5) * h / sub
    X, Y = np.meshgrid(s, s)
    f = np.exp(-((X - 50) ** 2 + (Y - 70) ** 2) / (2 * 5 ** 2))
    return f.reshape(n, sub, n, sub).mean((1, 3)), h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='run')
    ap.add_argument('--ns', type=int, nargs='+', default=[50, 100, 200])
    a = ap.parse_args()
    out = {}
    for sch in ('upwind', 'lw', 'tvd', 'weno5'):
        rows = []
        for n in a.ns:
            c0, h = hump(n)
            steps = int(round(2 * np.pi / (0.01 * h)))
            c = rotate_2d(c0, h, sch, steps)
            rows.append(dict(n=n, L1=float(np.abs(c - c0).sum() * h * h), mass_rel=float((c.sum() - c0.sum()) / c0.sum())))
            if len(rows) > 1:
                rows[-1]['order'] = float(np.log2(rows[-2]['L1'] / rows[-1]['L1']))
            print(sch, rows[-1], flush=True)
        out[sch] = rows
    (Path(a.out) / 'split_check.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
