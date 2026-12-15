"""Sensitivity of the backward-shear zone behind the narrowing to the zero-shear viscosity mu_0 of the Carreau model.

Reads the frame files of the runs on 96 cells (and the 128-cell reference, if present) and writes mu0_summary.json:
where the share of the beat with backward wall shear rises above and falls below a quarter, the last wall point with
any backward shear, and the median viscosity (in units of mu_inf) inside the backward-flowing region.

  python mu0_test.py --run run --out run/mu0_summary.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

CASES = [('newtonian_N96', None), ('carreau_N96_mu0half', 0.028), ('carreau_N96_mu0ref', 0.056),
         ('carreau_N96_mu0double', 0.112), ('carreau_N128', 0.056)]


def back_share(w):
    """Share of the beat with backward wall shear at each wall point; the shear is taken linear between frames."""
    w0, w1 = w, np.roll(w, -1, axis=0)
    cross = (w0 < 0) != (w1 < 0)
    part = np.where(cross, np.abs(np.where(w0 < 0, w0, w1)) / (np.abs(w0) + np.abs(w1) + 1e-30), 0.0)
    return (((w0 < 0) & (w1 < 0)) + part).mean(0)


def crossings(x, s, level):
    """Points behind the throat (x > 0) where the share passes through `level`, by linear interpolation."""
    x, d = x[x > 0], s[x > 0] - level
    i = np.where((d[:-1] < 0) != (d[1:] < 0))[0]
    return x[i] - d[i] * (x[i + 1] - x[i]) / (d[i + 1] - d[i])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='run')
    ap.add_argument('--out', default='run/mu0_summary.json')
    a = ap.parse_args()
    rows = []
    for tag, mu0 in CASES:
        f = Path(a.run) / f'pulse_{tag}.npz'
        if not f.exists():
            print(f'{f} not found, skipped'); continue
        z = np.load(f); x = z['xw']; s = back_share(z['wss'][:, 0])
        ux = z['ux']; back = (ux < 0) & ~z['solid'][None] & (z['x'] > 0)[None, :, None]
        c = crossings(x, s, 0.25)
        last = float(x[(x > 0) & (s > 0)].max())
        r = dict(run=tag, mu0_Pa_s=mu0, quarter_beat_from_D=round(float(c[0]), 3),
                 quarter_beat_to_D=round(float(c[-1]), 3), last_backward_point_D=round(last, 2),
                 median_viscosity_ratio_backflow=round(float(np.median(z['nu'][back].astype(float))), 2))
        rows.append(r); print(r)
    Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
