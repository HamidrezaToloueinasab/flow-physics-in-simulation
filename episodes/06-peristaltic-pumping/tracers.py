"""
Tracer paths for the episode 06 video, from the fields written by fields.py.

Tracers fill a window two wavelengths long at t = 0 (on a jittered grid, so the dye looks even) and are followed in
the lab frame. The lab-frame flow repeats every wavelength in x, so a tracer leaving the window on the right is
shown again on the left (x modulo the window): exact, not an approximation.
Also writes the trapped-region outline (wave frame): the psi = 0 streamline that leaves the centreline.

Usage: python tracers.py --run run_video --phi 0.7 --periods 4 --fpp 90 --n 30000
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402

from fields import Field, track                       # noqa: E402


def outline(d):
    """Closed-streamline (trapped bolus) boundary in the wave frame, upper half: list of (xi, y) arrays."""
    xi, eta, psi = d['xi'], d['eta'], d['psi']
    y = eta[None, :] * d['h'][:, None]
    X = np.repeat(xi[:, None], len(eta), 1)
    cs = plt.contour(X, y, psi, levels=[0.0])
    paths = []
    for seg in cs.allsegs[0]:
        if seg[:, 1].max() > 0.05 and len(seg) > 10:
            paths.append(seg)
    plt.close('all')
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='run_video')
    ap.add_argument('--phi', type=float, required=True)
    ap.add_argument('--periods', type=float, default=4)
    ap.add_argument('--fpp', type=int, default=90, help='frames per wave period')
    ap.add_argument('--n', type=int, default=30000)
    ap.add_argument('--sub', type=int, default=3, help='RK4 steps per frame')
    a = ap.parse_args()
    run = Path(a.run)
    d = dict(np.load(run / f'field_phi{a.phi:g}.npz'))
    F = Field(d)
    lam = float(d['lam']); W = 2 * lam
    rng = np.random.default_rng(3)
    nx = int(np.sqrt(a.n * W / 4)); ny = int(a.n / nx * 1.6)
    gx, gy = np.meshgrid((np.arange(nx) + 0.5) * W / nx, np.linspace(-1, 1, ny) * (1 + a.phi))
    x = (gx + rng.uniform(-0.5, 0.5, gx.shape) * W / nx).ravel()
    y = (gy + rng.uniform(-0.5, 0.5, gy.shape) * 2 * (1 + a.phi) / ny).ravel()
    keep = np.abs(y) < F.h(x) * 0.995
    x, y = x[keep], y[keep]
    x0, y0 = x.copy(), y.copy()
    nf = int(round(a.periods * a.fpp)) + 1
    dt_f = lam / a.fpp
    X = np.empty((nf, len(x)), np.float32); Y = np.empty_like(X)
    X[0], Y[0] = x, y
    for f in range(1, nf):
        x, y = track(F, x, y, dt_f, dt_f / a.sub, t0=(f - 1) * dt_f)
        X[f], Y[f] = x, y
        if f % 30 == 0:
            print(f'phi {a.phi}: frame {f}/{nf - 1}', flush=True)
    t = np.arange(nf) * dt_f
    np.savez_compressed(run / f'tracers_phi{a.phi:g}.npz', t=t, X=X, Y=Y, x0=x0, y0=y0, lam=lam, phi=a.phi,
                        theta=float(d['theta']))
    paths = outline(d)
    np.savez_compressed(run / f'outline_phi{a.phi:g}.npz', *paths)
    drift = float((X[-1] - X[0]).mean() / t[-1])
    print(json.dumps(dict(phi=a.phi, tracers=len(x0), frames=nf, mean_speed=drift, theta=float(d['theta']),
                          outline_pieces=len(paths))))


if __name__ == '__main__':
    main()
