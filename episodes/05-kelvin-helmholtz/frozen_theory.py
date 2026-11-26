"""Frozen-profile linear theory: tanh profile spread by diffusion for time t, then the eigenvalue problem for that profile.

Run directly to write the growth curves that the figures draw: python frozen_theory.py run_b
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as sl

from kh_spectral import cheb


def diffused(t, zq, nu):
    """tanh spread for time t with viscosity nu (heat kernel, walls far away): U, U', U''."""
    if t == 0:
        th, se2 = np.tanh(zq), 1 / np.cosh(zq) ** 2
        return th, se2, -2 * th * se2
    s, w = np.polynomial.hermite.hermgauss(60)
    y = zq[:, None] - 2 * np.sqrt(nu * t) * s[None, :]
    w = w / np.sqrt(np.pi)
    th, se2 = np.tanh(y), 1 / np.cosh(y) ** 2
    return (th * w).sum(1), (se2 * w).sum(1), (-2 * th * se2 * w).sum(1)


def frozen(t, J, half, nu, alpha, n=360):
    """Largest growth rate and its frequency at time t (Pr = 1)."""
    x, D = cheb(n)
    z = half * x[1:-1]
    D2 = (D @ D)[1:-1, 1:-1] / half ** 2
    U, Uz, Uzz = diffused(t, z, nu)
    I = np.eye(len(z))
    Lap = D2 - alpha ** 2 * I
    W = 1j * alpha * np.linalg.inv(Lap)
    adv = -1j * alpha * np.diag(U)
    A = np.block([[adv + np.diag(Uzz) @ W + nu * Lap, 1j * alpha * J * I], [-np.diag(Uz) @ W, adv + nu * Lap]])
    s = sl.eigvals(A)
    k = int(np.argmax(s.real))
    return float(s[k].real), float(s[k].imag)


if __name__ == '__main__':
    run = Path(sys.argv[1])
    m = json.loads(next(q for q in sorted(run.glob('movie*.json')) if q.name != 'movie_analysis.json').read_text())
    ts = np.arange(0, 81, 4.0)
    out = dict(t=ts.tolist())
    for J in (0.0, 0.15):
        out[f'{J:g}'] = [frozen(t, J, m['half'], 1 / m['Re'], m['alpha'])[0] for t in ts]
        print(J, [round(g, 5) for g in out[f'{J:g}']])
    (run / 'theory_curve.json').write_text(json.dumps(out, indent=1))
