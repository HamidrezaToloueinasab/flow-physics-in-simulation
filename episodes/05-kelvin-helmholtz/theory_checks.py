"""Follow-up eigenvalue checks for episode 05 (no time stepping)."""
import json
from pathlib import Path

import numpy as np
import scipy.linalg as sl

from kh_spectral import cheb, growth_rate


def growth_clamped(alpha, nu, half, n=200):
    """Unstratified Orr-Sommerfeld problem with zero velocity at the walls (psi = psi' = 0)."""
    x, D = cheb(n)
    z = half * x[1:-1]
    D2 = (D @ D)[1:-1, 1:-1] / half ** 2
    S = np.diag(np.hstack([0, 1 / (1 - x[1:-1] ** 2), 0]))          # clamped fourth derivative (Trefethen)
    D4 = (np.diag(1 - x ** 2) @ np.linalg.matrix_power(D, 4) - 8 * np.diag(x) @ np.linalg.matrix_power(D, 3)
          - 12 * D @ D) @ S
    D4 = D4[1:-1, 1:-1] / half ** 4
    I = np.eye(n - 1)
    Lap = D2 - alpha ** 2 * I
    U = np.tanh(z)
    Upp = -2 * U / np.cosh(z) ** 2
    A = nu * (D4 - 2 * alpha ** 2 * D2 + alpha ** 4 * I) - 1j * alpha * np.diag(U) @ Lap + 1j * alpha * np.diag(Upp)
    s = sl.eigvals(A, Lap)
    s = s[np.isfinite(s)]
    s = s[np.abs(s) < 50]
    return float(s[np.argmax(s.real)].real)


out = {}
print('1. Boujo et al.: alpha 0.45, Re 100, walls at +-5, published 0.1676')
out['boujo'] = dict(published=0.1676, free_slip=growth_rate(0.45, 0, 0.01, 0.01, 5.0, 200)[0],
                    clamped={n: growth_clamped(0.45, 0.01, 5.0, n) for n in (60, 80, 100, 120)})
print(json.dumps(out['boujo']))

print('2. inviscid J = 0: effect of the wall distance')
out['walls'] = {h: {al: growth_rate(al, 0, 0, 0, h, 300)[0] for al in (0.40, 0.4446, 0.45, 0.50)} for h in (6., 8., 12., 16.)}
print(json.dumps(out['walls']))

print('3. boundary J = alpha (1 - alpha), small viscosity, two resolutions')
out['boundary'] = []
for Re in (1e3, 1e4):
    for al in (0.3, 0.5, 0.7):
        for f in (0.8, 0.95, 1.05, 1.2):
            J = f * al * (1 - al)
            g = [growth_rate(al, J, 1 / Re, 1 / Re, 8.0, n) for n in (240, 360)]
            r = dict(Re=Re, alpha=al, factor=f, J=J, growth=g[1][0], freq=g[1][1], change=g[1][0] - g[0][0])
            out['boundary'].append(r)
            print(f"Re {Re:7.0f} alpha {al} J = {f:.2f} x a(1-a) = {J:.4f}  growth {r['growth']:+.6f} freq {r['freq']:+.4f} change {r['change']:+.1e}")

print('4. growth at alpha = 0.5, Re = 1000, against J')
out['vsJ'] = [dict(J=J, growth=g[0], freq=g[1]) for J in (0.2, 0.22, 0.24, 0.245, 0.25, 0.255, 0.26, 0.28, 0.30)
              for g in [growth_rate(0.5, J, 1e-3, 1e-3, 8.0, 240)]]
for r in out['vsJ']:
    print(f"J {r['J']:.3f} growth {r['growth']:+.6f} freq {r['freq']:+.4f}")
Path('run').mkdir(exist_ok=True)
Path('run/theory_checks.json').write_text(json.dumps(out, indent=2))
