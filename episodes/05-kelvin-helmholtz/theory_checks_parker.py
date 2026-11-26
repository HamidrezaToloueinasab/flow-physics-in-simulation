"""Eigenvalue check against Parker, Caulfield & Kerswell (arXiv:1905.04009), sec. 3.1 (no time stepping).

U = tanh z, B = tanh z, Pr = 1, walls at +-10, stress-free and insulating (d theta / dz = 0), domain one wavelength
of k = 1/2. Published: at Re = 4000, Ri_b = 0.25 a growing pair with sigma = 3.548e-6 +- 0.5229i; the steady
(Kelvin-Helmholtz) mode becomes unstable below Ri_c = 0.2494.
"""
import json
from pathlib import Path

import numpy as np
import scipy.linalg as sl

from kh_spectral import cheb


def spectrum(alpha, J, nu, half, n, insulating=True):
    x, D = cheb(n)
    D = D / half
    z = half * x
    D2 = D @ D
    U, se2 = np.tanh(z), 1 / np.cosh(z) ** 2
    i = np.arange(1, n)                                        # interior
    e = np.array([0, n])                                       # ends
    Lap = D2[np.ix_(i, i)] - alpha ** 2 * np.eye(n - 1)        # psi and om vanish at the walls
    Wom = 1j * alpha * np.linalg.inv(Lap)                      # w = i alpha Lap^{-1} om
    if insulating:
        T = -np.linalg.solve(D[np.ix_(e, e)], D[np.ix_(e, i)])  # theta at the ends from d theta / dz = 0
        LapT = D2[np.ix_(i, i)] + D2[np.ix_(i, e)] @ T - alpha ** 2 * np.eye(n - 1)
    else:
        LapT = Lap
    Ui, Upp, s2 = U[i], -2 * U[i] * se2[i], se2[i]
    adv = -1j * alpha * np.diag(Ui)
    A = np.block([[adv + np.diag(Upp) @ Wom + nu * Lap, 1j * alpha * J * np.eye(n - 1)],
                  [-np.diag(s2) @ Wom, adv + nu * LapT]])
    return sl.eigvals(A)


out = []
for n in (240, 480, 640):
    for ins in (True, False):
        s = spectrum(0.5, 0.25, 1 / 4000, 10.0, n, ins)
        # leading mode with frequency near 0.5229, and the leading overall
        near = s[np.abs(np.abs(s.imag) - 0.5229) < 0.02]
        lead = s[np.argmax(s.real)]
        b = near[np.argmax(near.real)] if len(near) else complex('nan')
        out.append(dict(n=n, insulating=ins, near=[b.real, b.imag], leading=[lead.real, lead.imag]))
        print(f'n {n} insulating {ins}: near 0.5229i {b.real:+.4e} {b.imag:+.5f}i   leading {lead.real:+.4e} {lead.imag:+.5f}i')


def steady_growth(J, n):
    """Growth rate of the steady (non-travelling) Kelvin-Helmholtz mode: near-zero frequency, largest growth."""
    s = spectrum(0.5, J, 1 / 4000, 10.0, n)
    st = s[np.abs(s.imag) < 1e-6]
    return float(st.real.max()) if len(st) else float('nan')


Js, g = [0.2480, 0.2490, 0.2492, 0.2494, 0.2496, 0.2498], {}
for n in (480, 640):
    g[n] = [steady_growth(J, n) for J in Js]
    for J, v in zip(Js, g[n]):
        print(f'n {n} J {J:.4f} steady-mode growth {v:+.3e}')
    for k in range(len(Js) - 1):
        if g[n][k] > 0 >= g[n][k + 1]:
            print('   crossing at J =', round(Js[k] + (Js[k + 1] - Js[k]) * g[n][k] / (g[n][k] - g[n][k + 1]), 5),
                  '(published about 0.2494)')
Path('run').mkdir(exist_ok=True)
Path('run/theory_parker.json').write_text(json.dumps(dict(modes=out, J=Js, steady={str(k): v for k, v in g.items()}), indent=2))
