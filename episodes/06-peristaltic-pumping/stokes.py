"""
Peristaltic pumping in a 2D channel at zero Reynolds number, solved in the wave frame.

Walls y = +-h(xi), h = 1 + phi sin(2 pi xi / lam): lengths by the mean half-width a, speeds by the wave speed c,
pressure by mu c / a. In the wave frame the walls keep their shape, the flow is steady and the wall material
slides along itself: u = -1 on the wall (v then follows, since the wall is a streamline).

Streamfunction psi (u = psi_y, v = -psi_x), biharmonic equation, upper half only (psi odd in y):
    psi = 0, psi_yy = 0 on the centreline;   psi = Qh, psi_y = -1 on the wall,
Qh = half the wave-frame flow rate. Mapped coordinates eta = y / h(xi) in [0, 1]; Fourier in xi, Chebyshev in eta;
derivatives by the chain rule on the grid, one dense linear solve per case.
Pressure rise per wavelength from the x-momentum equation on the centreline, dp/dx = d/dy (laplacian psi).
Everything is linear in Qh, so two solves give the whole pumping line.

Time-mean flow (lab frame) Theta = Qbar / (2 a c) = Qh + 1.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np


def cheb01(m):
    """Chebyshev points on [0, 1] (eta = 0 first) and the differentiation matrix."""
    x = np.cos(np.pi * np.arange(m + 1) / m)                 # 1 .. -1
    c = np.hstack([2, np.ones(m - 1), 2]) * (-1) ** np.arange(m + 1)
    X = np.tile(x, (m + 1, 1)).T
    D = np.outer(c, 1 / c) / (X - X.T + np.eye(m + 1))
    D -= np.diag(D.sum(1))
    eta = (1 - x) / 2                                         # 0 .. 1
    return eta, -2 * D                                        # d/deta = -2 d/dx


def fourier(n, period):
    """Spectral first-derivative matrix for n periodic points (n even)."""
    k = np.arange(n)
    col = np.zeros(n)
    col[1:] = 0.5 * (-1) ** k[1:] / np.tan(np.pi * k[1:] / n)
    D = np.array([np.roll(col, i) for i in range(n)]).T        # D[i, j] = col[i - j]
    return D * (2 * np.pi / period)


class Channel:
    def __init__(self, phi, lam, nx=64, ny=32):
        self.phi, self.lam, self.nx, self.ny = phi, lam, nx, ny
        self.xi = np.arange(nx) * lam / nx
        self.h = 1 + phi * np.sin(2 * np.pi * self.xi / lam)
        self.hp = phi * 2 * np.pi / lam * np.cos(2 * np.pi * self.xi / lam)
        self.eta, De = cheb01(ny)
        Dxi = fourier(nx, lam)
        Ix, Ie = np.eye(nx), np.eye(ny + 1)
        H = np.repeat(self.h, ny + 1)                           # index = i * (ny + 1) + j
        HP = np.repeat(self.hp, ny + 1)
        ETA = np.tile(self.eta, nx)
        De_full = np.kron(Ix, De)
        self.Dy = De_full / H[:, None]
        self.Dx = np.kron(Dxi, Ie) - (ETA * HP / H)[:, None] * De_full
        self.L = self.Dx @ self.Dx + self.Dy @ self.Dy
        # coupled second-order system (better conditioned than the squared Laplacian):
        #   L psi + w = 0,  L w = 0,  unknowns [psi, w] (w = vorticity, -laplacian psi)
        # axis (eta = 0): psi = 0 (psi rows), w = 0 (w rows; equivalent to psi_yy = 0 since psi_xx = 0 there)
        # wall (eta = 1): psi = Qh (psi rows), psi_y = -1 (w rows)
        n = nx * (ny + 1)
        I = np.eye(n)
        A = np.block([[self.L, I], [np.zeros((n, n)), self.L]])
        self.n = n
        self.rows = dict(axis=np.arange(nx) * (ny + 1), wall=np.arange(nx) * (ny + 1) + ny)
        for r in self.rows['axis']:
            A[r] = 0; A[r, r] = 1                               # psi = 0
            A[n + r] = 0; A[n + r, n + r] = 1                   # w = 0
        for r in self.rows['wall']:
            A[r] = 0; A[r, r] = 1                               # psi = Qh
            A[n + r] = 0; A[n + r, :n] = self.Dy[r]             # psi_y = -1
        self.A = A

    def solve(self, Qh):
        b = np.zeros(2 * self.n)
        b[self.rows['wall']] = Qh
        b[self.n + self.rows['wall']] = -1.0
        x = np.linalg.solve(self.A, b)
        psi, w = x[:self.n], x[self.n:]
        dpdx = -(self.Dy @ w)[self.rows['axis']]                # x-momentum: dp/dx = d/dy(lap psi) = -w_y
        return psi, float(dpdx.mean() * self.lam)               # pressure rise over one wavelength

    def pumping_line(self):
        """Theta at zero pressure rise, and the pressure rise of a blocked pump (Theta = 0)."""
        _, dp0 = self.solve(0.0)
        _, dp1 = self.solve(1.0)
        slope = dp1 - dp0                                       # d(dP)/d(Qh)
        theta0 = 1 - dp0 / slope                                # Qh* = -dp0 / slope
        return dict(theta0=theta0, dp_blocked=dp0 - slope)      # Theta = 0 means Qh = -1


def lubrication(phi, lam):
    I2, I3 = (1 - phi**2) ** -1.5, (1 + phi**2 / 2) * (1 - phi**2) ** -2.5
    return dict(theta0=3 * phi**2 / (2 + phi**2), dp_blocked=3 * (I3 - I2) * lam)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('check', choices=['longwave', 'grid'])
    ap.add_argument('--out', default='run')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    if a.check == 'longwave':
        for phi in (0.3, 0.6, 0.9):
            for lam in (6.25, 12.5, 25, 50, 100, 200):
                t0 = time.time()
                r = Channel(phi, lam, 96, 32).pumping_line()
                th = lubrication(phi, lam)
                rows.append(dict(phi=phi, lam=lam, **r, theory=th,
                                 rel_theta=r['theta0'] / th['theta0'] - 1, rel_dp=r['dp_blocked'] / th['dp_blocked'] - 1,
                                 secs=round(time.time() - t0, 1)))
                print(json.dumps({k: (round(v, 8) if isinstance(v, float) else v) for k, v in rows[-1].items() if k != 'theory'}), flush=True)
    else:
        for phi, lam in ((0.6, 10.0), (0.9, 10.0), (0.9, 50.0)):
            for nx, ny in ((32, 16), (64, 24), (96, 32), (128, 32), (192, 40), (256, 40)):
                t0 = time.time()
                r = Channel(phi, lam, nx, ny).pumping_line()
                rows.append(dict(phi=phi, lam=lam, nx=nx, ny=ny, **r, secs=round(time.time() - t0, 1)))
                print(json.dumps(rows[-1]), flush=True)
    (out / f'{a.check}.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
