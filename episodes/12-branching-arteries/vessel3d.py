"""Draws the simulated junctions in 3D: ray casting of the vessel wall, wall shear on the wall, flow lines inside."""
import glob
import json
import os
from pathlib import Path

import numba as nb
import numpy as np
from scipy.interpolate import CubicSpline

from branch import Vessel, NU

DATA = Path(os.environ.get('RUN_DIR', 'run'))             # set by the --data option of video.py


def runs():
    J = [json.load(open(p)) for p in glob.glob(str(DATA / 'j_*.json'))]
    return [max((j for j in J if j['ratio'] == r), key=lambda j: j['R']) for r in sorted({j['ratio'] for j in J})]


def costs():
    """Ratio, pumping power and blood upkeep of each run, and splines, as shares of the lowest total cost."""
    s = runs(); x = np.array([j['ratio'] for j in s]); p = np.array([j['power'] for j in s]); b = np.array([2 * j['volume'] / np.pi for j in s])
    P, B = CubicSpline(x, p * x ** 4), CubicSpline(x, b); t = np.linspace(.6, 1, 2001); tot = P(t) / t ** 4 + B(t); m = tot.min()
    return x, p / m, b / m, (lambda r: P(r) / r ** 4 / m), (lambda r: B(r) / m), t[tot.argmin()]


class Case:
    """One run on a dense grid (a quarter; the rest by symmetry): level function, speed and strain rate."""

    def __init__(self, ratio):
        p = [j for j in runs() if abs(j['ratio'] - ratio) < 2e-3][0]; c = DATA / f"dense_{p['ratio']:.4f}.npz"
        if not c.exists():
            z = np.load(DATA / f"j_{p['ratio']:.4f}_R{p['R']}.npz"); P = z['P'].astype(int); A = z['A']; R = int(z['R']); U = float(z['U'])
            nx, ny, nz = P[:, 0].max() + 1, int(4.1 * R), int(1.4 * R); V = Vessel(p['ratio'])
            I, J, K = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij')
            F = V((V.x0 + I / R).ravel(), ((J + .5) / R).ravel(), ((K + .5) / R).ravel()).reshape(I.shape)
            D = np.zeros((nx, ny, nz, 9), np.float32); D[P[:, 0], P[:, 1], P[:, 2]] = np.c_[A[:, 1:4] / U, A[:, 4:10] * 2 * R / (4 * U)]
            np.savez(c, F=F.astype(np.float32), D=D, R=R, x0=V.x0)
        z = np.load(c); self.F, self.D, self.R, self.x0, self.ratio = z['F'], z['D'], float(z['R']), float(z['x0']), p['ratio']

    def lines(self, seeds, xs=-3.0, ds=.03, n=700):
        return trace(self.D, self.F, self.R, self.x0, np.array([[xs, a, b] for a, b in seeds], float), ds, n)


@nb.njit(fastmath=True, inline='always')
def tri(G, R, x0, x, y, z):
    a = min(max((x - x0) * R, 0.), G.shape[0] - 1.001); b = min(max(abs(y) * R - .5, 0.), G.shape[1] - 1.001); c = min(max(abs(z) * R - .5, 0.), G.shape[2] - 1.001)
    i, j, k = int(a), int(b), int(c); a -= i; b -= j; c -= k
    return ((1 - a) * ((1 - b) * ((1 - c) * G[i, j, k] + c * G[i, j, k + 1]) + b * ((1 - c) * G[i, j + 1, k] + c * G[i, j + 1, k + 1]))
            + a * ((1 - b) * ((1 - c) * G[i + 1, j, k] + c * G[i + 1, j, k + 1]) + b * ((1 - c) * G[i + 1, j + 1, k] + c * G[i + 1, j + 1, k + 1])))


@nb.njit(fastmath=True, inline='always')
def tri9(D, m, R, x0, x, y, z):
    a = min(max((x - x0) * R, 0.), D.shape[0] - 1.001); b = min(max(abs(y) * R - .5, 0.), D.shape[1] - 1.001); c = min(max(abs(z) * R - .5, 0.), D.shape[2] - 1.001)
    i, j, k = int(a), int(b), int(c); a -= i; b -= j; c -= k; v = 0.
    for p in range(2):
        for q in range(2):
            for r in range(2):
                v += (a if p else 1 - a) * (b if q else 1 - b) * (c if r else 1 - c) * D[i + p, j + q, k + r, m]
    return v


@nb.njit(fastmath=True)
def grad(F, R, x0, x, y, z):
    h = 1.5 / R
    a = tri(F, R, x0, x + h, y, z) - tri(F, R, x0, x - h, y, z); b = tri(F, R, x0, x, y + h, z) - tri(F, R, x0, x, y - h, z)
    c = tri(F, R, x0, x, y, z + h) - tri(F, R, x0, x, y, z - h); s = (a * a + b * b + c * c) ** .5 + 1e-12
    return a / s, b / s, c / s


@nb.njit(fastmath=True)
def shear(F, D, R, x0, x, y, z, a, b, c):
    """Wall shear over the parent's: tangential traction 2 and 4 cells inside, continued in a straight line to the wall."""
    y0, z0 = abs(y), abs(z); b = b if y >= 0 else -b; c = c if z >= 0 else -c; t = np.zeros(2)
    for m in range(2):
        e = (2. + 2. * m) / R; X, Y, Z = x - e * a, y0 - e * b, z0 - e * c; S = np.empty(6)
        sy = 1. if Y >= 0 else -1.; sz = 1. if Z >= 0 else -1.
        for q in range(6):
            S[q] = tri9(D, 3 + q, R, x0, X, Y, Z)
        S[3] *= sy; S[4] *= sz; S[5] *= sy * sz
        p = S[0] * a + S[3] * b + S[4] * c; q_ = S[3] * a + S[1] * b + S[5] * c; r = S[4] * a + S[5] * b + S[2] * c
        n = p * a + q_ * b + r * c; t[m] = ((p - n * a) ** 2 + (q_ - n * b) ** 2 + (r - n * c) ** 2) ** .5
    return max(2 * t[0] - t[1], 0.)


@nb.njit(parallel=True, fastmath=True)
def cast(F, D, R, x0, O, ex, ey, ev, W, H, px, xmin, xmax):
    """Orthographic view. Per pixel, front and back wall: hit, normal (3), shear, depth."""
    out = np.zeros((H, W, 2, 6), np.float32)
    for j in nb.prange(H):
        for i in range(W):
            u, v = (i + .5 - W / 2) * px, (H / 2 - j - .5) * px
            o = O + u * ex + v * ey; t = -7.; hit = 0; prev = 1.; st = .04
            while t < 7. and hit < 2:
                x, y, z = o[0] + t * ev[0], o[1] + t * ev[1], o[2] + t * ev[2]
                if abs(z) > 1.35 or abs(y) > 4.:
                    st = .04; t += st; prev = 1.; continue
                f = tri(F, R, x0, x, y, z)
                if (prev > 0) != (f > 0) and t > -6.99:
                    lo, hi = t - st, t
                    for _ in range(14):
                        m = (lo + hi) / 2; g = tri(F, R, x0, o[0] + m * ev[0], o[1] + m * ev[1], o[2] + m * ev[2])
                        if (g > 0) == (prev > 0): lo = m
                        else: hi = m
                    x, y, z = o[0] + hi * ev[0], o[1] + hi * ev[1], o[2] + hi * ev[2]
                    if xmin < x < xmax:
                        a, b, c = grad(F, R, x0, x, y, z); k = 0 if f < 0 else 1; hit = max(hit, k + 1)
                        if out[j, i, k, 0] == 0 or k == 1:
                            out[j, i, k, 0] = 1; out[j, i, k, 1] = a * ex[0] + b * ex[1] + c * ex[2]; out[j, i, k, 2] = a * ey[0] + b * ey[1] + c * ey[2]
                            out[j, i, k, 3] = -(a * ev[0] + b * ev[1] + c * ev[2]); out[j, i, k, 4] = shear(F, D, R, x0, x, y, z, a, b, c); out[j, i, k, 5] = hi
                prev = f; st = max(abs(f) * .7, .012); t += st
    return out


@nb.njit(fastmath=True)
def trace(D, F, R, x0, s, ds, n):
    L = np.full((len(s), n, 4), np.nan)
    for m in range(len(s)):
        p = s[m].copy()
        for i in range(n):
            if tri(F, R, x0, p[0], p[1], p[2]) > -1.2 / R or p[0] > 10.9: break
            q = p.copy(); v = np.zeros(3)
            for k in range(2):
                v = np.array([tri9(D, 0, R, x0, q[0], q[1], q[2]), tri9(D, 1, R, x0, q[0], q[1], q[2]) * (1. if q[1] >= 0 else -1.), tri9(D, 2, R, x0, q[0], q[1], q[2]) * (1. if q[2] >= 0 else -1.)])
                sp = (v ** 2).sum() ** .5 + 1e-9
                if k == 0: q = p + .5 * ds * v / sp
            L[m, i, 0] = p[0]; L[m, i, 1] = p[1]; L[m, i, 2] = p[2]; L[m, i, 3] = sp; p = p + ds * v / sp
    return L


class Camera:
    """Flow runs up the picture. yaw turns the vessel about its long axis, pitch tips it towards the viewer (degrees)."""

    def __init__(self, yaw=28, pitch=12, centre=(3., 0, 0)):
        a, b = np.radians([yaw, pitch]); self.O = np.array(centre, float)
        ex = np.array([0, np.cos(a), np.sin(a)]); f = np.array([0, -np.sin(a), np.cos(a)]); up = np.array([1., 0, 0])
        self.ex = ex; self.ey = np.cos(b) * up + np.sin(b) * f; self.ev = np.cross(self.ey, ex); self.ev /= np.linalg.norm(self.ev)

    def project(self, X):
        d = X - self.O
        return d @ self.ex, d @ self.ey

    def view(self, case, W, H, height, ss=2, xmin=-4., xmax=10.):
        """height: picture height in parent radii."""
        return cast(case.F, case.D, case.R, case.x0, self.O, self.ex, self.ey, self.ev, W * ss, H * ss, height / (H * ss), xmin, xmax)


def halve(a, ss=2):
    return a.reshape(a.shape[0] // ss, ss, a.shape[1] // ss, ss, -1).mean((1, 3))
