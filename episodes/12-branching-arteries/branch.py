"""Steady laminar flow through a symmetric Y-junction of round vessels, in 3D.

Lattice Boltzmann, D3Q19, two relaxation times, incompressible equilibrium, linearly interpolated bounce-back on the
curved wall (Bouzidi et al.). Only the fluid nodes are stored. The planes y = 0 and z = 0 are symmetry planes, so a
quarter of the junction is computed. Lengths are in parent radii R; the parent runs along x and ends at x = 0, the
daughters bend apart and run along x again.

  python branch.py pipe     --R 8 12 16 24                    # straight pipe against Poiseuille
  python branch.py junction --ratio 0.7937 --R 12 16 24 32    # grid study
  python branch.py junction --ratio 0.6 0.7 0.9 --R 24        # branch sizes
"""
import argparse
import json
import time
from pathlib import Path

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

C = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
              [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0], [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
              [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1]])
W = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12)
LOOK = {tuple(c): q for q, c in enumerate(C)}
OPP = np.array([LOOK[tuple(-c)] for c in C])
RE = 30.0                                  # parent: mean speed x diameter / viscosity
NU = 0.64 / 15                             # lattice viscosity, the same on every grid (speed falls as 1/R)
L_IN, L_BEND, L_OUT, H, TAPER = 5.0, 6.0, 6.0, 2.6, 2.5


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * t * (10 - 15 * t + 6 * t * t)


class Vessel:
    """Level function in parent radii: negative inside, about the distance to the wall."""

    def __init__(self, ratio=None):
        self.ratio = ratio
        self.x0, self.x1 = (-L_IN, L_BEND + L_OUT) if ratio else (0.0, 10.0)
        if ratio:
            x = np.arange(-L_IN - 1, L_BEND + L_OUT + 1, 0.004)
            self.cx, self.cy = x, H * smooth(x / L_BEND)
            self.r = 1 + (ratio - 1) * smooth(x / TAPER)
            self.tree = cKDTree(np.c_[self.cx, self.cy])

    def one(self, x, y, z):
        """Distance to one daughter's tube; the two nearest centre-line samples are joined by a straight piece."""
        _, i = self.tree.query(np.c_[x, y])
        best = np.full(x.shape, np.inf)
        for a in (np.clip(i - 1, 0, len(self.cx) - 2), np.clip(i, 0, len(self.cx) - 2)):
            dx, dy = self.cx[a + 1] - self.cx[a], self.cy[a + 1] - self.cy[a]
            t = np.clip(((x - self.cx[a]) * dx + (y - self.cy[a]) * dy) / (dx * dx + dy * dy), 0, 1)
            d = np.sqrt((x - self.cx[a] - t * dx) ** 2 + (y - self.cy[a] - t * dy) ** 2 + z * z)
            best = np.minimum(best, d - self.r[a] - t * (self.r[a + 1] - self.r[a]))
        return best

    def __call__(self, x, y, z):
        if not self.ratio:
            return np.sqrt(y * y + z * z) - 1
        a, b = self.one(x, y, z), self.one(x, -y, z)
        k = 0.2 * smooth((x - 0.3) / 1.0) + 1e-9            # rounds the edge where the two daughters part
        h = np.clip(k - np.abs(a - b), 0, None) / k
        return np.minimum(a, b) - h * h * k / 4


def build(V, R):
    """Fluid nodes and, for every node and direction, where its population comes from (one source, or two at walls)."""
    nx = int(round((V.x1 - V.x0) * R)) + 1
    ny = int(np.ceil(((H + 1.2) if V.ratio else 1.1) * R)); nz = int(np.ceil(1.1 * R))
    I, J, K = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij')
    pos = lambda i, j, k: (V.x0 + i / R, (j + .5) / R, (k + .5) / R)            # noqa: E731
    F = V(*[a.ravel() for a in pos(I, J, K)]).reshape(I.shape)
    ids = np.full(F.shape, -1, np.int64); ins = F < 0; n = int(ins.sum()); ids[ins] = np.arange(n)
    P = np.argwhere(ins)
    s1 = np.empty((n, 19), np.int64); s2 = np.full((n, 19), -1, np.int64); wa = np.ones((n, 19))
    nwall = 0

    def source(p, q):
        """Flat index of direction q at lattice position p, through the symmetry planes; -1 if not fluid."""
        i, j, k = p.T; my, mz = j < 0, k < 0
        jj, kk = np.where(my, -1 - j, j), np.where(mz, -1 - k, k)
        ok = (i >= 0) & (i < nx) & (jj < ny) & (kk < nz)
        node = np.where(ok, ids[np.clip(i, 0, nx - 1), np.clip(jj, 0, ny - 1), np.clip(kk, 0, nz - 1)], -1)
        c = C[q]; qq = np.empty(len(p), np.int64)
        for a in (0, 1):
            for b in (0, 1):
                qq[(my == a) & (mz == b)] = LOOK[(c[0], -c[1] if a else c[1], -c[2] if b else c[2])]
        return np.where(node >= 0, node * 19 + qq, -1)

    me = np.arange(n)
    for q in range(19):
        s = source(P - C[q], q); up = P - C[q]
        endx = (up[:, 0] < 0) | (up[:, 0] >= nx)               # beyond the ends: overwritten by the end conditions
        s1[:, q] = np.where(s >= 0, s, me * 19 + OPP[q])
        w = np.where((s < 0) & ~endx)[0]
        if len(w):
            nwall += len(w)
            lo, hi = np.zeros(len(w)), np.ones(len(w)); a = P[w].astype(float); c = -C[q]
            for _ in range(26):                               # wall position along the link, 0 (node) to 1
                t = (lo + hi) / 2; b = a + t[:, None] * c
                g = V(V.x0 + b[:, 0] / R, np.abs((b[:, 1] + .5) / R), (b[:, 2] + .5) / R) < 0
                lo, hi = np.where(g, t, lo), np.where(g, hi, t)
            d = np.clip((lo + hi) / 2, 1e-3, 1); far = source(P[w] + C[q], OPP[q])
            near = d < .5
            use = near & (far >= 0)
            s2[w[use], q] = far[use]; wa[w[use], q] = 2 * d[use]
            s2[w[~near], q] = w[~near] * 19 + q; wa[w[~near], q] = 1 / (2 * d[~near])
    at = np.flatnonzero(s2.ravel() >= 0)
    return dict(n=n, P=P, s1=s1.astype(np.int32), at=at, s2=s2.ravel()[at], wa=wa.ravel()[at], nx=nx, ids=ids, walls=nwall, F=F[ins])


@nb.njit(fastmath=True, inline='always')
def moments(g):
    r = 0.0; x = 0.0; y = 0.0; z = 0.0
    for q in range(19):
        r += g[q]; x += g[q] * C[q, 0]; y += g[q] * C[q, 1]; z += g[q] * C[q, 2]
    return r, x, y, z


@nb.njit(fastmath=True, inline='always')
def eq(q, r, x, y, z):
    cu = C[q, 0] * x + C[q, 1] * y + C[q, 2] * z
    return W[q] * (r + 3 * cu + 4.5 * cu * cu - 1.5 * (x * x + y * y + z * z))


@nb.njit(parallel=True, fastmath=True)
def collide(f, wp, wm):
    for i in nb.prange(f.shape[0]):
        g = f[i]; r, x, y, z = moments(g)
        g[0] -= wp * (g[0] - eq(0, r, x, y, z))
        for q in range(1, 19, 2):                             # opposite directions are neighbours in the list
            a, b = g[q], g[q + 1]; ea, eb = eq(q, r, x, y, z), eq(q + 1, r, x, y, z)
            s = .5 * wp * (a + b - ea - eb); d = .5 * wm * (a - b - ea + eb)
            g[q] = a - s - d; g[q + 1] = b - s + d


@nb.njit(parallel=True, fastmath=True)
def stream(f, h, s1, at, s2, wa):
    F = f.ravel(); H = h.ravel()
    for i in nb.prange(f.shape[0]):
        for q in range(19):
            h[i, q] = F[s1[i, q]]
    for m in nb.prange(len(at)):                              # walls: a second source, linear interpolation
        H[at[m]] = wa[m] * H[at[m]] + (1 - wa[m]) * F[s2[m]]


@nb.njit(fastmath=True)
def ends(h, a, an, ua, b, bn, amp):
    """Inlet: given speed; outlet: given pressure (0). The rest is taken from the next plane."""
    for m in range(len(a)):
        g = h[an[m]]; r, x, y, z = moments(g)
        for q in range(19):
            h[a[m], q] = eq(q, r, amp * ua[m], 0., 0.) + g[q] - eq(q, r, x, y, z)
    for m in range(len(b)):
        g = h[bn[m]]; r, x, y, z = moments(g)
        for q in range(19):
            h[b[m], q] = eq(q, 0., x, y, z) + g[q] - eq(q, r, x, y, z)


@nb.njit(parallel=True, fastmath=True)
def fields(f, tau):
    n = f.shape[0]; out = np.empty((n, 10))
    for i in nb.prange(n):
        g = f[i]; r, x, y, z = moments(g)
        out[i, 0] = r / 3; out[i, 1] = x; out[i, 2] = y; out[i, 3] = z
        p = np.zeros(6)
        for q in range(19):
            e = g[q] - eq(q, r, x, y, z); a, b, c = C[q]
            p[0] += e * a * a; p[1] += e * b * b; p[2] += e * c * c; p[3] += e * a * b; p[4] += e * a * c; p[5] += e * b * c
        for k in range(6):
            out[i, 4 + k] = -1.5 / tau * p[k]                 # strain rate xx yy zz xy xz yz
    return out


def solve(V, R, tol=2e-7, most=400000):
    t0 = time.time(); G = build(V, R); tb = time.time() - t0
    U = RE * NU / (2 * R); tau = 3 * NU + .5; wp = 1 / tau; wm = 1 / (.5 + (3 / 16) / (tau - .5))
    P = G['P']; y2 = ((P[:, 1] + .5) ** 2 + (P[:, 2] + .5) ** 2) / R ** 2
    a = np.where(P[:, 0] == 0)[0]; b = np.where(P[:, 0] == G['nx'] - 1)[0]; ids = G['ids']
    an = ids[1, P[a, 1], P[a, 2]]; bn = ids[-2, P[b, 1], P[b, 2]]; assert an.min() >= 0 and bn.min() >= 0
    f = np.zeros((G['n'], 19)); h = np.empty_like(f); ua = 2 * U * (1 - y2[a])
    tv = R * R / NU; chunk = int(tv / 10); probe = np.where(P[:, 0] == 2)[0]; last = 0.; k = 0; t1 = time.time()
    while k < most:
        for _ in range(chunk):
            collide(f, wp, wm); stream(f, h, G['s1'], G['at'], G['s2'], G['wa'])
            ends(h, a, an, ua, b, bn, float(smooth(k / (.5 * tv)))); f, h = h, f; k += 1
        p = f[probe].sum() / 3 / len(probe); err = abs(p - last) / abs(p); last = p
        if k > 1.5 * tv and err < tol:
            break
    sec = time.time() - t1
    out = dict(R=R, nodes=G['n'], steps=k, change=err, build_s=tb, run_s=sec, mlups=G['n'] * k / sec / 1e6)
    return G, fields(f, tau), U, out


def plane(G, A, i):
    m = G['P'][:, 0] == i
    return A[m, 0].mean(), A[m, 1].sum() * 4                 # mean pressure, flow (all four quarters)


def slope(G, A, V, R, xa, xb):
    ii = np.arange(int(round((xa - V.x0) * R)), int(round((xb - V.x0) * R)) + 1)
    return np.polyfit(ii, [plane(G, A, i)[0] for i in ii], 1)[0]


def wall_shear_section(G, A, R, i, yc, r):
    """Wall shear in a straight part, from the local strain rate: straight-line fit in the radius, taken at the wall."""
    m = G['P'][:, 0] == i; P = G['P'][m]; y = P[:, 1] + .5 - yc * R; z = P[:, 2] + .5; q = np.hypot(y, z)
    s = -2 * NU * (A[m, 7] * y + A[m, 8] * z) / q
    k = q > .4 * r * R
    return np.polyval(np.polyfit(q[k], s[k], 1), r * R)


def run_pipe(a):
    rows = []
    for R in a.R:
        V = Vessel(); G, A, U, o = solve(V, R)
        dp = -slope(G, A, V, R, 3, 7); tw = wall_shear_section(G, A, R, int(5 * R), 0, 1)
        o.update(dp_error=dp / (8 * NU * U / R ** 2) - 1, shear_error=tw / (4 * NU * U / R) - 1,
                 flow_in=plane(G, A, 2)[1], flow_out=plane(G, A, G['nx'] - 3)[1], flow_exact=np.pi * R * R * U)
        rows.append(o); print(json.dumps(o), flush=True)
    json.dump(rows, open(Path(a.out) / 'pipe.json', 'w'), indent=1)


def volume(V, n=60):
    """Vessel volume in R^3 between the two measuring planes (1 R inside each end), by fine sampling."""
    h = 1 / n; x = np.arange(V.x0 + 1 + h / 2, V.x1 - 1, h); y = np.arange(h / 2, H + 1.2, h); z = np.arange(h / 2, 1.1, h)
    v = 0.; Y, Z = np.meshgrid(y, z, indexing='ij'); Y, Z = Y.ravel(), Z.ravel()
    for xx in x[::2]:
        F = V(np.full(Y.shape, xx), Y, Z); v += np.clip(.5 - F / h, 0, 1).sum() * h * h * 2 * h
    return 4 * v


def run_junction(a):
    for ratio in a.ratio:
        V = Vessel(ratio)
        for R in a.R:
            G, A, U, o = solve(V, R); Q = np.pi * R * R * U; r = ratio
            ia, ib = int(R), G['nx'] - 1 - int(R)              # measuring planes, 1 R inside the ends
            pa, qa = plane(G, A, ia); pb, qb = plane(G, A, ib)
            ke = Q * (U ** 2 - (U / (2 * r * r)) ** 2)         # kinetic power of developed flow, in minus out
            power = Q * (pa - pb) + ke
            m = (G['P'][:, 0] > ia) & (G['P'][:, 0] < ib); e = (G['P'][:, 0] == ia) | (G['P'][:, 0] == ib)
            S2 = 2 * NU * ((A[:, 4:7] ** 2).sum(1) + 2 * (A[:, 7:10] ** 2).sum(1))
            diss = 4 * (S2[m].sum() + .5 * S2[e].sum())
            gp = -slope(G, A, V, R, -4, -2); gd = -slope(G, A, V, R, 8, 11)
            tp = wall_shear_section(G, A, R, int(2 * R), 0, 1)
            td = wall_shear_section(G, A, R, int((9.5 - V.x0) * R), H, r)
            t0 = 4 * NU * U / R
            o.update(ratio=ratio, flow_in=qa / Q, flow_out=qb / Q, power=power / (8 * np.pi * NU * U * U * R),
                     dissipation=diss / (8 * np.pi * NU * U * U * R), volume=volume(V),
                     grad_parent=gp / (2 * t0 / R), grad_daughter=gd / (2 * t0 / R),
                     shear_parent=tp / t0, shear_daughter=td / t0, max_speed=float(np.abs(A[:, 1:4]).max()))
            print(json.dumps(o), flush=True)
            json.dump(o, open(Path(a.out) / f'j_{ratio:.4f}_R{R}.json', 'w'), indent=1)
            np.savez_compressed(Path(a.out) / f'j_{ratio:.4f}_R{R}.npz', P=G['P'].astype(np.int16), A=A.astype(np.float32),
                                R=R, ratio=ratio, U=U, nu=NU, x0=V.x0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=('pipe', 'junction')); ap.add_argument('--R', type=int, nargs='+', default=[16])
    ap.add_argument('--ratio', type=float, nargs='+', default=[2 ** (-1 / 3)]); ap.add_argument('--out', default='run')
    ap.add_argument('--threads', type=int, default=0)
    a = ap.parse_args(); Path(a.out).mkdir(exist_ok=True)
    if a.threads:
        nb.set_num_threads(a.threads)
    (run_pipe if a.what == 'pipe' else run_junction)(a)
