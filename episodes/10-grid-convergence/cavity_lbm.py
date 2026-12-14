"""
Lid-driven square cavity, steady, lattice Boltzmann, and the grid convergence index (GCI) on a sequence of grids.

Cavity [0, 1] x [0, 1] in units of the side L; the top wall (lid) moves along +x at speed U, the other walls are
fixed. Re = U L / nu. N cells across; nodes at ((i + 1/2) / N, (j + 1/2) / N); walls half a cell outside the
outer nodes.

Method
  flow    D2Q9, two-relaxation-time (TRT) collision, magic parameter 1/4
  walls   half-way bounce-back; the lid by moving-wall bounce-back, f_opp = f* - 6 w rho (c . u_lid) (Ladd 1994)
  speed   diffusive scaling, U = U0 N0 / N: the lattice Mach number falls with the cell size, so the compressibility
          error falls as h^2 together with the discretisation error and the grid sequence converges to the
          incompressible answer
  steady  run until the main-vortex streamfunction changes by less than `tol` (relative) over one lid pass
          (L / U), three times in a row
  psi     psi(x, y) = int_0^y u dy' (trapezoid from the bottom wall, where psi = 0); the main-vortex minimum and
          its position from a bicubic spline around the smallest node value

GCI as in Celik et al. (2008), J. Fluids Eng. 130, 078001, Steps 1-5, eqs. 3-7.

Subcommands
  run   one or more grids:  python cavity_lbm.py run --N 64 96 128 --out run
        (--smooth: regularised lid 16 x^2 (1 - x)^2, which removes the corner singularity)
  gci   GCI for every consecutive triplet of the grids found in a folder:  python cavity_lbm.py gci --out run
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
W = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
OP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
LAMBDA = 0.25

# reference: Botella & Peyret (1998), Chebyshev collocation N = 160, Re = 1000, as tabulated in Erturk, Corke &
# Gokcol (2005), arXiv:cs/0411047, Table 1 (sign: lid moving along +x on top, psi = int u dy from the bottom)
REF = dict(psi=-0.1189366, x=0.5308, y=0.5652, source='Botella & Peyret 1998 via Erturk et al. 2005 Table 1')


@njit(parallel=True, cache=True, fastmath=True)
def step(f, fn, wp, wm, U, ux, uy, rho_o, smooth):
    nx, ny = f.shape[1], f.shape[2]
    for x in prange(nx):
        fl = np.empty(9)
        fe = np.empty(9)
        for y in range(ny):
            rho = 0.0; mx = 0.0; my = 0.0
            for k in range(9):
                v = f[k, x, y]
                fl[k] = v; rho += v; mx += CX[k] * v; my += CY[k] * v
            u = mx / rho; v_ = my / rho
            ux[x, y] = u; uy[x, y] = v_; rho_o[x, y] = rho
            usq = 1.5 * (u * u + v_ * v_)
            for k in range(9):
                cu = 3.0 * (CX[k] * u + CY[k] * v_)
                fe[k] = W[k] * rho * (1.0 + cu + 0.5 * cu * cu - usq)
            for k in range(9):
                o = OP[k]
                fp = 0.5 * (fl[k] + fl[o]); fm = 0.5 * (fl[k] - fl[o])
                ep = 0.5 * (fe[k] + fe[o]); em = 0.5 * (fe[k] - fe[o])
                post = fl[k] - wp * (fp - ep) - wm * (fm - em)
                xs = x + CX[k]; ys = y + CY[k]
                if ys >= ny:                                   # lid (corner links included)
                    Ul = U
                    if smooth:                                 # regularised lid, 16 x^2 (1 - x)^2 at the link's wall point
                        xw = (x + 0.5 + 0.5 * CX[k]) / nx
                        Ul = U * 16.0 * xw * xw * (1.0 - xw) * (1.0 - xw)
                    fn[o, x, y] = post - 6.0 * W[k] * rho * CX[k] * Ul
                elif xs < 0 or xs >= nx or ys < 0:             # fixed walls
                    fn[o, x, y] = post
                else:
                    fn[k, xs, ys] = post


class Cavity:
    def __init__(self, N, Re, U, smooth=False):
        self.N, self.Re, self.U, self.smooth = N, Re, U, smooth
        self.nu = U * N / Re
        self.wp = 1.0 / (3.0 * self.nu + 0.5)
        self.wm = 1.0 / (LAMBDA / (1.0 / self.wp - 0.5) + 0.5)
        self.f = np.empty((9, N, N))
        for k in range(9):
            self.f[k] = W[k]
        self.fn = np.empty_like(self.f)
        self.ux = np.zeros((N, N)); self.uy = np.zeros((N, N)); self.rho = np.ones((N, N))
        self.t = 0

    def advance(self, n):
        for _ in range(n):
            step(self.f, self.fn, self.wp, self.wm, self.U, self.ux, self.uy, self.rho, self.smooth)
            self.f, self.fn = self.fn, self.f
            self.t += 1

    def psi(self):
        """psi / (U L) at the nodes, rows = x, columns = y."""
        u = self.ux / self.U
        h = 1.0 / self.N
        return np.cumsum(u, axis=1) * h - 0.5 * u * h


def vortex_centre(psi):
    """Smallest streamfunction and its position, from a bicubic spline over the 9 x 9 nodes around the node minimum."""
    N = psi.shape[0]
    xn = (np.arange(N) + 0.5) / N
    i, j = np.unravel_index(np.argmin(psi), psi.shape)
    i0, i1 = max(i - 4, 0), min(i + 5, N); j0, j1 = max(j - 4, 0), min(j + 5, N)
    sp = RectBivariateSpline(xn[i0:i1], xn[j0:j1], psi[i0:i1, j0:j1], kx=3, ky=3)
    r = minimize(lambda p: float(sp(p[0], p[1])[0, 0]), x0=[xn[i], xn[j]], method='Nelder-Mead',
                 options=dict(xatol=1e-9, fatol=1e-13, maxiter=4000))
    return float(r.fun), float(r.x[0]), float(r.x[1])


def run_one(N, Re, U0, N0, tol, max_passes, out, tag='', smooth=False):
    U = U0 * N0 / N
    C = Cavity(N, Re, U, smooth)
    T = int(round(N / U))                               # steps per lid pass
    t0 = time.time(); hist = []; ok = 0; prev = None
    for p in range(1, max_passes + 1):
        C.advance(T)
        if not np.isfinite(C.ux).all():
            raise SystemExit(f'N = {N}: diverged after {p} lid passes')
        ps, xc, yc = vortex_centre(C.psi())
        ch = None if prev is None else abs(ps - prev) / abs(ps)
        hist.append([p, ps, xc, yc, ch])
        ok = ok + 1 if (ch is not None and ch < tol) else 0
        prev = ps
        if ok >= 3:
            break
    r = dict(N=N, Re=Re, U=U, smooth_lid=smooth, Mach=U * np.sqrt(3), nu=C.nu, tau=1 / C.wp, steps=C.t, passes=p, converged=ok >= 3,
             tol=tol, psi_min=ps, x=xc, y=yc, err_vs_ref=(ps - REF['psi']) / REF['psi'],
             mass_drift=float(C.rho.mean() - 1.0), seconds=time.time() - t0, history=hist)
    name = f'cavity_N{N}{tag}'
    (out / f'{name}.json').write_text(json.dumps(r, indent=1))
    np.savez_compressed(out / f'{name}.npz', u=(C.ux / U).astype(np.float32), v=(C.uy / U).astype(np.float32),
                        psi=C.psi().astype(np.float32))
    print(f'N = {N:4d}  U = {U:.4f}  passes {p:3d}  psi {ps:.7f}  ({100 * r["err_vs_ref"]:+.4f} % vs ref)  '
          f'centre ({xc:.4f}, {yc:.4f})  {r["seconds"]:.0f} s', flush=True)
    return r


def gci_triplet(f1, f2, f3, h1, h2, h3):
    """Celik et al. (2008) eqs. 3-7; grid 1 finest. Returns p, phi_ext, e_a, e_ext, GCI_fine, oscillatory."""
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = f2 - f1, f3 - f2
    s = np.sign(e32 / e21)
    p = abs(np.log(abs(e32 / e21))) / np.log(r21)
    for _ in range(200):                                  # fixed-point iteration on eq. 3a-b
        q = np.log((r21 ** p - s) / (r32 ** p - s))
        pn = abs(np.log(abs(e32 / e21)) + q) / np.log(r21)
        if abs(pn - p) < 1e-12:
            break
        p = pn
    ext = (r21 ** p * f1 - f2) / (r21 ** p - 1)
    ea = abs((f1 - f2) / f1)
    eext = abs((ext - f1) / ext)
    gci = 1.25 * ea / (r21 ** p - 1)
    return dict(p=float(p), ext=float(ext), e_a=float(ea), e_ext=float(eext), gci=float(gci), oscillatory=bool(s < 0),
                r21=float(r21), r32=float(r32))


def run_gci(out):
    R = sorted((json.loads(f.read_text()) for f in out.glob('cavity_N*.json') if f.stem[8:].isdigit()),
               key=lambda r: r['N'])
    rows = []
    for a, b, c in zip(R[2:], R[1:], R[:]):
        g = gci_triplet(a['psi_min'], b['psi_min'], c['psi_min'], 1 / a['N'], 1 / b['N'], 1 / c['N'])
        true_err = abs((a['psi_min'] - REF['psi']) / REF['psi'])
        lo, hi = a['psi_min'] - g['gci'] * abs(a['psi_min']), a['psi_min'] + g['gci'] * abs(a['psi_min'])
        g.update(grids=[c['N'], b['N'], a['N']], psi_fine=a['psi_min'], true_err_fine=true_err,
                 ext_err=abs((g['ext'] - REF['psi']) / REF['psi']), band=[lo, hi], contains_ref=lo <= REF['psi'] <= hi)
        rows.append(g)
        print(f"{c['N']:4d}/{b['N']:4d}/{a['N']:4d}  p = {g['p']:.3f}{' osc' if g['oscillatory'] else ''}  "
              f"GCI = {100 * g['gci']:.4f} %  true error = {100 * true_err:.4f} %  "
              f"psi_ext = {g['ext']:.7f} ({100 * g['ext_err']:.4f} %)  band contains ref: {g['contains_ref']}")
    (out / 'gci.json').write_text(json.dumps(dict(reference=REF, triplets=rows), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('run')
    c.add_argument('--N', type=int, nargs='+', default=[64, 96, 128, 192, 256, 384])
    c.add_argument('--Re', type=float, default=1000.0)
    c.add_argument('--U0', type=float, default=0.1, help='lid speed (lattice units) on the grid N0')
    c.add_argument('--N0', type=int, default=64)
    c.add_argument('--tol', type=float, default=1e-7, help='relative change of psi_min per lid pass')
    c.add_argument('--max_passes', type=int, default=400)
    c.add_argument('--tag', default='')
    c.add_argument('--smooth', action='store_true', help='regularised lid U 16 x^2 (1-x)^2 (no corner singularity)')
    c.add_argument('--out', default='run')
    c = sub.add_parser('gci')
    c.add_argument('--out', default='run')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    if a.cmd == 'run':
        for N in a.N:
            run_one(N, a.Re, a.U0, a.N0, a.tol, a.max_passes, out, a.tag, a.smooth)
    else:
        run_gci(out)


if __name__ == '__main__':
    main()
