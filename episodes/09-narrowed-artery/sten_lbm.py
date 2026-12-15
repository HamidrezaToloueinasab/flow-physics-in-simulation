"""
Blood flow through a narrowed (stenosed) 2D channel, lattice Boltzmann, Newtonian or Carreau (shear-thinning) blood.

Geometry: channel of width D = ny lattice units between straight walls at y = -1/2 and y = ny - 1/2 (nodes at
y = 0 .. ny - 1). A smooth symmetric narrowing of depth s D / 2 on each wall, cosine-shaped over |x - xc| <= L0:
    lower wall  y_lo(x) = -1/2 + (s D / 2) (1 + cos(pi (x - xc) / L0)) / 2,   upper wall  y_hi(x) = ny - 1 - y_lo(x).

Method
  flow      D2Q9, two-relaxation-time (TRT) collision with magic parameter 1/4, Guo forcing (body force along x,
            used for the periodic channel checks)
  viscosity Carreau: mu / mu_inf = 1 + (m0 - 1) [1 + (Cu gd)^2]^((n - 1) / 2), with gd the shear rate in units of
            U / D and Cu = lambda U / D (Carreau number); m0 = mu_0 / mu_inf. The shear rate comes from the
            non-equilibrium second moment, S = -(3 w+ / 2 rho) sum c c (f - f_eq), using the relaxation rate of the
            previous step; gd = sqrt(2 S:S).
  walls     interpolated bounce-back (Bouzidi, Firdaouss & Lallemand 2001, linear), exact distances to the curved
            wall; on straight walls (distance 1/2) it is half-way bounce-back.
  inlet     velocity profile imposed by moving-wall bounce-back on the plane x = -1/2 (Ladd 1994); outlet: density 1
            by anti-bounce-back on the plane x = nx - 1/2 with the local velocity (Krueger et al. 2017, Sect. 5.3.4),
            behind an absorbing layer (the last columns relax the density towards 1) so that pressure waves from the
            start and from the pulsation leave the domain instead of bouncing between inlet and outlet.

Subcommands
  channel   straight periodic channel driven by a body force: steady profile against the exact Newtonian
            (parabolic) or Carreau solution, on several grids
  step      backward-facing step at Re = 800 (Gartling 1990 set-up): separation and reattachment points
  womersley straight periodic channel driven by a steady plus oscillating body force: velocity profiles over one
            period against the exact planar Womersley solution
  pulse     pulsatile flow through the narrowing: Womersley inflow U (1 + A cos wt), several beats; records the last
            beat (velocity, viscosity, wall shear stress on both walls) and the beat-by-beat series

Units of the pulsatile runs: Re = rho U D / mu_inf on the mean speed U and the high-shear viscosity; Womersley number
(D/2) sqrt(w / nu_inf). The physical scale (D_mm, default 5 mm) fixes U and hence the Carreau number for blood
(Cho & Kensey 1991 parameters); wall shear stress is stored in units of rho U^2.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
W = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
OP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
LAMBDA = 0.25

# Carreau parameters of blood (Cho & Kensey 1991, as tabulated in arXiv:2503.23049, Table 2)
MU0, MUINF, LAM_C, N_C = 0.056, 0.0035, 3.313, 0.3568      # Pa s, Pa s, s, -
RHO_BLOOD = 1050.0                                          # kg / m^3


@njit(cache=True)
def carreau_ratio(gd, Cu, m0, n):
    """mu / mu_inf at shear rate gd (units of U / D)."""
    if Cu <= 0.0:
        return 1.0
    return 1.0 + (m0 - 1.0) * (1.0 + (Cu * gd) ** 2) ** (0.5 * (n - 1.0))


@njit(parallel=True, cache=True, fastmath=True)
def step(f, fn, solid, qw, periodic, Fx, nu_inf, Cu, m0, n, D, U, uin, sponge, nu_o, rho_o, ux_o, uy_o, gd_o, sxy_o,
         sxx_o):
    nx = f.shape[1]
    ny = f.shape[2]
    for x in prange(nx):
        fl = np.empty(9)
        for y in range(ny):
            if solid[x, y]:
                for i in range(9):
                    fn[i, x, y] = 0.0
                rho_o[x, y] = 1.0; ux_o[x, y] = 0.0; uy_o[x, y] = 0.0; gd_o[x, y] = 0.0; sxy_o[x, y] = 0.0; sxx_o[x, y] = 0.0
                continue
            for k in range(9):
                q = qw[k, x, y]
                if q >= 0.0:                                   # source node behind the wall: Bouzidi
                    i = OP[k]
                    if q < 0.5:
                        xb = x + CX[k]
                        yb = y + CY[k]
                        if periodic:
                            xb = xb % nx
                        if 0 <= xb < nx and 0 <= yb < ny and not solid[xb, yb]:
                            fl[k] = 2.0 * q * f[i, x, y] + (1.0 - 2.0 * q) * f[i, xb, yb]
                        else:
                            fl[k] = f[i, x, y]
                    else:
                        fl[k] = f[i, x, y] / (2.0 * q) + (2.0 * q - 1.0) / (2.0 * q) * f[k, x, y]
                    continue
                xs = x - CX[k]
                ys = y - CY[k]
                if periodic:
                    xs = xs % nx
                elif xs < 0:                                   # inlet plane x = -1/2: moving-wall bounce-back
                    fl[k] = f[OP[k], x, y] + 6.0 * W[k] * CX[k] * uin[y]
                    continue
                elif xs >= nx:                                 # outlet plane: anti-bounce-back, density 1
                    uw = ux_o[x, y]
                    vw = uy_o[x, y]
                    cu = CX[k] * uw + CY[k] * vw
                    fl[k] = -f[OP[k], x, y] + 2.0 * W[k] * (1.0 + 4.5 * cu * cu - 1.5 * (uw * uw + vw * vw))
                    continue
                fl[k] = f[k, xs, ys]
            rho = 0.0
            mx = 0.0
            my = 0.0
            for i in range(9):
                rho += fl[i]
                mx += CX[i] * fl[i]
                my += CY[i] * fl[i]
            ux = (mx + 0.5 * Fx) / rho
            uy = my / rho
            usq = ux * ux + uy * uy
            # shear rate from the non-equilibrium stress, with the previous relaxation rate
            wp = 1.0 / (3.0 * nu_o[x, y] + 0.5)
            pxx = 0.0
            pyy = 0.0
            pxy = 0.0
            for i in range(9):
                cu = 3.0 * (CX[i] * ux + CY[i] * uy)
                fe = W[i] * rho * (1.0 + cu + 0.5 * cu * cu - 1.5 * usq)
                d = fl[i] - fe
                pxx += CX[i] * CX[i] * d
                pyy += CY[i] * CY[i] * d
                pxy += CX[i] * CY[i] * d
            c = -1.5 * wp / rho
            sxx = c * pxx
            syy = c * pyy
            sxy = c * pxy
            gd = np.sqrt(2.0 * (sxx * sxx + syy * syy + 2.0 * sxy * sxy))
            nu = nu_inf * carreau_ratio(gd * D / U, Cu, m0, n)
            wp = 1.0 / (3.0 * nu + 0.5)
            wm = 1.0 / (LAMBDA / (1.0 / wp - 0.5) + 0.5)
            for i in range(9):
                j = OP[i]
                if j < i:
                    continue
                cu = 3.0 * (CX[i] * ux + CY[i] * uy)
                fe_p = W[i] * rho * (1.0 + 0.5 * cu * cu - 1.5 * usq)
                fe_m = W[i] * rho * cu
                cf = CX[i] * Fx
                F_p = W[i] * (-3.0 * ux * Fx + 9.0 * (CX[i] * ux + CY[i] * uy) * cf)
                F_m = W[i] * 3.0 * cf
                if i == 0:
                    fn[0, x, y] = fl[0] - wp * (fl[0] - fe_p) + (1.0 - 0.5 * wp) * F_p
                else:
                    fp = 0.5 * (fl[i] + fl[j])
                    fm = 0.5 * (fl[i] - fl[j])
                    dp = -wp * (fp - fe_p) + (1.0 - 0.5 * wp) * F_p
                    dm = -wm * (fm - fe_m) + (1.0 - 0.5 * wm) * F_m
                    fn[i, x, y] = fl[i] + dp + dm
                    fn[j, x, y] = fl[j] + dp - dm
            if sponge[x] > 0.0:                                # absorbing layer: density relaxed to 1
                sg = sponge[x]
                for i in range(9):
                    cu = 3.0 * (CX[i] * ux + CY[i] * uy)
                    fn[i, x, y] -= sg * W[i] * (rho - 1.0) * (1.0 + cu + 0.5 * cu * cu - 1.5 * usq)
            nu_o[x, y] = nu
            rho_o[x, y] = rho
            ux_o[x, y] = ux
            uy_o[x, y] = uy
            gd_o[x, y] = gd
            sxy_o[x, y] = sxy
            sxx_o[x, y] = sxx


@njit(cache=True)
def feq(rho, ux, uy, out):
    usq = ux * ux + uy * uy
    for i in range(9):
        cu = 3.0 * (CX[i] * ux + CY[i] * uy)
        out[i] = W[i] * rho * (1.0 + cu + 0.5 * cu * cu - 1.5 * usq)


def wall_lo(x, ny, s, xc, L0):
    D = ny
    r = np.abs(x - xc) / L0
    bump = np.where(r < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.minimum(r, 1.0))), 0.0)
    return -0.5 + 0.5 * s * D * bump


def stenosis_inside(ny, s, xc, L0):
    lo = lambda xx: wall_lo(xx, ny, s, xc, L0)
    return lambda xx, yy: (yy > lo(xx)) & (yy < ny - 1 - lo(xx))


def step_inside(ny):
    """Backward-facing step, expansion ratio 2. The inlet plane x = -1/2 is also the step face: below y = ny/2 - 1/2
    the inflow speed is zero there, so the bounce-back inlet acts as the no-slip step wall."""
    return lambda xx, yy: (yy > -0.5) & (yy < ny - 0.5)


def geometry(nx, ny, s=0.0, xc=0.0, L0=1.0, periodic=False, inside=None):
    """Solid mask and Bouzidi wall distances qw[k, x, y] (fraction of the link from node to wall along -c_k)."""
    X, Y = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float), indexing='ij')
    if inside is None:
        inside = stenosis_inside(ny, s, xc, L0)
    solid = ~inside(X, Y)
    qw = -np.ones((9, nx, ny))
    for k in range(1, 9):
        cx, cy = -CX[k], -CY[k]                               # direction from node towards the source
        xs, ys = X + cx, Y + cy
        if periodic:
            xs_w = np.mod(xs, nx)
        else:
            xs_w = xs
        out = (ys < 0) | (ys > ny - 1) | ~inside(xs_w, ys)
        if not periodic:
            out &= (xs >= 0) & (xs <= nx - 1)                    # open ends are not walls
        cut = out & ~solid
        if not cut.any():
            continue
        a, b = np.zeros(cut.sum()), np.ones(cut.sum())          # bisection on t in (0, 1]
        x0, y0 = X[cut], Y[cut]
        for _ in range(60):
            m = 0.5 * (a + b)
            ok = inside(x0 + m * cx, y0 + m * cy)
            a = np.where(ok, m, a); b = np.where(ok, b, m)
        qw[k][cut] = 0.5 * (a + b)
    return solid, qw


class Flow:
    def __init__(self, nx, ny, nu_inf, U, Cu=0.0, m0=MU0 / MUINF, n=N_C, s=0.0, xc=0.0, L0=1.0, periodic=False,
                 Fx=0.0, inside=None, sponge=0):
        self.nx, self.ny, self.nu_inf, self.U, self.Cu, self.m0, self.n = nx, ny, nu_inf, U, Cu, m0, n
        self.periodic, self.Fx = periodic, Fx
        self.solid, self.qw = geometry(nx, ny, s, xc, L0, periodic, inside)
        self.f = np.empty((9, nx, ny)); self.fn = np.empty_like(self.f)
        for i in range(9):
            self.f[i] = W[i]
        self.f[:, self.solid] = 0.0
        self.nu = np.full((nx, ny), nu_inf)
        self.rho = np.ones((nx, ny)); self.ux = np.zeros((nx, ny)); self.uy = np.zeros((nx, ny))
        self.gd = np.zeros((nx, ny)); self.sxy = np.zeros((nx, ny)); self.sxx = np.zeros((nx, ny))
        self.uin = np.zeros(ny)
        self.sponge = np.zeros(nx)
        if sponge > 0:                                        # quadratic ramp to 0.1 over the last `sponge` columns
            r = np.clip((np.arange(nx) - (nx - sponge)) / sponge, 0, 1)
            self.sponge = 0.1 * r ** 2
        self.t = 0

    def advance(self, nsteps):
        for _ in range(nsteps):
            step(self.f, self.fn, self.solid, self.qw, self.periodic, self.Fx, self.nu_inf, self.Cu, self.m0,
                 self.n, float(self.ny), self.U, self.uin, self.sponge, self.nu, self.rho, self.ux, self.uy, self.gd, self.sxy, self.sxx)
            self.f, self.fn = self.fn, self.f
            self.t += 1


# ---------------- exact fully developed channel profiles (body force G per unit mass, rho = 1) ----------------

def exact_channel(y, D, G, nu_inf, Cu=0.0, m0=MU0 / MUINF, n=N_C, U=1.0):
    """Velocity at distance y from the lower wall (0 <= y <= D). The shear stress is linear, tau = G (D/2 - y);
    for Carreau, solve nu(gd) gd = |tau| for gd at each y and integrate from the wall (fine trapezoid rule)."""
    if Cu == 0.0:
        return G / (2 * nu_inf) * y * (D - y)
    from scipy.optimize import brentq
    yy = np.linspace(0, D / 2, 20001)
    gdv = np.empty_like(yy)
    for j, yv in enumerate(yy):
        tau = G * (D / 2 - yv)
        if tau <= 0:
            gdv[j] = 0.0; continue
        fun = lambda g: nu_inf * carreau_ratio(g * D / U, Cu, m0, n) * g - tau
        gdv[j] = brentq(fun, 0.0, tau / nu_inf * 1.0001 + 1e-300)
    uu = np.concatenate([[0.0], np.cumsum(0.5 * (gdv[1:] + gdv[:-1]) * np.diff(yy))])
    yd = np.minimum(y, D - y)
    return np.interp(yd, yy, uu)


def run_channel(a, out):
    res = []
    for ny in a.grids:
        D = float(ny)
        nu = a.U * D / a.Re
        # body force giving mean speed U for the Newtonian case: U = G D^2 / (12 nu)
        G = 12 * nu * a.U / D ** 2
        Cu = a.Cu
        if Cu > 0:                                            # same force scaled to give mean speed about U
            yy = np.linspace(0, D, 2001)
            for _ in range(30):
                Um = np.trapezoid(exact_channel(yy, D, G, nu, Cu, U=a.U), yy) / D
                G *= a.U / Um
        F = Flow(4, ny, nu, a.U, Cu=Cu, periodic=True, Fx=G)
        t0 = time.time()
        T_visc = D ** 2 / nu
        last = None
        while True:
            F.advance(2000)
            prof = F.ux[1].copy()
            if last is not None and np.max(np.abs(prof - last)) < 1e-10 * a.U:
                break
            last = prof
            if F.t > 40 * T_visc:
                break
        y = np.arange(ny) + 0.5                               # distance from the lower wall at y = -1/2
        ex = exact_channel(y, D, G, nu, Cu, U=a.U)
        err = float(np.sqrt(np.mean((prof - ex) ** 2)) / np.max(ex))
        emax = float(np.max(np.abs(prof - ex)) / np.max(ex))
        r = dict(ny=ny, Re=a.Re, Cu=Cu, nu_inf=nu, G=G, steps=F.t, l2_rel=err, max_rel=emax,
                 visc_ratio_wall=float(F.nu[1, 0] / nu), visc_ratio_centre=float(F.nu[1, ny // 2] / nu),
                 seconds=time.time() - t0)
        print(r)
        res.append(r)
    for r0, r1 in zip(res[:-1], res[1:]):
        r1['order_l2'] = float(np.log(r0['l2_rel'] / r1['l2_rel']) / np.log(r1['ny'] / r0['ny']))
    tag = 'newtonian' if a.Cu == 0 else f'carreau_Cu{a.Cu:g}'
    (out / f'channel_{tag}.json').write_text(json.dumps(res, indent=1))
    for r in res:
        print(f"ny={r['ny']:4d}  L2 rel err {r['l2_rel']:.2e}  max {r['max_rel']:.2e}  order {r.get('order_l2', float('nan')):.2f}"
              f"  mu/mu_inf wall {r['visc_ratio_wall']:.2f} centre {r['visc_ratio_centre']:.2f}")


def crossings(x, u):
    """x positions where u changes sign (linear interpolation), with the sign after each crossing."""
    i = np.nonzero(np.sign(u[:-1]) * np.sign(u[1:]) < 0)[0]
    return [(float(x[j] - u[j] * (x[j + 1] - x[j]) / (u[j + 1] - u[j])), float(np.sign(u[j + 1]))) for j in i]


def run_step(a, out):
    """Backward-facing step at Re = U H / nu (U: mean inflow speed, H: downstream height), Gartling (1990) set-up:
    fully developed inflow over the step at x = 0, expansion ratio 2. Reattachment x1 on the lower wall, separation
    x2 and reattachment x3 on the upper wall, in units of H."""
    res = []
    for ny in a.grids:
        H = float(ny); nx = int(a.L * ny)
        nu = a.U * H / a.Re
        F = Flow(nx, ny, nu, a.U, inside=step_inside(ny), sponge=2 * ny)
        h = ny / 2
        y = np.arange(ny, dtype=float)
        eta = (y - (h - 0.5)) / h
        prof = np.where((eta > 0) & (eta < 1), 6 * a.U * eta * (1 - eta), 0.0)
        t0 = time.time(); prev = None; hist = []
        while F.t < 20000:                                    # gentle start
            F.uin = prof * 0.5 * (1 - np.cos(np.pi * F.t / 20000)); F.advance(1)
        F.uin = prof
        xs = (np.arange(nx) + 0.5) / H                      # from the step face at x = -1/2
        while True:
            F.advance(5000)
            if not np.isfinite(F.ux).all():
                raise SystemExit(f'diverged at step {F.t}')
            lo = crossings(xs, F.ux[:, 0]); up = crossings(xs, F.ux[:, -1])
            x1 = next((c for c, sg in lo if sg > 0), np.nan)
            x2 = next((c for c, sg in up if sg < 0), np.nan)
            x3 = next((c for c, sg in up if sg > 0 and c > x2), np.nan)
            cur = np.array([x1, x2, x3]); hist.append([F.t, *cur])
            if prev is not None and np.all(np.abs(cur - prev) < 2e-4) or F.t >= a.max_steps:
                break
            prev = cur
        q_in = float(F.uin.sum()); q_out = float(F.ux[-1].sum())
        r = dict(ny=ny, L=a.L, Re=a.Re, U=a.U, nu=nu, steps=F.t, x1=x1, x2=x2, x3=x3, mass_out_in=q_out / q_in,
                 seconds=time.time() - t0, history=hist)
        print({k: v for k, v in r.items() if k != 'history'}, flush=True)
        res.append(r)
    (out / f'step_Re{a.Re:g}.json').write_text(json.dumps(res, indent=1))
    ref = dict(x1=6.100, x2=4.850, x3=10.480)                 # Gartling (1990), from arXiv:2511.18820 Table 3
    for r in res:
        print(f"ny={r['ny']:4d}  " + '  '.join(f"{k} {r[k]:.3f} ({100 * (r[k] / v - 1):+.2f} %)" for k, v in ref.items())
              + f"  mass out/in {r['mass_out_in']:.5f}")


# ---------------- pulsatile flow: planar Womersley solution ----------------

def womersley_profile(y, D, U, A, omega, nu, t):
    """Fully developed pulsatile flow in a channel of width D (walls at y = 0 and D): mean speed U (1 + A cos wt).
    Steady part: parabola; oscillating part: u1 = A U Re{[1 - cosh(k yc)/cosh(k b)] / [1 - tanh(k b)/(k b)] e^(iwt)},
    k = sqrt(i w / nu), b = D/2, yc measured from the centreline."""
    b = D / 2; yc = y - b
    k = np.sqrt(1j * omega / nu)
    shape = (1 - np.cosh(k * yc) / np.cosh(k * b)) / (1 - np.tanh(k * b) / (k * b))
    return 1.5 * U * (1 - (yc / b) ** 2) + A * U * np.real(shape * np.exp(1j * omega * t))


def run_womersley(a, out):
    """Straight periodic channel driven by G0 + G1 cos(wt); profile over one period against the exact solution."""
    res = []
    for ny in a.grids:
        D = float(ny); nu = a.U * D / a.Re
        omega = nu * (2 * a.alpha / D) ** 2
        b = D / 2; k = np.sqrt(1j * omega / nu)
        G0 = 12 * nu * a.U / D ** 2
        G1c = 1j * omega * a.A * a.U / (1 - np.tanh(k * b) / (k * b))          # complex amplitude of the force
        F = Flow(4, ny, nu, a.U, periodic=True)
        T = int(round(2 * np.pi / omega)); y = np.arange(ny) + 0.5
        errs = []
        for cyc in range(a.cycles):
            for j in range(T):
                F.Fx = G0 + float(np.real(G1c * np.exp(1j * omega * (F.t + 0.5))))
                F.advance(1)
                if cyc == a.cycles - 1 and j % (T // 16) == 0:
                    ex = womersley_profile(y, D, a.U, a.A, omega, nu, F.t)
                    errs.append(float(np.max(np.abs(F.ux[1] - ex)) / (a.U * (1.5 + a.A))))
        r = dict(ny=ny, alpha=a.alpha, Re=a.Re, A=a.A, period_steps=T, max_rel_err=max(errs))
        print(r, flush=True); res.append(r)
    (out / 'womersley.json').write_text(json.dumps(res, indent=1))


def wall_traction(F, lo_fun, xs):
    """Wall shear stress (tangential traction on the wall, positive along +x) on the lower and upper wall at columns
    xs, in lattice units. The traction is evaluated at the first two fluid nodes off each wall and extrapolated
    linearly to the wall (vertical distances)."""
    ny = F.ny
    out = np.zeros((2, len(xs)))
    for m, x in enumerate(xs):
        yl = lo_fun(np.array([x - 0.5, x, x + 0.5]))
        slope = yl[2] - yl[0]
        col = ~F.solid[x]
        j0 = int(np.argmax(col)); j1 = ny - 1 - int(np.argmax(col[::-1]))
        for w, (j, sgn) in enumerate(((j0, 1), (j1, -1))):
            s_ = slope * sgn                                   # upper wall mirrors the lower one
            n = np.array([-s_, 1.0]) * sgn; n /= np.hypot(*n)  # normal into the fluid
            t = np.array([1.0, s_]); t /= np.hypot(*t)          # tangent along +x
            tau = []
            for jj in (j, j + sgn):
                Sxx, Sxy = F.sxx[x, jj], F.sxy[x, jj]; Syy = -Sxx
                tr = 2 * F.rho[x, jj] * F.nu[x, jj] * np.array([Sxx * n[0] + Sxy * n[1], Sxy * n[0] + Syy * n[1]])
                tau.append(tr @ t)
            d0 = (j - yl[1]) if w == 0 else ((ny - 1 - yl[1]) - j)   # distance of the first node from the wall
            out[w, m] = tau[0] - d0 * (tau[1] - tau[0])
    return out


def run_pulse(a, out):
    """Pulsatile flow through the narrowing. Lengths in D, time in beats. Records the last beat."""
    ny = a.N; D = float(ny)
    nu = a.U * D / a.Re
    omega = nu * (2 * a.alpha / D) ** 2
    T = int(round(2 * np.pi / omega))
    xc = (a.up + 1.0) * D; L0 = D
    nx = int((a.up + 1.0 + a.down) * D)
    U_phys = a.Re * MUINF / RHO_BLOOD / a.D_mm * 1e3
    Cu = LAM_C * U_phys / (a.D_mm * 1e-3) if a.carreau else 0.0
    F = Flow(nx, ny, nu, a.U, Cu=Cu, m0=a.mu0 / MUINF, s=a.s, xc=xc, L0=L0, sponge=3 * ny)
    lo_fun = lambda xx: wall_lo(xx, ny, a.s, xc, L0)
    y = np.arange(ny) + 0.5
    xw = np.arange(int(xc - 2 * D), nx - 1)                   # wall columns for shear stress
    x0, x1 = int(xc - 3 * D), int(xc + a.crop * D)
    xm = int(xc + a.crop * D)                                 # flux monitor, upstream of the absorbing layer
    tag = f"{'carreau' if a.carreau else 'newtonian'}_N{ny}{a.tag}"
    t0 = time.time(); series = []; frames = dict(ux=[], uy=[], nu=[], wss=[], t=[])
    nfr = a.frames
    for beat in range(a.beats):
        last = beat == a.beats - 1
        for j in range(T):
            ramp = min(1.0, F.t / (0.25 * T))
            F.uin = ramp * womersley_profile(y, D, a.U, a.A, omega, nu, F.t + 0.5)
            F.advance(1)
            if j % (T // 48) == 0 or (last and j % (T // nfr) == 0):
                if not np.isfinite(F.ux).all():
                    raise SystemExit(f'diverged at step {F.t}')
                wss = wall_traction(F, lo_fun, xw)
                xs_ = (xw - xc) / D
                rec = []
                for w in range(2):
                    c = crossings(xs_[xs_ > 0], wss[w][xs_ > 0])
                    sep = next((cx for cx, sg in c if sg < 0), np.nan)
                    rea = next((cx for cx, sg in c if sg > 0 and cx > sep), np.nan)
                    rec += [sep, rea]
                fl = (F.rho * F.ux).sum(1)                        # mass flux: inlet side, before and after the throat
                series.append([F.t / T, float(fl[1] / ny / a.U), float(fl[xm] / ny / a.U), *rec,
                               float(np.nanmax(wss) / a.U ** 2), float(np.nanmin(wss) / a.U ** 2)])
                if last and j % (T // nfr) == 0 and len(frames['t']) < nfr:
                    frames['t'].append(F.t / T)
                    frames['ux'].append((F.ux[x0:x1] / a.U).astype(np.float16))
                    frames['uy'].append((F.uy[x0:x1] / a.U).astype(np.float16))
                    frames['nu'].append((F.nu[x0:x1] / nu).astype(np.float16))
                    frames['wss'].append((wss / a.U ** 2).astype(np.float32))
        print(f'beat {beat + 1}/{a.beats} done, {time.time() - t0:.0f} s', flush=True)
    S_ = np.array(series)
    np.savez_compressed(out / f'pulse_{tag}.npz', x=(np.arange(x0, x1) - xc) / D, y=(np.arange(ny) + 0.5) / D,
                        xw=(xw - xc) / D, solid=F.solid[x0:x1], series=S_,
                        **{k: np.array(v) for k, v in frames.items()})
    # beat-to-beat change of the lower-wall reattachment point (periodicity check)
    tb = S_[:, 0]
    lastb = (tb >= a.beats - 1) & (tb < a.beats)
    prevb = (tb >= a.beats - 2) & (tb < a.beats - 1)
    r = dict(N=ny, Re=a.Re, alpha=a.alpha, A=a.A, s=a.s, carreau=a.carreau, Cu=Cu, mu0=a.mu0 if a.carreau else None, U_phys=U_phys, D_mm=a.D_mm,
             nu=nu, period_steps=T, beats=a.beats, seconds=time.time() - t0,
             mass_downstream_over_inlet_lastbeat=float(np.mean(S_[lastb, 2]) / np.mean(S_[lastb, 1])),
             wss_max_last=float(np.max(S_[lastb, 7])), wss_max_prev=float(np.max(S_[prevb, 7])),
             wss_min_last=float(np.min(S_[lastb, 8])), wss_min_prev=float(np.min(S_[prevb, 8])),
             wss_unit_Pa=RHO_BLOOD * U_phys ** 2)
    (out / f'pulse_{tag}.json').write_text(json.dumps(r, indent=1))
    print(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('channel')
    c.add_argument('--grids', type=int, nargs='+', default=[16, 32, 64])
    c.add_argument('--Re', type=float, default=10.0)
    c.add_argument('--U', type=float, default=0.02)
    c.add_argument('--Cu', type=float, default=0.0, help='Carreau number lambda U / D (0: Newtonian)')
    c.add_argument('--out', default='run')
    c = sub.add_parser('step')
    c.add_argument('--grids', type=int, nargs='+', default=[128, 160])
    c.add_argument('--Re', type=float, default=800.0)
    c.add_argument('--U', type=float, default=0.05)
    c.add_argument('--L', type=float, default=20.0, help='domain length in units of H')
    c.add_argument('--max_steps', type=int, default=800000)
    c.add_argument('--out', default='run')
    c = sub.add_parser('womersley')
    c.add_argument('--grids', type=int, nargs='+', default=[32, 64])
    c.add_argument('--Re', type=float, default=150.0)
    c.add_argument('--U', type=float, default=0.025)
    c.add_argument('--A', type=float, default=0.6)
    c.add_argument('--alpha', type=float, default=3.76)
    c.add_argument('--cycles', type=int, default=4)
    c.add_argument('--out', default='run')
    c = sub.add_parser('pulse')
    c.add_argument('--N', type=int, default=96, help='cells across the channel')
    c.add_argument('--Re', type=float, default=150.0, help='mean Reynolds number, rho U D / mu_inf')
    c.add_argument('--U', type=float, default=0.025, help='mean speed, lattice units')
    c.add_argument('--A', type=float, default=0.6, help='pulsation amplitude: mean speed U (1 + A cos wt)')
    c.add_argument('--alpha', type=float, default=3.76, help='Womersley number (D/2) sqrt(w / nu_inf)')
    c.add_argument('--s', type=float, default=0.5, help='narrowing: fraction of the width closed at the throat')
    c.add_argument('--carreau', action='store_true')
    c.add_argument('--mu0', type=float, default=MU0, help='zero-shear viscosity of the Carreau model, Pa s')
    c.add_argument('--tag', default='', help='added to the output file names')
    c.add_argument('--D_mm', type=float, default=5.0)
    c.add_argument('--up', type=float, default=8.0); c.add_argument('--down', type=float, default=25.0)
    c.add_argument('--crop', type=float, default=15.0)
    c.add_argument('--beats', type=int, default=5)
    c.add_argument('--frames', type=int, default=96)
    c.add_argument('--out', default='run')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    if a.cmd == 'channel':
        run_channel(a, out)
    elif a.cmd == 'step':
        run_step(a, out)
    elif a.cmd == 'womersley':
        run_womersley(a, out)
    elif a.cmd == 'pulse':
        run_pulse(a, out)


if __name__ == '__main__':
    main()
