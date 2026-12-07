"""
Melting of a solid heated from the side (2D, Boussinesq natural convection in the melt), lattice Boltzmann.

The cavity (nx x ny nodes) has a hot left wall at Th, a right wall at Tc and adiabatic top and bottom walls; all walls
are no-slip. The material starts as solid at its melting temperature Tm (or as liquid, for the solver check).

Method: the double-distribution solver of episode 04 (validated against de Vahl Davis), with a total-enthalpy
formulation for the phase change, as in Fu et al. (arXiv:2610.36642, Sect. 2):
  flow         D2Q9, two-relaxation-time (TRT) collision, Guo forcing for buoyancy (gravity along -y)
  enthalpy     D2Q5, TRT. The zeroth moment of g is the total enthalpy H = T + Lh * phi (c = 1, same in both phases);
               equilibrium g_0 = H - (1 - w_0) T, g_i = w_i T (1 + 3 e_i.u), so H is conserved and T diffuses:
               dH/dt + div(T u) = kappa lap T.
  phase        T and liquid fraction phi from H: solid H <= Tm, liquid H >= Tm + Lh, mushy (T = Tm) in between.
  solid        after collision f <- phi f + (1 - phi) f_eq(rho, u = 0) (the volumetric condition of Huang & Wu,
               used by Fu et al., eq. 40), so the velocity vanishes in the solid.
  walls        half-way bounce-back (no slip); anti-bounce-back (fixed T) on the side walls; bounce-back (no flux)
               on top and bottom. The heat crossing each side wall is summed from the populations every step.

Non-dimensional groups (cavity height ny as the length): Ra = g beta (Th - Tm) H^3 / (nu kappa), Pr = nu / kappa,
Ste = c (Th - Tm) / Lh; Fourier number Fo = kappa t / H^2. With Th - Tm = 1: Lh = 1 / Ste.

Subcommands
  neumann   1D melting (gravity off, ny = 2) against the exact Neumann solution, for several Ste and grids
  liquid    all-liquid cavity at Pr = 0.71 (no phase change): steady Nu against de Vahl Davis (solver check)
  melt      2D melting run with frames and time series (liquid fraction, hot- and cold-wall Nusselt numbers)
"""
import argparse
import json
import time
from math import erf, exp, pi, sqrt
from pathlib import Path

import numpy as np
from numba import njit, prange

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
WF = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
OPF = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)

DX = np.array([0, 1, 0, -1, 0], dtype=np.int64)
DY = np.array([0, 0, 1, 0, -1], dtype=np.int64)
WG = np.array([1/3, 1/6, 1/6, 1/6, 1/6])
OPG = np.array([0, 3, 4, 1, 2], dtype=np.int64)

LAMBDA = 0.25          # TRT "magic" parameter


@njit(parallel=True, cache=True, fastmath=True)
def step(f, fn, g, gn, wp, wm, gwp, gwm, gb, Th, Tc, T0, Tm, Lh, rho_o, ux_o, uy_o, T_o, phi_o, qh, qc):
    """Fused pull-stream + TRT collide for both populations. f, g hold post-collision values.
    qh[y], qc[y]: heat entering through the hot and cold wall in row y during this step."""
    nx = f.shape[1]
    ny = f.shape[2]
    for x in prange(nx):
        fl = np.empty(9)
        gl = np.empty(5)
        for y in range(ny):
            for i in range(9):
                xs = x - CX[i]
                ys = y - CY[i]
                if xs < 0 or xs >= nx or ys < 0 or ys >= ny:
                    fl[i] = f[OPF[i], x, y]
                else:
                    fl[i] = f[i, xs, ys]
            for i in range(5):
                xs = x - DX[i]
                ys = y - DY[i]
                if xs < 0:
                    gl[i] = -g[OPG[i], x, y] + 2.0 * WG[i] * Th
                elif xs >= nx:
                    gl[i] = -g[OPG[i], x, y] + 2.0 * WG[i] * Tc
                elif ys < 0 or ys >= ny:
                    gl[i] = g[OPG[i], x, y]
                else:
                    gl[i] = g[i, xs, ys]
            if x == 0:
                qh[y] = gl[1] - g[3, x, y]
            if x == nx - 1:
                qc[y] = gl[3] - g[1, x, y]
            # ---- enthalpy -> temperature and liquid fraction ----
            H = 0.0
            for i in range(5):
                H += gl[i]
            if H <= Tm:
                T = H
                phi = 0.0
            elif H >= Tm + Lh:
                T = H - Lh
                phi = 1.0
            else:
                T = Tm
                phi = (H - Tm) / Lh
            # ---- flow moments ----
            rho = 0.0
            mx = 0.0
            my = 0.0
            for i in range(9):
                rho += fl[i]
                mx += CX[i] * fl[i]
                my += CY[i] * fl[i]
            Fy = gb * (T - T0)
            ux = mx / rho
            uy = (my + 0.5 * Fy) / rho
            usq = ux * ux + uy * uy
            for i in range(9):
                j = OPF[i]
                if j < i:
                    continue
                cu = 3.0 * (CX[i] * ux + CY[i] * uy)
                fe_p = WF[i] * rho * (1.0 + 0.5 * cu * cu - 1.5 * usq)
                fe_m = WF[i] * rho * cu
                cf = CY[i] * Fy
                F_p = WF[i] * (-3.0 * uy * Fy + 9.0 * (CX[i] * ux + CY[i] * uy) * cf)
                F_m = WF[i] * 3.0 * cf
                fp = 0.5 * (fl[i] + fl[j])
                fm = 0.5 * (fl[i] - fl[j])
                if i == 0:
                    fn[0, x, y] = fl[0] - wp * (fl[0] - fe_p) + (1.0 - 0.5 * wp) * F_p
                else:
                    dp = -wp * (fp - fe_p) + (1.0 - 0.5 * wp) * F_p
                    dm = -wm * (fm - fe_m) + (1.0 - 0.5 * wm) * F_m
                    fn[i, x, y] = fl[i] + dp + dm
                    fn[j, x, y] = fl[j] + dp - dm
            if phi < 1.0:                                  # solid and mushy cells: relax towards rest
                for i in range(9):
                    fn[i, x, y] = phi * fn[i, x, y] + (1.0 - phi) * WF[i] * rho
            usx = phi * ux
            usy = phi * uy
            # ---- TRT collision, enthalpy ----
            gn[0, x, y] = gl[0] - gwp * (gl[0] - (H - (1.0 - WG[0]) * T))
            for i in (1, 2):
                j = OPG[i]
                ge_m = WG[i] * T * 3.0 * (DX[i] * usx + DY[i] * usy)
                gp = 0.5 * (gl[i] + gl[j])
                gm = 0.5 * (gl[i] - gl[j])
                dp = -gwp * (gp - WG[i] * T)
                dm = -gwm * (gm - ge_m)
                gn[i, x, y] = gl[i] + dp + dm
                gn[j, x, y] = gl[j] + dp - dm
            rho_o[x, y] = rho
            ux_o[x, y] = usx
            uy_o[x, y] = usy
            T_o[x, y] = T
            phi_o[x, y] = phi


class Melt:
    """nx x ny nodes; hot wall at x = -1/2, cold wall at x = nx - 1/2; height H = ny (length scale)."""

    def __init__(self, nx, ny, Ra, Pr, Ste, kappa, Th=1.0, Tc=0.0, Tm=0.0, T0=None, T_init=None, liquid=False):
        self.nx, self.ny, self.Ra, self.Pr, self.Ste = nx, ny, Ra, Pr, Ste
        self.kappa = kappa
        self.nu = Pr * kappa
        self.Th, self.Tc, self.Tm = Th, Tc, Tm
        self.T0 = Tm if T0 is None else T0
        self.Lh = 1.0 / Ste if Ste > 0 else 0.0
        self.gb = Ra * self.nu * kappa / ny ** 3          # g beta per unit temperature (Th - Tm = 1)
        tau_f = 3.0 * self.nu + 0.5
        self.wp = 1.0 / tau_f
        self.wm = 1.0 / (LAMBDA / (tau_f - 0.5) + 0.5)
        tau_gm = 3.0 * kappa + 0.5
        self.gwm = 1.0 / tau_gm
        self.gwp = 1.0 / (LAMBDA / (tau_gm - 0.5) + 0.5)
        self.tau_f, self.tau_g = tau_f, tau_gm
        Ti = (self.T0 if liquid else Tm) if T_init is None else T_init
        H0 = Ti + (self.Lh if liquid else 0.0)
        self.f = np.empty((9, nx, ny))
        for i in range(9):
            self.f[i] = WF[i]
        self.g = np.empty((5, nx, ny))
        self.g[0] = H0 - (1 - WG[0]) * Ti
        for i in range(1, 5):
            self.g[i] = WG[i] * Ti
        self.fn = np.empty_like(self.f)
        self.gn = np.empty_like(self.g)
        self.rho = np.ones((nx, ny))
        self.ux = np.zeros((nx, ny))
        self.uy = np.zeros((nx, ny))
        self.T = np.full((nx, ny), Ti)
        self.phi = np.full((nx, ny), 1.0 if liquid else 0.0)
        self.qh = np.zeros(ny)
        self.qc = np.zeros(ny)
        self.Qh = 0.0                                     # heat in through the hot wall, summed over all steps
        self.Qc = 0.0
        self.H_start = self.enthalpy()
        self.t = 0

    def enthalpy(self):
        return float(self.g.sum())

    def advance(self, n=1):
        qh_sum = np.zeros(self.ny)
        qc_sum = np.zeros(self.ny)
        for _ in range(n):
            step(self.f, self.fn, self.g, self.gn, self.wp, self.wm, self.gwp, self.gwm, self.gb, self.Th, self.Tc,
                 self.T0, self.Tm, self.Lh, self.rho, self.ux, self.uy, self.T, self.phi, self.qh, self.qc)
            self.f, self.fn = self.fn, self.f
            self.g, self.gn = self.gn, self.g
            qh_sum += self.qh
            qc_sum += self.qc
        self.t += n
        self.Qh += float(qh_sum.sum())
        self.Qc += float(qc_sum.sum())
        return qh_sum / n, qc_sum / n                     # mean heat flow per row per step over this interval

    @property
    def Fo(self):
        return self.kappa * self.t / self.ny ** 2

    def steps_for(self, Fo):
        return int(round(Fo * self.ny ** 2 / self.kappa))

    def energy_error(self):
        """(stored enthalpy change - heat in) / heat in"""
        dH = self.enthalpy() - self.H_start
        Q = self.Qh + self.Qc
        return (dH - Q) / max(abs(Q), 1e-300)

    def nu_of(self, q):
        """Nusselt number from the heat flow per row per step (local), with H = ny and Th - Tm = 1."""
        return q * self.ny / (self.kappa * (self.Th - self.Tm))


# ======================= exact Neumann solution =======================
def neumann_lambda(Ste):
    """Root of sqrt(pi) lam erf(lam) exp(lam^2) = Ste (Font 2018, eq. 8 with beta = 1/Ste)."""
    lo, hi = 1e-12, 5.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if sqrt(pi) * mid * erf(mid) * exp(mid * mid) < Ste:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def neumann_T(xi, t, kappa, lam):
    """Liquid temperature (Th = 1, Tm = 0) at distance xi from the heated face; 0 beyond the front."""
    s = 2 * lam * np.sqrt(kappa * t)
    e = np.array([erf(v) for v in xi / (2 * np.sqrt(kappa * t))])
    return np.where(xi < s, 1 - e / erf(lam), 0.0)


def run_neumann(a, out):
    rows = []
    for Ste in a.stes:
        lam = neumann_lambda(Ste)
        for N in a.ns:
            m = Melt(N, 2, 0.0, 1.0, Ste, a.kappa)
            s_end = a.front_end                                     # stop when the front is at this share of N
            t_end = (s_end * N / (2 * lam)) ** 2 / a.kappa
            checkpoints = np.linspace(0.1, 1.0, 10) ** 2 * t_end
            errs, t0 = [], time.time()
            for tc in checkpoints:
                m.advance(int(round(tc)) - m.t)
                s_num = float(m.phi[:, 0].sum())                    # melted length, cells (wall face at -1/2)
                s_ex = 2 * lam * sqrt(a.kappa * m.t)
                errs.append(dict(t=m.t, s_num=s_num, s_exact=s_ex, err=(s_num - s_ex) / N))
            xi = np.arange(N) + 0.5
            Tex = neumann_T(xi, m.t, a.kappa, lam)
            r = dict(Ste=Ste, lam=lam, N=N, kappa=a.kappa, steps=m.t, Fo=a.kappa * m.t / N ** 2,
                     front_err_max=float(max(abs(e['err']) for e in errs)),
                     front_err_end=float(errs[-1]['err']),
                     T_err_max=float(np.abs(m.T[:, 0] - Tex).max()),
                     energy_err=m.energy_error(), heat_in=m.Qh / 2, history=errs, secs=round(time.time() - t0, 2))
            rows.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != 'history'}), flush=True)
    for Ste in a.stes:                                                   # observed order of the front error
        rs = [r for r in rows if r['Ste'] == Ste]
        for p, q in zip(rs, rs[1:]):
            q['order_front'] = float(np.log(abs(p['front_err_max']) / abs(q['front_err_max'])) / np.log(q['N'] / p['N']))
            q['order_T'] = float(np.log(p['T_err_max'] / q['T_err_max']) / np.log(q['N'] / p['N']))
    (out / 'neumann.json').write_text(json.dumps(dict(runs=rows), indent=1))


# ======================= all-liquid solver check =======================
def run_liquid(a, out):
    """Pr = 0.71, Th = 1, Tc = 0, all liquid (melting point far below), buoyancy about T0 = 0.5."""
    m = Melt(a.N, a.N, a.Ra, 0.71, 1.0, a.kappa, Th=1.0, Tc=0.0, Tm=-50.0, T0=0.5, liquid=True)
    m.gb = a.Ra * m.nu * m.kappa / a.N ** 3                    # Th - Tc = 1 sets the scale here
    chunk = m.steps_for(0.01)
    prev, t0 = None, time.time()
    while True:
        qh, qc = m.advance(chunk)
        nu = float(m.nu_of(qh).mean())
        if prev is not None and abs(nu - prev) / nu < 1e-7:
            break
        prev = nu
    sc = (m.Th - m.Tm) / (m.Th - m.Tc)                         # nu_of scales by Th - Tm; here Th - Tc = 1
    r = dict(Ra=a.Ra, N=a.N, kappa=a.kappa, Nu_hot=nu * sc, Nu_cold=float(-m.nu_of(qc).mean()) * sc, Fo=m.Fo,
             de_Vahl_Davis=4.519,
             all_liquid=bool(m.phi.min() == 1.0), energy_err_abs=float(m.enthalpy() - m.H_start - m.Qh - m.Qc),
             secs=round(time.time() - t0, 1))
    print(json.dumps(r), flush=True)
    (out / f'liquid_N{a.N}_Ra{a.Ra:g}.json').write_text(json.dumps(r, indent=1))


# ======================= 2D melting =======================
def run_melt(a, out):
    m = Melt(a.N, a.N, a.Ra, a.Pr, a.Ste, a.kappa)
    print(f'N={a.N} Ra={a.Ra:g} Pr={a.Pr:g} Ste={a.Ste:g} nu={m.nu:.4f} kappa={m.kappa:.5f} '
          f'tau_f={m.tau_f:.3f} tau_g={m.tau_g:.3f} steps per Fo={m.steps_for(1.0)}', flush=True)
    every = m.steps_for(a.dFo)
    n_out = int(round(a.Fo_end / a.dFo))
    hist, frames, t0 = [], dict(T=[], phi=[], u=[], v=[]), time.time()
    for k in range(n_out + 1):
        if k > 0:
            qh, qc = m.advance(every)
            hist.append(dict(Fo=m.Fo, liquid=float(m.phi.mean()), Nu_hot=float(m.nu_of(qh).mean()),
                             Nu_cold=float(-m.nu_of(qc).mean()), energy_err=m.energy_error(),
                             max_mach=float(np.sqrt(3 * (m.ux ** 2 + m.uy ** 2)).max())))
        if a.frames and k % a.frame_every == 0:
            s = a.stride
            frames['T'].append(m.T[s // 2::s, s // 2::s].astype(np.float16))
            frames['phi'].append(m.phi[s // 2::s, s // 2::s].astype(np.float16))
            frames['u'].append((m.ux * m.ny / m.kappa)[s // 2::s, s // 2::s].astype(np.float32))
            frames['v'].append((m.uy * m.ny / m.kappa)[s // 2::s, s // 2::s].astype(np.float32))
        if hist and k % max(1, n_out // 20) == 0:
            h = hist[-1]
            print(f"Fo={h['Fo']:.3f} liquid={h['liquid']:.4f} Nu_hot={h['Nu_hot']:.3f} Nu_cold={h['Nu_cold']:.3f} "
                  f"energy_err={h['energy_err']:.1e} Ma={h['max_mach']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    tag = f'N{a.N}'
    res = dict(N=a.N, Ra=a.Ra, Pr=a.Pr, Ste=a.Ste, kappa=a.kappa, nu=m.nu, steps=m.t, history=hist,
               secs=round(time.time() - t0, 1))
    (out / f'melt_{tag}.json').write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f'final_{tag}.npz', T=m.T, phi=m.phi, u=m.ux * m.ny / m.kappa, v=m.uy * m.ny / m.kappa)
    if a.frames:
        np.savez_compressed(out / f'frames_{tag}.npz', **{k: np.stack(v) for k, v in frames.items()},
                            Fo=np.arange(0, n_out + 1, a.frame_every) * a.dFo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['neumann', 'liquid', 'melt'])
    ap.add_argument('--out', default='run')
    ap.add_argument('--kappa', type=float, default=1 / 6, help='thermal diffusivity, lattice units')
    ap.add_argument('--stes', type=float, nargs='+', default=[0.01, 0.1, 1.0])
    ap.add_argument('--ns', type=int, nargs='+', default=[50, 100, 200, 400])
    ap.add_argument('--front_end', type=float, default=0.8)
    ap.add_argument('--N', type=int, default=128)
    ap.add_argument('--Ra', type=float, default=1e6)
    ap.add_argument('--Pr', type=float, default=50.0)
    ap.add_argument('--Ste', type=float, default=0.1)
    ap.add_argument('--Fo_end', type=float, default=1.0)
    ap.add_argument('--dFo', type=float, default=0.005)
    ap.add_argument('--frames', action='store_true')
    ap.add_argument('--frame_every', type=int, default=1)
    ap.add_argument('--stride', type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {'neumann': run_neumann, 'liquid': run_liquid, 'melt': run_melt}[a.mode](a, out)


if __name__ == '__main__':
    main()
