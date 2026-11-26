"""
Kelvin-Helmholtz instability of a stratified shear layer (2D, Boussinesq).

Base state (lengths by the shear half-thickness h, velocities by half the velocity difference U0):
    U(z) = tanh z,   background buoyancy gradient N^2(z) = J sech^2 z,
so the gradient Richardson number Ri = N^2 / U'^2 = J cosh^2 z has its minimum, J, at the centre.

Equations (u = psi_z, w = -psi_x, vorticity om = w_x - u_z = -laplacian(psi), buoyancy b = J theta):
    om_t    + (U + u) om_x    + w om_z    = w U'' + J theta_x + nu  lap(om)    [- nu U''']
    theta_t + (U + u) theta_x + w theta_z = -w sech^2 z       + kap lap(theta) [+ kap (sech^2 z)']
The bracketed terms let the base profile diffuse (movie); they are switched off to hold the base
profile fixed when growth rates are measured (linear).

Numerics: Fourier pseudo-spectral in both directions with 2/3 dealiasing; the free-slip walls at
z = +-half are imposed by extending the perturbations oddly (and the base profile evenly) to a domain
of twice the height; fourth-order Runge-Kutta with the diffusion treated exactly (integrating factor).

Independent check (theory): eigenvalues of the linearised equations on a Chebyshev grid, i.e. a
different discretisation and no time stepping.

Subcommands
  theory   growth rates from the eigenvalue problem -> theory.json
  linear   growth rates measured in the time-dependent solver, compared with theory -> linear.json
  movie    several J started from the same small disturbance -> movie_J*.npz, movie.json
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
import scipy.fft as sf
import scipy.linalg as sl


# ======================= eigenvalue problem =======================
def cheb(n):
    """Chebyshev points x_0..x_n on [-1, 1] and the differentiation matrix (Trefethen)."""
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.hstack([2, np.ones(n - 1), 2]) * (-1) ** np.arange(n + 1)
    X = np.tile(x[:, None], (1, n + 1))
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(n + 1))
    return x, D - np.diag(D.sum(axis=1))


def growth_rate(alpha, J, nu, kap, half, n=200):
    """Largest growth rate and its frequency for wavenumber alpha (free-slip, fixed-buoyancy walls)."""
    x, D = cheb(n)
    z = half * x[1:-1]
    D2 = (D @ D)[1:-1, 1:-1] / half ** 2
    I = np.eye(n - 1)
    Lap = D2 - alpha ** 2 * I
    U, sech2 = np.tanh(z), 1 / np.cosh(z) ** 2
    Upp = -2 * np.tanh(z) * sech2
    w_of_om = 1j * alpha * np.linalg.inv(Lap)              # w = -i alpha psi, psi = -Lap^{-1} om
    adv = -1j * alpha * np.diag(U)
    A = np.block([[adv + np.diag(Upp) @ w_of_om + nu * Lap, 1j * alpha * J * I],
                  [-np.diag(sech2) @ w_of_om, adv + kap * Lap]])
    s = sl.eigvals(A)
    k = int(np.argmax(s.real))
    return float(s[k].real), float(s[k].imag)


def run_theory(a, out):
    res = dict(half=a.half, n=a.n)

    def pair(alpha, J, nu, kap, half):
        g1, f1 = growth_rate(alpha, J, nu, kap, half, a.n)
        g2, _ = growth_rate(alpha, J, nu, kap, half, int(1.5 * a.n))
        return dict(alpha=alpha, J=J, nu=nu, half=half, growth=g1, frequency=f1, change_with_1p5n=g2 - g1)

    # (1) published viscous value: Boujo, Fani & Gallaire, arXiv:1410.0522, sec. 4:
    #     Re = 100, alpha = 0.45, y in [-5, 5]: growth 0.1676. They use no-slip walls; ours are free-slip.
    res['boujo'] = dict(published=0.1676, **pair(0.45, 0.0, 0.01, 0.01, 5.0))
    # (2) unstratified, inviscid: growth rate against wavenumber
    al = np.round(np.arange(0.05, 1.0, 0.05), 3)
    res['inviscid_J0'] = [pair(float(x), 0.0, 0.0, 0.0, a.half) for x in al]
    # (3) inviscid stability boundary J = alpha (1 - alpha) for this profile (Miles, quoted in
    #     Alexakis, arXiv:physics/0503241): growth just inside and just outside the curve
    res['boundary'] = [dict(inside=f < 1, **pair(x, f * x * (1 - x), 0.0, 0.0, a.half))
                       for x in (0.3, 0.5, 0.7) for f in (0.8, 1.2)]
    # (4) the viscous cases that will be simulated
    nu = 1 / a.Re
    res['viscous'] = [pair(a.alpha, J, nu, nu / a.Pr, a.half) for J in a.Js]
    (out / 'theory.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


# ======================= time-dependent solver =======================
# Elementwise work runs in compiled threads, and the transforms of one stage run side by side in a thread pool.
POOL = ThreadPoolExecutor(6)


@nb.njit(parallel=True, cache=True)
def k_derivatives(om, th, kx, kz, ik2, u, w, ox, oz, tx, tz):
    for j in nb.prange(om.shape[0]):
        for i in range(om.shape[1]):
            ph = om[j, i] * ik2[j, i]
            u[j, i], w[j, i] = 1j * kz[j] * ph, -1j * kx[i] * ph
            ox[j, i], oz[j, i] = 1j * kx[i] * om[j, i], 1j * kz[j] * om[j, i]
            tx[j, i], tz[j, i] = 1j * kx[i] * th[j, i], 1j * kz[j] * th[j, i]


@nb.njit(parallel=True, cache=True)
def k_nonlinear(u, w, ox, oz, tx, tz, U, Upp, Ts, src_om, src_th, J, no, nt, umax, wmax):
    for j in nb.prange(u.shape[0]):
        a = b = 0.0
        for i in range(u.shape[1]):
            V, q = U[j] + u[j, i], w[j, i]
            a, b = max(a, abs(V)), max(b, abs(q))
            no[j, i] = -(V * ox[j, i] + q * oz[j, i]) + q * Upp[j] + J * tx[j, i] + src_om[j]
            nt[j, i] = -(V * tx[j, i] + q * tz[j, i]) - q * Ts[j] + src_th[j]
        umax[j], wmax[j] = a, b


@nb.njit(parallel=True, cache=True)
def k_stage(E1, o, c, E2, a):
    """E1 * o + c * E2 * a"""
    r = np.empty_like(o)
    for j in nb.prange(o.shape[0]):
        for i in range(o.shape[1]):
            r[j, i] = E1[j, i] * o[j, i] + c * E2[j, i] * a[j, i]
    return r


@nb.njit(parallel=True, cache=True)
def k_final(E, o, dt, a1, a2, a3, a4):
    r = np.empty_like(o)
    for j in nb.prange(o.shape[0]):
        for i in range(o.shape[1]):
            e = E[j, i]
            r[j, i] = e * e * o[j, i] + dt / 6 * (e * e * a1[j, i] + 2 * e * (a2[j, i] + a3[j, i]) + a4[j, i])
    return r


class Shear:
    def __init__(self, Nx, Nz, L, half, J, nu, kap, diffuse_base):
        """Nx x Nz cells in the physical domain; z is stored on 2 Nz points (odd extension)."""
        self.Nx, self.Nz, self.L, self.half = Nx, Nz, L, half
        self.J, self.nu, self.kap = J, nu, kap
        H = 2 * half
        M = 2 * Nz
        s = np.arange(M) * (2 * H / M)                     # 0 .. 2H; 0..H is the physical layer
        lower = s <= H
        z = np.where(lower, s - half, 2 * H - s - half)
        sgn = np.where(lower, 1.0, -1.0)                   # sign of odd derivatives in the mirror image
        self.z = z[:Nz + 1]
        self.x = np.arange(Nx) * L / Nx
        th, se2 = np.tanh(z)[:, None], (1 / np.cosh(z) ** 2)[:, None]
        self.U, self.Upp, self.Ts = th, -2 * th * se2, se2
        Uppp = (sgn[:, None]) * (4 * th ** 2 * se2 - 2 * se2 ** 2)
        Tss = (sgn[:, None]) * (-2 * th * se2)
        self.src_om = -nu * Uppp if diffuse_base else 0.0 * th
        self.src_th = kap * Tss if diffuse_base else 0.0 * th
        kx = 2 * np.pi / L * np.arange(Nx // 2 + 1)
        kz = 2 * np.pi / (2 * H) * sf.fftfreq(M, 1 / M)
        self.kx, self.kz = kx[None, :], kz[:, None]
        self.k2 = self.kx ** 2 + self.kz ** 2
        self.ik2 = np.where(self.k2 > 0, 1 / np.where(self.k2 > 0, self.k2, 1), 0.0)
        self.mask = (np.abs(self.kx) <= 2 / 3 * kx.max()) & (np.abs(self.kz) <= 2 / 3 * np.abs(kz).max())
        self.t = 0.0
        self.om = np.zeros((M, Nx // 2 + 1), complex)
        self.th = np.zeros_like(self.om)
        self.cfl = 0.0
        self._E = {}
        self._buf = [np.empty((M, Nx // 2 + 1), complex) for _ in range(6)]
        self._row = [np.ascontiguousarray(a[:, 0]) for a in (self.U, self.Upp, self.Ts, self.src_om, self.src_th)]
        self._ones = np.ones((M, Nx // 2 + 1))

    def fwd(self, f):
        return sf.rfft2(f, workers=-1) * self.mask

    def inv(self, fh):
        return sf.irfft2(fh, s=(2 * self.Nz, self.Nx), workers=-1)

    def set_psi(self, psi):
        """Set the disturbance from a streamfunction given on the physical points (Nz + 1, Nx), zero at the walls."""
        M = 2 * self.Nz
        f = np.zeros((M, self.Nx))
        f[:self.Nz + 1] = psi
        f[0] = f[self.Nz] = 0.0
        f[self.Nz + 1:] = -psi[1:self.Nz][::-1]
        self.om = self.k2 * self.fwd(f)

    def rhs(self, om, th):
        k_derivatives(om, th, self.kx[0], self.kz[:, 0], self.ik2, *self._buf)
        f = list(POOL.map(lambda h: sf.irfft2(h, s=(2 * self.Nz, self.Nx)), self._buf))
        no, nt = np.empty_like(f[0]), np.empty_like(f[0])
        umax, wmax = np.empty(2 * self.Nz), np.empty(2 * self.Nz)
        k_nonlinear(*f, *self._row, self.J, no, nt, umax, wmax)
        self._umax = (umax.max(), wmax.max())
        return tuple(POOL.map(lambda q: sf.rfft2(q) * self.mask, (no, nt)))

    def step(self, dt):
        """RK4 with an integrating factor for the diffusion."""
        if dt not in self._E:
            self._E = {dt: tuple(np.exp(-c * self.k2 * dt / 2) for c in (self.nu, self.kap))}
        Eo, Et = self._E[dt]
        Eo2, Et2, one = Eo ** 2, Et ** 2, self._ones
        o, t = self.om, self.th
        a1, b1 = self.rhs(o, t)
        dx, dz = self.L / self.Nx, 2 * self.half / self.Nz
        self.cfl = dt * (self._umax[0] / dx + self._umax[1] / dz)
        a2, b2 = self.rhs(k_stage(Eo, o, dt / 2, Eo, a1), k_stage(Et, t, dt / 2, Et, b1))
        a3, b3 = self.rhs(k_stage(Eo, o, dt / 2, one, a2), k_stage(Et, t, dt / 2, one, b2))
        a4, b4 = self.rhs(k_stage(Eo2, o, dt, Eo, a3), k_stage(Et2, t, dt, Et, b3))
        self.om = k_final(Eo, o, dt, a1, a2, a3, a4)
        self.th = k_final(Et, t, dt, b1, b2, b3, b4)
        self.t += dt

    def keep_odd(self):
        """Remove round-off that breaks the odd symmetry (walls)."""
        for name in ('om', 'th'):
            f = self.inv(getattr(self, name))
            g = np.empty_like(f)
            g[0], g[1:] = f[0], f[1:][::-1]
            setattr(self, name, self.fwd(0.5 * (f - g)))

    # ---------------- diagnostics ----------------
    def mode_amplitude(self, m):
        """rms velocity of the m-th streamwise harmonic."""
        e = np.abs(self.om[:, m]) ** 2 * self.ik2[:, m]
        return float(np.sqrt(2 * e.sum()) / (self.Nx * 2 * self.Nz))

    def total_theta(self):
        return (self.inv(self.th)[:self.Nz + 1] + np.tanh(self.z)[:, None])

    def total_vorticity(self):
        return self.inv(self.om)[:self.Nz + 1] - (1 / np.cosh(self.z) ** 2)[:, None]

    def spectrum_tail(self):
        """Vorticity amplitude near the dealiasing cut-off relative to the largest one (resolution check)."""
        p = np.abs(self.om).max(axis=0)
        q = np.abs(self.om).max(axis=1)
        kx_cut = int(2 / 3 * (self.Nx // 2))
        kz_cut = int(2 / 3 * self.Nz)
        return float(max(p[int(0.95 * kx_cut):kx_cut + 1].max() / p.max(),
                         q[int(0.95 * kz_cut):kz_cut + 1].max() / q.max()))


# ======================= linear =======================
def run_linear(a, out):
    nu, rows = 1 / a.Re, []
    for J in a.Js:
        S = Shear(a.nx_lin, a.nz_lin, 2 * np.pi / a.alpha, a.half, J, nu, nu / a.Pr, diffuse_base=False)
        S.set_psi(1e-7 * np.cos(a.alpha * S.x)[None, :] / np.cosh(S.z)[:, None] ** 2)
        dt = 0.3 * min(S.L / S.Nx, 2 * S.half / S.Nz)
        ts, amp, t0, i = [], [], time.time(), 0
        while S.t < a.t_lin and (not amp or amp[-1] < 1e-3):
            S.step(dt)
            i += 1
            if i % 20 == 0:
                S.keep_odd()
                ts.append(S.t)
                amp.append(S.mode_amplitude(1))
        ts, amp = np.array(ts), np.array(amp)
        sel = ts > 0.6 * ts[-1]                            # start-up has decayed; still linear (amplitude < 1e-3)
        slope, icpt = np.polyfit(ts[sel], np.log(amp[sel]), 1)
        rms = float((np.log(amp[sel]) - slope * ts[sel] - icpt).std())
        th, _ = growth_rate(a.alpha, J, nu, nu / a.Pr, a.half, a.n)
        rows.append(dict(J=J, alpha=a.alpha, Re=a.Re, growth_sim=float(slope), growth_theory=th, fit_rms=rms,
                         t_end=float(ts[-1]), amp_end=float(amp[-1]), cfl=S.cfl, secs=round(time.time() - t0, 1)))
        print(json.dumps(rows[-1]), flush=True)
    (out / 'linear.json').write_text(json.dumps(dict(nx=a.nx_lin, nz=a.nz_lin, half=a.half, Pr=a.Pr, runs=rows), indent=2))


# ======================= movie =======================
def run_movie(a, out):
    nu, summary = 1 / a.Re, []
    L = a.waves * 2 * np.pi / a.alpha
    for J in a.Js:
        S = Shear(a.Nx, a.Nz, L, a.half, J, nu, nu / a.Pr, diffuse_base=True)
        rng = np.random.default_rng(5)                     # same disturbance for every J
        psi = np.zeros((a.Nz + 1, a.Nx))
        for m in range(1, 9):                              # eight harmonics with random phases
            psi += np.cos(m * 2 * np.pi / L * S.x + rng.uniform(0, 2 * np.pi))[None, :] / m
        S.set_psi(a.eps * psi / np.cosh(S.z)[:, None] ** 2)
        dt = 0.35 * min(L / a.Nx, 2 * a.half / a.Nz)
        per = max(1, int(round(a.frame_dt / dt)))
        dt = a.frame_dt / per
        theta, vort, times, amps, tails, t0, i = [], [], [], [], [], time.time(), 0
        n_frames = int(round(a.t_end / a.frame_dt))
        for n in range(n_frames + 1):
            k = a.stride
            theta.append(S.total_theta()[::k, ::k].astype(np.float16))
            vort.append(S.total_vorticity()[::k, ::k].astype(np.float16))
            times.append(S.t)
            amps.append([S.mode_amplitude(m) for m in range(1, a.waves + 1)])
            tails.append(S.spectrum_tail())
            if not np.isfinite(amps[-1]).all() or S.cfl > 1.5:
                raise RuntimeError(f'J={J}: unstable time step at t={S.t:.2f} (CFL {S.cfl:.2f})')
            if n == n_frames:
                break
            for _ in range(per):
                S.step(dt)
                i += 1
            S.keep_odd()
            if n % 20 == 0:
                print(f'J={J:g} frame {n}/{n_frames} t={S.t:.1f} amp={amps[-1][-1]:.3e} tail={tails[-1]:.1e} '
                      f'cfl={S.cfl:.2f} ({time.time() - t0:.0f}s)', flush=True)
        np.savez_compressed(out / f'movie_J{J:g}.npz', times=np.array(times), theta=np.stack(theta),
                            vorticity=np.stack(vort), amplitude=np.array(amps), x=S.x[::a.stride], z=S.z[::a.stride])
        summary.append(dict(J=J, dt=dt, steps=i, worst_spectrum_tail=float(max(tails)),
                            final_amplitudes=amps[-1], secs=round(time.time() - t0, 1)))
        print(json.dumps(summary[-1]), flush=True)
    name = 'movie.json' if len(a.Js) > 1 else f'movie_J{a.Js[0]:g}.json'   # one file per case when run side by side
    (out / name).write_text(json.dumps(dict(Nx=a.Nx, Nz=a.Nz, L=L, half=a.half, Re=a.Re, Pr=a.Pr,
                                                    alpha=a.alpha, waves=a.waves, eps=a.eps, cases=summary), indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['theory', 'linear', 'movie'])
    ap.add_argument('--out', default='run')
    ap.add_argument('--Js', type=float, nargs='+', default=[0.0, 0.15, 0.30], help='centre Richardson numbers')
    ap.add_argument('--alpha', type=float, default=0.5, help='wavenumber of one billow, times h')
    ap.add_argument('--Re', type=float, default=1000.0, help='U0 h / nu')
    ap.add_argument('--Pr', type=float, default=1.0)
    ap.add_argument('--half', type=float, default=8.0, help='walls at z = +-half')
    ap.add_argument('--n', type=int, default=200, help='theory: Chebyshev intervals')
    ap.add_argument('--nx_lin', type=int, default=32)
    ap.add_argument('--nz_lin', type=int, default=384)
    ap.add_argument('--t_lin', type=float, default=120.0)
    ap.add_argument('--Nx', type=int, default=512)
    ap.add_argument('--Nz', type=int, default=384)
    ap.add_argument('--waves', type=int, default=2, help='movie: billows in the domain')
    ap.add_argument('--eps', type=float, default=1e-3, help='movie: disturbance amplitude')
    ap.add_argument('--t_end', type=float, default=80.0)
    ap.add_argument('--frame_dt', type=float, default=0.25)
    ap.add_argument('--stride', type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dict(theory=run_theory, linear=run_linear, movie=run_movie)[a.mode](a, out)


if __name__ == '__main__':
    main()
