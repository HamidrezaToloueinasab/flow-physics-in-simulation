"""
Fields and tracers for the episode 06 video (free pumping, Stokes flow, wave frame solved by stokes.py).

For each amplitude ratio: solve at free pumping, interpolate psi, u, v spectrally onto a fine (xi, eta) grid, then
track tracers in the lab frame, where the velocity is the wave-frame field shifted by c t:
    u_lab(x, y, t) = u_w(x - c t, y) + 1,   v_lab = v_w(x - c t, y)      (units of c, lengths by a)
Checks written to fields.json: time-mean flow from the field (flux through a fixed section over a period) against
Theta from the solver; tracer flux over whole periods against Theta; speed of trapped tracers against the wave speed.

Usage: python fields.py --out run_video --phis 0.3 0.7 0.95 --lam 10
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from stokes import Channel


def cheb_bary(eta_nodes, f, eta_out):
    """Barycentric interpolation from Chebyshev-Lobatto nodes (any order) along the last axis."""
    m = len(eta_nodes) - 1
    w = (-1.0) ** np.arange(m + 1); w[0] *= 0.5; w[-1] *= 0.5
    d = eta_out[:, None] - eta_nodes[None, :]
    exact = np.isclose(d, 0, atol=1e-14)
    d[exact] = 1.0
    c = w[None, :] / d
    c[exact.any(1)] = exact[exact.any(1)].astype(float)
    c /= c.sum(1, keepdims=True)
    return f @ c.T


def fourier_up(f, n_out):
    """Spectral interpolation of a periodic array along axis 0 to n_out points."""
    n = f.shape[0]
    F = np.fft.rfft(f, axis=0)
    F[-1] *= 0.5 if n % 2 == 0 else 1.0                       # split the Nyquist mode
    G = np.zeros((n_out // 2 + 1,) + f.shape[1:], dtype=complex)
    G[:F.shape[0]] = F
    return np.fft.irfft(G, n=n_out, axis=0) * n_out / n


def solve_case(phi, lam, nx, ny, nxf, nyf):
    c = Channel(phi, lam, nx, ny)
    _, dp0 = c.solve(0.0)
    _, dp1 = c.solve(1.0)
    Qh = -dp0 / (dp1 - dp0)
    psi, _ = c.solve(Qh)
    u, v = c.Dy @ psi, -(c.Dx @ psi)
    shape = (nx, ny + 1)
    eta_f = np.linspace(0, 1, nyf)
    out = {}
    for name, f in (('psi', psi), ('u', u), ('v', v)):
        g = fourier_up(f.reshape(shape), nxf)
        out[name] = cheb_bary(c.eta, g, eta_f)
    xi_f = np.arange(nxf) * lam / nxf
    return dict(phi=phi, lam=lam, theta=Qh + 1, Qh=Qh, xi=xi_f, eta=eta_f,
                h=1 + phi * np.sin(2 * np.pi * xi_f / lam), **out)


class Field:
    """Lab-frame velocity at (x, y, t) for the full channel (mirror of the upper half)."""

    def __init__(self, d):
        self.lam, self.phi = d['lam'], d['phi']
        xi = np.append(d['xi'], d['lam'])                      # close the period for interpolation
        wrap = lambda f: np.vstack([f, f[:1]])
        self.iu = RegularGridInterpolator((xi, d['eta']), wrap(d['u']), method='cubic')
        self.iv = RegularGridInterpolator((xi, d['eta']), wrap(d['v']), method='cubic')
        self.ipsi = RegularGridInterpolator((xi, d['eta']), wrap(d['psi']), method='cubic')

    def h(self, xi):
        return 1 + self.phi * np.sin(2 * np.pi * xi / self.lam)

    def wave(self, xi, y):
        """Wave-frame u, v at (xi, y), any sign of y (psi odd in y: u even, v odd)."""
        xi = np.mod(xi, self.lam)
        eta = np.clip(np.abs(y) / self.h(xi), 0, 1)
        p = np.column_stack([xi, eta])
        return self.iu(p), np.sign(y) * self.iv(p)

    def lab(self, x, y, t):
        u, v = self.wave(x - t, y)
        return u + 1.0, v


def track(F, x0, y0, t_end, dt, t0=0.0):
    x, y = x0.copy(), y0.copy()
    for k in range(int(round(t_end / dt))):
        t = t0 + k * dt
        k1 = F.lab(x, y, t)
        k2 = F.lab(x + 0.5 * dt * k1[0], y + 0.5 * dt * k1[1], t + 0.5 * dt)
        k3 = F.lab(x + 0.5 * dt * k2[0], y + 0.5 * dt * k2[1], t + 0.5 * dt)
        k4 = F.lab(x + dt * k3[0], y + dt * k3[1], t + dt)
        x += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        hh = F.h(x - (t + dt))
        y = np.clip(y, -hh, hh)                                # keep round-off from leaving through the wall
    return x, y


def checks(d, F, n_per=4):
    lam = d['lam']
    T = lam                                                    # period, c = 1
    # (1) flux through x = 0 over one period from the field
    ts = np.linspace(0, T, 400, endpoint=False)
    flux = []
    for t in ts:
        hh = F.h(-t)
        ys = np.linspace(-hh, hh, 401)
        u, _ = F.lab(np.zeros_like(ys), ys, t)
        flux.append(np.trapezoid(u, ys))
    theta_field = float(np.mean(flux) / 2)
    # (2) tracers: uniform in area at t = 0 over one wavelength; mean displacement over n periods
    rng = np.random.default_rng(1)
    n = 20000
    x0 = rng.uniform(0, lam, n * 3); y0 = rng.uniform(-2, 2, n * 3)
    keep = np.abs(y0) < F.h(x0); x0, y0 = x0[keep][:n], y0[keep][:n]
    x1, y1 = track(F, x0, y0, n_per * T, T / 400)
    disp = (x1 - x0) / (n_per * T)                             # mean speed of each tracer
    area = 2 * lam                                             # channel area per wavelength (mean h = 1)
    theta_tracer = float(disp.mean() * area / (2 * lam))       # flux = (area/lam) * mean speed, Theta = flux / 2
    # (3) trapped tracers: on the axis under the wave crest (widest point) at t = 0
    xc = lam / 4
    xt = np.full(5, xc); yt = np.linspace(-0.05, 0.05, 5)
    x2, _ = track(F, xt, yt, n_per * T, T / 400)
    return dict(theta_solver=d['theta'], theta_field=theta_field, theta_tracers=theta_tracer,
                reflux_fraction=float((disp < 0).mean()), trapped_speed=((x2 - xt) / (n_per * T)).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='run_video')
    ap.add_argument('--phis', type=float, nargs='+', default=[0.3, 0.7, 0.95])
    ap.add_argument('--lam', type=float, default=10.0)
    ap.add_argument('--nx', type=int, default=128)
    ap.add_argument('--ny', type=int, default=40)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summary = []
    for phi in a.phis:
        t0 = time.time()
        d = solve_case(phi, a.lam, a.nx, a.ny, 512, 121)
        np.savez_compressed(out / f'field_phi{phi:g}.npz', **{k: np.asarray(v) for k, v in d.items()})
        r = dict(phi=phi, lam=a.lam, **checks(d, Field(d)), secs=round(time.time() - t0, 1))
        summary.append(r)
        print(json.dumps(r), flush=True)
    (out / 'fields.json').write_text(json.dumps(dict(nx=a.nx, ny=a.ny, cases=summary), indent=1))


if __name__ == '__main__':
    main()
