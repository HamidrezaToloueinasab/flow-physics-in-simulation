"""Rayleigh-Taylor instability: heavy fluid on light, 3D (or 2D with one row), miscible, small density difference.

Units: length (nu^2/Ag)^(1/3), time (nu/(Ag)^2)^(1/3), so viscosity = 1 and A g = 1. theta = +1 heavy, -1 light.
    u_t + u.grad u = -grad p + lap u - theta z,   div u = 0,   theta_t + u.grad theta = lap(theta) / Sc
Fourier in x and y (periodic), cosine or sine series in z (free-slip walls, no flux), 2/3 dealiasing, three-stage
Runge-Kutta with friction and diffusion treated exactly.
"""
import numba as nb
import numpy as np
import scipy.fft as sf
from scipy.special import erf


@nb.njit(parallel=True, cache=True)
def pcopy(a):
    b = np.empty_like(a)
    for m in nb.prange(a.shape[0]):
        b[m] = a[m]
    return b


@nb.njit(parallel=True, cache=True)
def shift(h, way):
    """Moves a sine series between mode m at index m - 1 and mode m at index m."""
    n = h.shape[0]
    for j in nb.prange(h.shape[1]):
        for i in range(h.shape[2]):
            if way > 0:
                for m in range(n - 1, 0, -1): h[m, j, i] = h[m - 1, j, i]
                h[0, j, i] = 0
            else:
                for m in range(n - 1): h[m, j, i] = h[m + 1, j, i]
                h[n - 1, j, i] = 0


@nb.njit(parallel=True, fastmath=True, cache=True)
def curl(u, v, w, kx, ky, kz, a, b, c):
    """Vorticity (a, b sine series, c cosine series)."""
    for m in nb.prange(u.shape[0]):
        for j in range(u.shape[1]):
            for i in range(u.shape[2]):
                a[m, j, i] = 1j * ky[j] * w[m, j, i] + kz[m] * v[m, j, i]
                b[m, j, i] = -kz[m] * u[m, j, i] - 1j * kx[i] * w[m, j, i]
                c[m, j, i] = 1j * kx[i] * v[m, j, i] - 1j * ky[j] * u[m, j, i]


@nb.njit(parallel=True, fastmath=True, cache=True)
def products(u, v, w, a, b, c, t, out):
    peak = np.zeros((u.shape[0], 3))
    for m in nb.prange(u.shape[0]):
        x = y = z = 0.
        for j in range(u.shape[1]):
            for i in range(u.shape[2]):
                U, V, Q, A, B, D, T = u[m, j, i], v[m, j, i], w[m, j, i], a[m, j, i], b[m, j, i], c[m, j, i], t[m, j, i]
                x = max(x, abs(U)); y = max(y, abs(V)); z = max(z, abs(Q))
                out[0, m, j, i] = V * D - Q * B; out[1, m, j, i] = Q * A - U * D; out[2, m, j, i] = U * B - V * A - T
                out[3, m, j, i] = U * T; out[4, m, j, i] = V * T; out[5, m, j, i] = Q * T
        peak[m] = x, y, z
    return peak


@nb.njit(parallel=True, fastmath=True, cache=True)
def assemble(n0, n1, n2, n3, n4, n5, kx, ky, kz, keep, r):
    """Adds the weight, removes the pressure part, forms minus the divergence of the theta flux, dealiases."""
    for m in nb.prange(n0.shape[0]):
        for j in range(n0.shape[1]):
            for i in range(n0.shape[2]):
                if not (keep[0][m] and keep[1][j] and keep[2][i]):
                    r[0, m, j, i] = r[1, m, j, i] = r[2, m, j, i] = r[3, m, j, i] = 0; continue
                X, Y = n0[m, j, i], n1[m, j, i]; Z = n2[m, j, i]
                k2 = kx[i] ** 2 + ky[j] ** 2 + kz[m] ** 2
                if k2 > 0:
                    d = (1j * kx[i] * X + 1j * ky[j] * Y + kz[m] * Z) / k2
                    X += 1j * kx[i] * d; Y += 1j * ky[j] * d; Z -= kz[m] * d
                r[0, m, j, i] = X; r[1, m, j, i] = Y; r[2, m, j, i] = Z
                r[3, m, j, i] = -(1j * kx[i] * n3[m, j, i] + 1j * ky[j] * n4[m, j, i] + kz[m] * n5[m, j, i])


@nb.njit(parallel=True, fastmath=True, cache=True)
def combine(q0, q, n, ex, ey, ez, fx, fy, fz, frozen, c0, c1, c2, out):
    """out = c0 E^a q0 + E^b (c1 q + c2 n); e* belong to the first factor, f* to the second (four fields, last is theta)."""
    for m in nb.prange(q.shape[1]):
        for s in range(4):
            g = 1 if s == 3 else 0
            for j in range(q.shape[2]):
                for i in range(q.shape[3]):
                    hold = frozen and s == 3 and i == 0 and j == 0
                    if hold:
                        out[s, m, j, i] = q0[s, m, j, i]; continue
                    e = ex[g, i] * ey[g, j] * ez[g, m]; f = fx[g, i] * fy[g, j] * fz[g, m]
                    out[s, m, j, i] = c0 * e * q0[s, m, j, i] + f * (c1 * q[s, m, j, i] + c2 * n[s, m, j, i])


class Flow:
    def __init__(self, nx, ny, nz, W, H, Sc=1., Wy=None, frozen=False, single=False, workers=-1):
        self.nx, self.ny, self.nz, self.W, self.H, self.D, self.frozen, self.wk = nx, ny, nz, W, H, 1 / Sc, frozen, workers
        self.Wy = Wy or W; self.F, self.Cx = (np.float32, np.complex64) if single else (np.float64, np.complex128)
        f = self.F
        self.kx = (2 * np.pi / W * np.arange(nx // 2 + 1)).astype(f); self.ky = (2 * np.pi / self.Wy * sf.fftfreq(ny, 1 / ny)).astype(f)
        self.kz = (np.pi / H * np.arange(nz)).astype(f)
        self.keep = (np.arange(nz) < 2 / 3 * nz, np.abs(sf.fftfreq(ny, 1 / ny)) < max(ny / 3, 1), np.arange(nx // 2 + 1) < nx / 3)
        self.x = np.arange(nx) * W / nx; self.y = np.arange(ny) * self.Wy / ny; self.z = (np.arange(nz) + .5) * H / nz - H / 2
        sh = (nz, ny, nx // 2 + 1); self.q = np.zeros((4,) + sh, self.Cx); self.t = 0.
        self.buf = [np.zeros((4,) + sh, self.Cx) for _ in range(3)]; self.om = np.empty((3,) + sh, self.Cx)
        self.pr = np.empty((6, nz, ny, nx), f); self.peak = np.zeros(3)

    # cosine (sine=False) or sine series in z; a sine field keeps mode m at index m, so index 0 is empty
    def fwd(self, a, sine):
        h = sf.rfft2(a, axes=(1, 2), workers=self.wk); tr = sf.dst if sine else sf.dct
        h = tr(h, 2, axis=0, workers=self.wk, overwrite_x=True)
        if sine:
            shift(h, 1)
        return h

    def inv(self, h, sine):
        h = pcopy(h)
        if sine:
            shift(h, -1)
        tr = sf.idst if sine else sf.idct; h = tr(h, 2, axis=0, workers=self.wk, overwrite_x=True)
        return sf.irfft2(h, s=(self.ny, self.nx), axes=(1, 2), workers=self.wk, overwrite_x=True)

    def rhs(self, q, out):
        curl(q[0], q[1], q[2], self.kx, self.ky, self.kz, *self.om); h, o = q, self.om
        jobs = [(h[0], 0), (h[1], 0), (h[2], 1), (o[0], 1), (o[1], 1), (o[2], 0), (h[3], 0)]
        r = [self.inv(*j) for j in jobs]
        self.peak = products(*r, self.pr).max(0)                  # includes the weight -theta along z
        n = [self.fwd(self.pr[s], sine) for s, sine in enumerate((0, 0, 1, 0, 0, 1))]
        assemble(*n, self.kx, self.ky, self.kz, self.keep, out)
        return out

    def factors(self, dt):
        g = lambda k: np.array([np.exp(-k * k * dt), np.exp(-self.D * k * k * dt)], self.F)      # noqa: E731
        return g(self.kx), g(self.ky), g(self.kz)

    def step(self, dt):
        """Three-stage strong-stability-preserving Runge-Kutta with integrating factor."""
        o = self.q; E1, Eh, Em = self.factors(dt), self.factors(dt / 2), self.factors(-dt / 2); fz = self.frozen; f = self.F; n, a, b = self.buf
        self.rhs(o, n); combine(o, o, n, *E1, *E1, fz, f(0), f(1), f(dt), a)
        self.rhs(a, n); combine(o, a, n, *Eh, *Em, fz, f(.75), f(.25), f(.25 * dt), b)
        self.rhs(b, n); combine(o, b, n, *E1, *Eh, fz, f(1 / 3), f(2 / 3), f(2 / 3 * dt), a)
        self.q, self.buf = a, [n, o, b]; self.t += dt

    def dt_cfl(self, cfl=.9, most=.1):
        s = self.peak[0] * self.nx / self.W + self.peak[1] * (self.ny / self.Wy if self.ny > 1 else 0) + self.peak[2] * self.nz / self.H
        return min(most, cfl / (s + 1e-30))

    def set_theta(self, eta, delta):
        """Interface at height eta(x, y), error-function profile of thickness delta."""
        th = erf((self.z[:, None, None] - np.asarray(eta)[None]) / delta).astype(self.F)
        h = self.fwd(np.broadcast_to(th, (self.nz, self.ny, self.nx)).copy(), 0)
        h *= (self.keep[0][:, None, None] & self.keep[1][None, :, None] & self.keep[2][None, None, :]); self.q[:] = 0; self.q[3] = h

    def theta(self): return self.inv(self.q[3], 0)

    def budget(self):
        """Volume means: heavy share, motion energy, height energy, friction loss, loss by diffusion; and the mean profile."""
        u, v, w = self.inv(self.q[0], 0), self.inv(self.q[1], 0), self.inv(self.q[2], 1); th = self.theta()
        curl(self.q[0], self.q[1], self.q[2], self.kx, self.ky, self.kz, *self.om)
        a, b, c = self.inv(self.om[0], 1), self.inv(self.om[1], 1), self.inv(self.om[2], 0); pr = th.mean((1, 2), dtype=float)
        m = lambda s: float(np.mean(s * s, dtype=float))                                         # noqa: E731
        # wall values of the mean profile from its cosine series
        s = self.q[3][:, 0, 0].real.astype(float) / (self.nx * self.ny * self.nz); s[0] /= 2; sg = (-1.) ** np.arange(self.nz)
        pe = -2 * sum((1 - sg[1:]) * s[1:] / self.kz[1:].astype(float) ** 2) / (2 * self.H)       # exact mean of theta z for the series
        return dict(t=self.t, heavy=float(pr.mean()), ke=.5 * (m(u) + m(v) + m(w)), pe=pe, eps=m(a) + m(b) + m(c),
                    dif=self.D * float((s * sg).sum() - s.sum()) / self.H, wmax=float(np.abs(w).max())), pr
