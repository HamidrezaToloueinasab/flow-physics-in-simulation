"""Growth rate of tiny ripples from the eigenvalue problem, interface profile erf(z/delta) held fixed (Chebyshev grid,
clustered at the interface; a different discretisation from rt3d.py and no time stepping).
    n lap w = lap^2 w + k^2 theta,   n theta = -T'(z) w + D lap theta        (w = lap w = theta = 0 far away)"""
import numpy as np
import scipy.linalg as sl
from scipy.optimize import brentq


def exact(k):
    """Sharp interface, no diffusion, equal viscosities, small density difference: n^2 = k (1 - k/q), q^2 = k^2 + n."""
    return brentq(lambda n: n * n - k * (1 - k / np.sqrt(k * k + n)), 1e-10, 10)


def growth(k, delta, D, half, n=160, beta=None):
    beta = beta or max(np.arcsinh(half / delta) * .9, 1.)
    j = np.arange(n + 1); s = np.cos(np.pi * j / n); c = np.r_[2, np.ones(n - 1), 2] * (-1.) ** j
    X = np.tile(s[:, None], (1, n + 1)); dX = X - X.T; Ds = np.outer(c, 1 / c) / (dX + np.eye(n + 1)); Ds -= np.diag(Ds.sum(1))
    z = half * np.sinh(beta * s) / np.sinh(beta); Dz = Ds / (half * beta * np.cosh(beta * s) / np.sinh(beta))[:, None]
    L = (Dz @ Dz)[1:-1, 1:-1] - k * k * np.eye(n - 1); z = z[1:-1]; I = np.eye(n - 1); Tz = 2 / np.sqrt(np.pi) / delta * np.exp(-(z / delta) ** 2)
    A = np.block([[L, k * k * I], [-np.diag(Tz) @ np.linalg.inv(L), D * L]])
    return float(sl.eigvals(A).real.max())


if __name__ == '__main__':
    print('check 1: sharp interface, no diffusion'); worst = 0
    for k in (.1, .25, .526, 1., 2.):
        g = [growth(k, d, 0., 40 / k, 240) for d in (.1 / max(k, .5), .05 / max(k, .5))]; e = exact(k); r = 2 * g[1] - g[0]
        worst = max(worst, abs(r / e - 1)); print('k %.3f  exact %.5f  thickness d %.5f  d/2 %.5f  extrapolated %.5f  error %+.3f %%' % (k, e, g[0], g[1], r, 100 * (r / e - 1)))
    print('largest error %.3f %%' % (100 * worst))
    print('grid: k .3 delta 2 D 1:', [round(growth(.3, 2., 1., 60, n), 7) for n in (80, 120, 160, 240)])
    print('fastest ripple for D = nu')
    K = np.arange(.04, .8, .01)
    for d in (.5, 1, 2, 3, 4, 6, 8, 12):
        g = np.array([growth(k, d, 1., max(60, 8 / k), 120) for k in K]); i = g.argmax()
        print('delta %4.1f  peak k %.2f  wavelength %.1f  rate %.4f  growth stops above k %.2f' % (d, K[i], 2 * np.pi / K[i], g[i], K[g > 0].max()))
