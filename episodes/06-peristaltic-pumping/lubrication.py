"""Long-wavelength, zero-Reynolds-number (lubrication) theory of peristaltic pumping in a 2D channel.

Wall: y = +-h, h(xi) = a (1 + phi sin(2 pi xi / lam)), xi = x - c t (wave frame). Lengths by a, speeds by c.
Wave frame: the walls keep their shape and the flow is steady; the wall material slides along itself at speed c.
Per unit depth, wave-frame flow rate q (constant in xi):  q = -(2 h^3 / 3 mu) dp/dxi - 2 c h.
Lab-frame time-mean flow:  Qbar = q + 2 c a.  Dimensionless  Theta = Qbar / (2 a c).
Pressure rise per wavelength:  dP = int dp/dxi dxi = -(3 mu / 2) int (q + 2 c h) / h^3 dxi.
"""
import numpy as np


def I(n, phi, m=200000):
    """Mean of (1 + phi sin)^-n over one wavelength (numerical)."""
    s = np.sin(2 * np.pi * (np.arange(m) + 0.5) / m)
    return float(np.mean((1 + phi * s) ** -n))


def I_exact(n, phi):
    return {1: (1 - phi**2) ** -0.5, 2: (1 - phi**2) ** -1.5, 3: (1 + phi**2 / 2) * (1 - phi**2) ** -2.5}[n]


def theta_free(phi):
    """Time-mean flow with no pressure rise: Theta0 = 1 - I2/I3 = 3 phi^2 / (2 + phi^2)."""
    return 3 * phi**2 / (2 + phi**2)


def dp_lambda(theta, phi, lam=1.0):
    """Pressure rise per wavelength, units mu c / a (lam in units of a). Linear in Theta, zero at theta_free."""
    q = 2 * theta - 2                                   # q = Qbar - 2ca with a = c = 1, Qbar = 2 Theta
    return -1.5 * lam * (q * I_exact(3, phi) + 2 * I_exact(2, phi))


def centreline_u(h, theta):
    """Wave-frame centreline velocity, units c: u0 = 3 q / (4 h) + 1/2."""
    return 3 * (2 * theta - 2) / (4 * h) + 0.5


def trapping_free_phi():
    """Smallest phi with closed streamlines on the axis at zero pressure rise: phi^2 + 6 phi - 4 = 0."""
    return -3 + np.sqrt(13)


if __name__ == '__main__':
    for phi in (0.2, 0.4, 0.6, 0.8, 0.95):
        print(f'phi {phi}: I1 {I(1, phi):.10f}/{I_exact(1, phi):.10f}  I2 {I(2, phi):.10f}/{I_exact(2, phi):.10f}  '
              f'I3 {I(3, phi):.10f}/{I_exact(3, phi):.10f}  Theta0 {theta_free(phi):.6f}  1-I2/I3 {1 - I(2, phi) / I(3, phi):.6f}  '
              f'dP(Theta0) {dp_lambda(theta_free(phi), phi):.2e}  dP(Theta=0) {dp_lambda(0, phi):.4f}')
    pc = trapping_free_phi()
    print('trapping onset at free pumping, phi =', round(pc, 5))
    for phi in (pc - 0.01, pc + 0.01):
        h = 1 + phi * np.sin(np.linspace(0, 2 * np.pi, 20001))
        u = centreline_u(h, theta_free(phi))
        print(f'  phi {phi:.4f}: centreline u min {u.min():+.4f} max {u.max():+.4f} (sign change = stagnation points)')
