"""
Linear advection c_t + u . grad c = 0 by finite volumes: four schemes on the same grid and time step.

Schemes (flux at face i+1/2 for u > 0; C = u dt / dx):
  upwind   F = u c_i                                                     first order, monotone
  lw       F = u [c_i + (1 - C)/2 (c_{i+1} - c_i)]                       Lax-Wendroff, second order, linear
  tvd      F = u [c_i + (1 - C)/2 phi(r_i) (c_{i+1} - c_i)],             flux-limited Lax-Wendroff (Sweby form)
           r_i = (c_i - c_{i-1}) / (c_{i+1} - c_i), limiter phi = minmod, vanleer or superbee
  weno5    F = u c^-_{i+1/2}, fifth-order WENO reconstruction (Jiang and Shu), third-order SSP Runge-Kutta

1D: periodic line, constant u. 2D: velocity fields whose x-velocity depends on y only and y-velocity on x only
(solid-body rotation), dimensional splitting, each row or column a 1D problem with its own Courant number; the
direction is handled by mirroring rows with u < 0. Everything is in flux form, so mass is conserved to round-off.
"""
import numpy as np

LIMITERS = {
    'minmod': lambda r: np.maximum(0.0, np.minimum(1.0, r)),
    'vanleer': lambda r: (r + np.abs(r)) / (1.0 + np.abs(r)),
    'superbee': lambda r: np.maximum.reduce([np.zeros_like(r), np.minimum(2 * r, 1.0), np.minimum(r, 2.0)]),
}


def _sh(c, k):
    """c_{i+k} on a periodic last axis."""
    return np.roll(c, -k, axis=-1)


def face_value(c, C, scheme, limiter='vanleer'):
    """Value carried through face i+1/2 (u > 0), one-step schemes. C broadcasts against c (per row)."""
    if scheme == 'upwind':
        return c
    d = _sh(c, 1) - c
    if scheme == 'lw':
        return c + 0.5 * (1 - C) * d
    if scheme == 'tvd':
        dm = c - _sh(c, -1)
        safe = np.where(d == 0, 1.0, d)
        r = np.where(d == 0, 0.0, dm / safe)
        return c + 0.5 * (1 - C) * LIMITERS[limiter](r) * d
    raise ValueError(scheme)


def weno5_minus(c, eps=1e-6):
    """Jiang-Shu WENO5 reconstruction of c at face i+1/2 from the left (upwind for u > 0)."""
    cm2, cm1, c0, cp1, cp2 = _sh(c, -2), _sh(c, -1), c, _sh(c, 1), _sh(c, 2)
    q0 = (2 * cm2 - 7 * cm1 + 11 * c0) / 6
    q1 = (-cm1 + 5 * c0 + 2 * cp1) / 6
    q2 = (2 * c0 + 5 * cp1 - cp2) / 6
    b0 = 13 / 12 * (cm2 - 2 * cm1 + c0) ** 2 + 0.25 * (cm2 - 4 * cm1 + 3 * c0) ** 2
    b1 = 13 / 12 * (cm1 - 2 * c0 + cp1) ** 2 + 0.25 * (cm1 - cp1) ** 2
    b2 = 13 / 12 * (c0 - 2 * cp1 + cp2) ** 2 + 0.25 * (3 * c0 - 4 * cp1 + cp2) ** 2
    a0, a1, a2 = 0.1 / (eps + b0) ** 2, 0.6 / (eps + b1) ** 2, 0.3 / (eps + b2) ** 2
    return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2)


def step_pos(c, C, scheme, limiter='vanleer'):
    """One time step for u > 0 along the last axis; C >= 0 broadcasts per row."""
    if scheme == 'weno5':
        L = lambda q: -C * (weno5_minus(q) - _sh(weno5_minus(q), -1))
        c1 = c + L(c)
        c2 = 0.75 * c + 0.25 * (c1 + L(c1))
        return c / 3 + 2 / 3 * (c2 + L(c2))
    F = face_value(c, C, scheme, limiter)
    return c - C * (F - _sh(F, -1))


def step(c, C, scheme, limiter='vanleer'):
    """One time step along the last axis for Courant numbers of either sign (C broadcasts per row)."""
    C = np.broadcast_to(np.asarray(C, float), c.shape[:-1] + (1,)) if np.ndim(C) else float(C)
    if np.ndim(C) == 0:
        if C >= 0:
            return step_pos(c, C, scheme, limiter)
        return step_pos(c[..., ::-1], -C, scheme, limiter)[..., ::-1]
    out = np.empty_like(c)
    pos = C[..., 0] >= 0
    out[pos] = step_pos(c[pos], C[pos], scheme, limiter)
    neg = ~pos
    out[neg] = step_pos(c[neg][..., ::-1], -C[neg], scheme, limiter)[..., ::-1]
    return out


def total_variation(c):
    return float(np.abs(_sh(c, 1) - c).sum())


# ---------------------------------------------------------------- 1D test profiles (exact cell averages)
def cell_avg_sine(N, k=1):
    xe = np.arange(N + 1) / N
    return (np.cos(2 * np.pi * k * xe[:-1]) - np.cos(2 * np.pi * k * xe[1:])) * N / (2 * np.pi * k)


def cell_avg(f, N, sub=200):
    """Cell averages on [0, 1) by the midpoint rule on sub points per cell (for profiles with kinks or jumps,
    an error of order (dx/sub)^2 at kinks and dx/sub at jumps, far below any scheme error here)."""
    x = (np.arange(N * sub) + 0.5) / (N * sub)
    return f(x).reshape(N, sub).mean(1)


def profile(x):
    """Square pulse, Gaussian and triangle on a periodic line of length 1."""
    sq = ((x >= 0.10) & (x < 0.30)).astype(float)
    ga = np.exp(-((x - 0.5) / 0.04) ** 2)
    tr = np.clip(1 - np.abs(x - 0.8) / 0.1, 0, None)
    return sq + ga + tr


def run_1d(c0, C, nsteps, scheme, limiter='vanleer', record_tv=False):
    c = c0.copy()
    tv_up = 0.0
    tv = total_variation(c)
    for _ in range(nsteps):
        c = step(c, C, scheme, limiter)
        if record_tv:
            t2 = total_variation(c)
            tv_up = max(tv_up, t2 - tv)
            tv = t2
    return (c, tv_up) if record_tv else c


# ---------------------------------------------------------------- 2D slotted disk (Zalesak)
def zalesak(n, sub=8, pad=0):
    """Slotted disk in the 100 x 100 square resolved by n x n cells: radius 15 centred at (50, 75), slot 5 wide and
    25 deep from the bottom of the disk. pad: extra cells on every side, so the grid covers [-pad h, 100 + pad h]
    and smeared material never reaches the periodic edge. Cell averages by sub x sub sampling.
    Returns c[j, i] (y, x) and the cell size."""
    h = 100.0 / n
    s = -pad * h + (np.arange((n + 2 * pad) * sub) + 0.5) * h / sub
    X, Y = np.meshgrid(s, s)
    n = n + 2 * pad
    inside = (X - 50) ** 2 + (Y - 75) ** 2 <= 15 ** 2
    slot = (np.abs(X - 50) <= 2.5) & (Y <= 75 + 10)
    c = (inside & ~slot).astype(float)
    return c.reshape(n, sub, n, sub).mean((1, 3)), h


def rotate_2d(c, h, scheme, steps_per_turn, turns=1, limiter='vanleer', pad=0, frames=None):
    """Solid-body rotation about (50, 50), one turn in steps_per_turn steps; x and y sweeps in alternating order.
    pad: as in zalesak. frames: optional list of step numbers at which to keep a copy (returned as a list)."""
    n = c.shape[0]
    xc = -pad * h + (np.arange(n) + 0.5) * h
    kept = []
    om = 2 * np.pi / steps_per_turn                      # per step (dt = 1)
    Cx = (-om * (xc - 50) / h)[:, None]                  # x-velocity depends on y (row j)
    Cy = (om * (xc - 50) / h)[:, None]                   # y-velocity depends on x (column i)
    c = c.copy()
    for k in range(steps_per_turn * turns):
        if frames is not None and k in frames:
            kept.append(c.copy())
        if k % 2 == 0:
            c = step(c, Cx, scheme, limiter)
            c = step(c.T, Cy, scheme, limiter).T
        else:
            c = step(c.T, Cy, scheme, limiter).T
            c = step(c, Cx, scheme, limiter)
    if frames is not None:
        if steps_per_turn * turns in frames:
            kept.append(c.copy())
        return c, kept
    return c
