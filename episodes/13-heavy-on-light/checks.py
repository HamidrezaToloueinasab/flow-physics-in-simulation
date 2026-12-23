"""Checks of the 3D solver.   python checks.py growth | budget | finger DIM REP      (results in run/)"""
import json
import os
import sys

import numpy as np

W_ = int(os.environ.get('THREADS', '8')); os.environ['NUMBA_NUM_THREADS'] = str(W_)
from rt3d import Flow            # noqa: E402
from theory import growth        # noqa: E402


def growth_check():
    """Eight tiny ripples of different sizes and directions at once, profile held fixed, against the eigenvalue solver."""
    W, H, d = 100., 160., 2.; F = Flow(32, 32, 384, W, H, frozen=True, workers=W_); X, Y = np.meshgrid(F.x, F.y); g = 2 * np.pi / W
    modes = [(1, 0), (1, 1), (2, 1), (3, 0), (3, 2), (4, 3), (6, 2), (8, 5)]; rng = np.random.default_rng(3)
    F.set_theta(1e-8 * sum(np.cos(g * (a * X + b * Y) + rng.uniform(0, 6.28)) for a, b in modes), d)
    amp = lambda: [np.sqrt((np.abs(F.q[2][:, b, a]) ** 2).sum()) for a, b in modes]      # noqa: E731
    T, A = [], []
    while F.t < 30 - 1e-9:
        F.step(.05)
        if abs(F.t / 5 - round(F.t / 5)) < 1e-6: T.append(F.t); A.append(amp())
    A = np.log(np.array(A)); rows = []
    for i, (a, b) in enumerate(modes):
        k = g * np.hypot(a, b); s = (A[-1, i] - A[-3, i]) / (T[-1] - T[-3]); e = growth(k, d, 1., H / 2, 200)
        rows.append(dict(k=k, simulation=s, theory=e, error=s / e - 1, previous=(A[-3, i] - A[-5, i]) / 10))
        print('mode %s k %.3f  simulation %.5f (10 earlier %.5f)  theory %.5f  difference %+.3f %%' % ((a, b), k, s, rows[-1]['previous'], e, 100 * (s / e - 1)), flush=True)
    json.dump(rows, open('run/growth.json', 'w'), indent=1)


def budget_check():
    W, H = 75., 150.; F = Flow(80, 80, 160, W, H, workers=W_); rng = np.random.default_rng(1); F.set_theta(rng.normal(0, .4, (80, 80)), 2.)
    B = [F.budget()[0]]; F.step(.02)
    while F.t < 42:
        F.step(F.dt_cfl(.7, .1)); B.append(F.budget()[0])
    t, ke, pe, ep, di = (np.array([b[k] for b in B]) for k in ('t', 'ke', 'pe', 'eps', 'dif'))
    c = lambda y: np.r_[0, np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(t))]                 # noqa: E731
    for i in np.searchsorted(t, [10, 20, 30, 41]):
        rel = pe[0] - pe[i]; got = ke[i] - ke[0] + c(ep)[i] + c(di)[i]
        print('t %.1f  height energy released %.4f = motion %.4f + friction %.4f + diffusion %.4f  mismatch %+.3f %%  heavy change %.1e  steps %d' % (t[i], rel, ke[i], c(ep)[i], c(di)[i], 100 * (got / rel - 1), B[i]['heavy'] - B[0]['heavy'], i), flush=True)
    json.dump(B, open('run/budget.json', 'w'))


def finger(dim, Rep, n=64):
    lam = Rep ** (2 / 3); H = 8 * lam; F = Flow(n, n if dim == 3 else 1, 8 * n, lam, H, workers=W_); X, Y = np.meshgrid(F.x, F.y); g = 2 * np.pi / lam
    eta = .05 * lam * (np.cos(g * X) if dim == 2 else (np.cos(g * X) + np.cos(g * Y)) / 2); F.set_theta(eta, .04 * lam); T, Z = [], []; F.step(1e-3 * lam ** .5); nxt = 0.; s = lam ** .5
    while F.t < 9 * s:
        F.step(F.dt_cfl(.8, .03 * s))
        if F.t >= nxt:
            nxt += .1 * s; p = F.theta()[:, 0, 0]; i = np.where(p < 0)[0].max(); T.append(F.t / s); Z.append((F.z[i] + p[i] / (p[i] - p[i + 1]) * H / (8 * n)) / lam)
            if Z[-1] > 3.4: break
    T, Z = np.array(T), np.array(Z); U = np.gradient(np.convolve(np.pad(Z, 2, 'edge'), np.ones(5) / 5, 'valid'), T); lim = (1 / (3 * np.pi)) ** .5 if dim == 2 else (1 / np.pi) ** .5
    print('%dD Re_p %5d n %d  limit %.3f  speed at t=1..: ' % (dim, Rep, n, lim), ' '.join('%.2f' % np.interp(q, T, U) for q in np.arange(1, T[-1], 1)), ' peak %.3f' % U[3:-3].max(), 'tip %.2f' % Z[-1], flush=True)
    json.dump(dict(t=T.tolist(), z=Z.tolist(), u=U.tolist(), limit=lim), open('run/finger_%dd_%d_%d.json' % (dim, Rep, n), 'w'))


if __name__ == '__main__':
    a = sys.argv[1:]; os.makedirs('run', exist_ok=True)
    growth_check() if a[0] == 'growth' else budget_check() if a[0] == 'budget' else finger(int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 64)
