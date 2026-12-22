"""Effective thermal conductivity of a 2D suspension of circular particles (cylinders in cross-section).

Steady conduction, div(k grad T) = 0, in a periodic square cell of side 1 with a mean temperature gradient along x:
T = -x + theta, theta periodic. Finite volumes on an N x N grid, sparse direct solve. Face conductivities come from a
fine image of the particles (8 x 8 pixels per cell): series (harmonic) mean along the line joining two cell centres,
parallel (arithmetic) mean across it. k_eff = mean heat flux along x.

Exact reference for a square array: Rayleigh's multipole method (Rayleigh 1892; Perrins, McKenzie & McPhedran 1979),
with the square-lattice sums S_4k computed directly.

  python conduct.py check --out run         # checks: square array, single particle, energy balance, reciprocity
  python conduct.py suspensions --out run   # dispersed, clustered and chain arrangements, five seeds each
  python conduct.py fields --out run        # fields of one arrangement of each kind (figures)
  python conduct.py morph --out run         # in-between arrangements, dispersed to chains (video)
  python conduct.py contact --out run       # chains with touching particles and with a small fluid gap
"""
import argparse
import json
import time
from math import comb, pi
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ---------------------------------------------------------------- closed forms
def maxwell_2d(f, ratio):
    """Maxwell(-Garnett) for cylinders in 2D, equal to the lower Hashin-Shtrikman bound when ratio > 1."""
    b = (ratio - 1) / (ratio + 1)
    return (1 + b * f) / (1 - b * f)


def hs_upper_2d(f, ratio):
    """Upper Hashin-Shtrikman bound in 2D (fluid as inclusions in the particle phase), in units of k_f."""
    return ratio * maxwell_2d(1 - f, 1 / ratio)


def maxwell_3d(f, ratio):
    """Maxwell for spheres in 3D, in units of k_f."""
    return (ratio + 2 + 2 * f * (ratio - 1)) / (ratio + 2 - f * (ratio - 1))


def lattice_sums(kmax=48, M=600):
    """S_k = sum over the square lattice (unit period, origin excluded) of z^-k, for k = 4, 8, ... (S_2 -> pi)."""
    m, n = np.meshgrid(np.arange(-M, M + 1), np.arange(-M, M + 1))
    z = (m + 1j * n).ravel(); z = z[z != 0]
    S = {2: pi}
    for k in range(4, kmax + 1, 4):
        S[k] = float(np.sum(z ** -float(k)).real) if k <= 8 else float(np.sum(z[np.abs(z) < 30] ** -float(k)).real)
    return S


def rayleigh_square(f, ratio, nmax=31, S=None):
    """k_eff / k_f of a square array of cylinders (area fraction f) by Rayleigh's multipole method, odd orders
    up to nmax."""
    S = S or lattice_sums(2 * nmax + 2)
    a2 = f / pi; b = (ratio - 1) / (ratio + 1)
    odd = list(range(1, nmax + 1, 2)); K = len(odd)
    A = np.eye(K); rhs = np.zeros(K); rhs[0] = 1.0
    for i, n in enumerate(odd):                    # c_n = delta_n1 - sum_m binom(m+n-1, n) S_{m+n} b_m
        for j, m in enumerate(odd):                # b_m = -beta a^(2m) c_m
            s = S.get(m + n, 0.0)
            A[i, j] -= comb(m + n - 1, n) * s * b * a2 ** m
    c = np.linalg.solve(A, rhs)
    return 1 + 2 * pi * b * a2 * c[0]


# ---------------------------------------------------------------- geometry
def kfield(N, centres, r, ratio, sub=4):
    """Cell conductivities (units of k_f) for discs of radius r at the given centres, periodic, area-weighted by
    sub x sub sampling."""
    h = 1.0 / N
    occ = np.zeros((N, N))
    s = (np.arange(sub) + 0.5) / sub
    for cx, cy in centres:
        i0, i1 = int(np.floor((cx - r) / h)) - 1, int(np.ceil((cx + r) / h)) + 1
        j0, j1 = int(np.floor((cy - r) / h)) - 1, int(np.ceil((cy + r) / h)) + 1
        I = np.arange(i0, i1); J = np.arange(j0, j1)
        xs = (I[:, None] + s[None, :]).ravel() * h; ys = (J[:, None] + s[None, :]).ravel() * h
        inside = ((xs[:, None] - cx) ** 2 + (ys[None, :] - cy) ** 2 < r * r)
        frac = inside.reshape(len(I), sub, len(J), sub).mean(axis=(1, 3))
        occ[np.ix_(I % N, J % N)] = np.maximum(occ[np.ix_(I % N, J % N)], frac)
    return 1.0 + (ratio - 1.0) * occ, occ


def fine_image(N, centres, r, sub):
    """Particle indicator on a fine grid of (N sub)^2 pixels, periodic."""
    M = N * sub; h = 1.0 / M
    img = np.zeros((M, M), dtype=bool)
    for cx, cy in centres:
        i0, i1 = int(np.floor((cx - r) / h)) - 1, int(np.ceil((cx + r) / h)) + 2
        j0, j1 = int(np.floor((cy - r) / h)) - 1, int(np.ceil((cy + r) / h)) + 2
        I = np.arange(i0, i1); J = np.arange(j0, j1)
        ins = ((I[:, None] + 0.5) * h - cx) ** 2 + ((J[None, :] + 0.5) * h - cy) ** 2 < r * r
        img[np.ix_(I % M, J % M)] |= ins
    return img


def face_k(img, N, ratio):
    """Face conductivities from the fine image: over the region between two cell centres, harmonic mean along the
    line joining them (series) and arithmetic mean across (parallel)."""
    sub = img.shape[0] // N
    inv = np.where(img, 1.0 / ratio, 1.0).astype(np.float64)
    out = []
    for ax in (0, 1):
        sh = np.roll(inv, -sub // 2, axis=ax)                     # block i spans centre i to centre i+1
        b = sh.reshape(N, sub, N, sub)
        along, across = (1, 3) if ax == 0 else (3, 1)
        out.append((1.0 / b.mean(axis=along)).mean(axis=across - 1 if across > along else across))
    return out


# ---------------------------------------------------------------- solver
def solve(k, faces=None):
    """Periodic cell, unit mean gradient along -x. Returns k_eff (x), theta, fluxes qx (on x faces) and qy, and the
    relative imbalance of the solved equations."""
    N = (k if faces is None else faces[0]).shape[0]; h = 1.0 / N
    if faces is None:
        kx = 2 * k * np.roll(k, -1, 0) / (k + np.roll(k, -1, 0))     # face between i and i+1
        ky = 2 * k * np.roll(k, -1, 1) / (k + np.roll(k, -1, 1))
    else:
        kx, ky = faces
    idx = np.arange(N * N).reshape(N, N)
    e, w = idx, np.roll(idx, -1, 0); nn = np.roll(idx, -1, 1)
    rows, cols, vals = [], [], []
    for kk, nb in ((kx, w), (ky, nn)):
        c = kk.ravel()
        rows += [e.ravel(), e.ravel(), nb.ravel(), nb.ravel()]
        cols += [e.ravel(), nb.ravel(), nb.ravel(), e.ravel()]
        vals += [c, -c, c, -c]
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N * N, N * N))
    # T = -x + theta: the imposed part gives a source; flux across face i->i+1 is kx (T_i - T_{i+1}) / h
    b = np.zeros((N, N))
    b -= kx * h                       # outflow kx*h/h * (dT imposed = +h) leaves cell i ...
    b += np.roll(kx, 1, 0) * h        # ... and enters cell i+1
    b = b.ravel() / h
    A = A / h
    A = A.tolil(); A[0, :] = 0; A[0, 0] = 1.0; A = A.tocsr(); b[0] = 0.0     # fix the constant
    th = spla.spsolve(A.tocsc(), b).reshape(N, N)
    T = th
    qx = kx * ((T - np.roll(T, -1, 0)) / h + 1.0)                # imposed -x gives +1 gradient contribution
    qy = ky * (T - np.roll(T, -1, 1)) / h
    div = (qx - np.roll(qx, 1, 0)) + (qy - np.roll(qy, 1, 1))
    imb = float(np.abs(div[1:, :]).max() / np.abs(qx).mean())     # cell 0 holds the gauge equation
    col = qx.sum(1) / N                                            # flux through each x-face column
    return float(qx.mean()), th, qx, qy, dict(imbalance=imb, column_spread=float(col.max() - col.min()) / float(col.mean()))


def keff(N, centres, r, ratio, sub=8):
    img = fine_image(N, centres, r, sub)
    ke, th, qx, qy, info = solve(None, face_k(img, N, ratio))
    info['f_grid'] = float(img.mean())
    return ke, th, qx, qy, info


# ---------------------------------------------------------------- arrangements
def random_dispersed(n, r, rng, gap=0.0, tries=200000):
    """n non-overlapping discs (periodic), random sequential addition."""
    pts = []
    for _ in range(tries):
        p = rng.random(2)
        ok = True
        for q in pts:
            d = np.abs(p - q); d = np.minimum(d, 1 - d)
            if d @ d < (2 * r + gap) ** 2:
                ok = False; break
        if ok:
            pts.append(p)
            if len(pts) == n:
                return np.array(pts)
    raise RuntimeError('could not place all discs')


def clustered(n, r, rng, nclusters, gap=0.0, align=None):
    """Diffusion-limited-like aggregates: discs added one by one, each touching (at distance 2r + gap) a disc of a
    random cluster. align = 'x' or 'y' biases growth along that direction (chains)."""
    per = [n // nclusters + (1 if i < n % nclusters else 0) for i in range(nclusters)]
    seeds = random_dispersed(nclusters, 4 * r, rng)
    pts = [s for s in seeds]; owner = list(range(nclusters))
    left = per.copy(); left = [x - 1 for x in left]
    while sum(left) > 0:
        c = rng.choice([i for i in range(nclusters) if left[i] > 0])
        members = [i for i, o in enumerate(owner) if o == c]
        for _ in range(500):
            base = pts[rng.choice(members)]
            ang = rng.normal(0, 0.35) + (0 if align == 'x' else pi / 2) + pi * rng.integers(2) \
                if align else rng.random() * 2 * pi
            p = (base + (2 * r + gap) * np.array([np.cos(ang), np.sin(ang)])) % 1.0
            ok = True
            for q in pts:
                d = np.abs(p - q); d = np.minimum(d, 1 - d)
                if d @ d < (2 * r + gap) ** 2 * 0.999:
                    ok = False; break
            if ok:
                pts.append(p); owner.append(c); left[c] -= 1; break
        else:
            raise RuntimeError('cluster growth stuck')
    return np.array(pts)


# ---------------------------------------------------------------- tasks
def run_check(a, out):
    res = {}
    S = lattice_sums(64)
    res['lattice_sums'] = dict(S4=S[4], S8=S[8])
    # Rayleigh convergence in nmax
    res['rayleigh'] = {str(f): {str(rat): [rayleigh_square(f, rat, n, S) for n in (1, 5, 11, 21, 31)]
                                for rat in a.ratios} for f in a.fractions}
    # 1 + 3: square array, FV vs Rayleigh, cells per diameter
    rows = []
    for f in a.fractions:
        r = np.sqrt(f / pi)
        for rat in a.ratios:
            ref = rayleigh_square(f, rat, 31, S)
            for cpd in a.cpd:
                N = int(round(cpd / (2 * r)))
                t0 = time.time(); ke, *_, info = keff(N, [(0.5, 0.5)], r, rat)
                rows.append(dict(f=f, ratio=rat, cpd=cpd, N=N, keff=ke, ref=ref, err=ke / ref - 1,
                                 seconds=time.time() - t0, **info))
                print(rows[-1], flush=True)
    res['square_array'] = rows
    # 2: single small particle, against Maxwell 2D
    rows = []
    for rat in a.ratios:
        f = 0.01; r = np.sqrt(f / pi); N = int(round(64 / (2 * r)))
        ke, *_, info = keff(N, [(0.5, 0.5)], r, rat)
        rows.append(dict(f=f, ratio=rat, N=N, keff=ke, maxwell=maxwell_2d(f, rat), rayleigh=rayleigh_square(f, rat, 31, S),
                         err_maxwell=ke / maxwell_2d(f, rat) - 1, **info))
        print(rows[-1], flush=True)
    res['dilute'] = rows
    # Keller reciprocity on the FV solution: k(ratio) k(1/ratio) = 1 for a square array
    rows = []
    for f in a.fractions:
        r = np.sqrt(f / pi); N = int(round(64 / (2 * r)))
        for rat in a.ratios:
            k1 = keff(N, [(0.5, 0.5)], r, rat)[0]; k2 = keff(N, [(0.5, 0.5)], r, 1 / rat)[0]
            rows.append(dict(f=f, ratio=rat, product=k1 * k2)); print(rows[-1], flush=True)
    res['keller'] = rows
    (out / 'checks.json').write_text(json.dumps(res, indent=1))


def arrangement(kind, n, r, seed):
    rng = np.random.default_rng(seed)
    if kind == 'dispersed':
        return random_dispersed(n, r, rng, gap=0.5 * r)
    if kind == 'clustered':
        return clustered(n, r, rng, 3)
    if kind == 'chains':
        return clustered(n, r, rng, 3, align='x')
    raise ValueError(kind)


def _case(job):
    f, kind, seed, cpd, n, ratio = job
    r = np.sqrt(f / (n * pi))
    P = arrangement(kind, n, r, seed)
    N = int(round(cpd / (2 * r))); t0 = time.time()
    kx, *_, info = keff(N, P, r, ratio)
    ky = keff(N, P[:, ::-1], r, ratio)[0]
    return dict(f=f, kind=kind, seed=seed, cpd=cpd, N=N, n=n, ratio=ratio, kx=kx, ky=ky, seconds=time.time() - t0,
                centres=P.tolist(), r=float(r), **info)


def run_suspensions(a, out):
    """All cases, spread over worker processes (the sparse direct solve uses one core)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    jobs = [(f, kind, seed, cpd, a.n, a.ratio) for f in a.fractions for kind in ('dispersed', 'clustered', 'chains')
            for seed in range(a.seeds) for cpd in ([a.cpd, 2 * a.cpd] if seed == 0 and f == a.grid_f else [a.cpd])]
    jobs.sort(key=lambda j: -(j[3] ** 2 / j[0]))                  # largest grids first
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for fut in as_completed([ex.submit(_case, j) for j in jobs]):
            rows.append(fut.result())
            print({k: v for k, v in rows[-1].items() if k != 'centres'}, flush=True)
    rows.sort(key=lambda r: (r['f'], r['kind'], r['seed'], r['cpd']))
    ref = {str(f): dict(maxwell_2d=maxwell_2d(f, a.ratio), hs_upper_2d=hs_upper_2d(f, a.ratio)) for f in a.fractions}
    (out / 'suspensions.json').write_text(json.dumps(dict(rows=rows, bounds=ref), indent=1))


def field_of(P, r, N, ratio):
    """Solve one arrangement and return the fields used by the figures and the video."""
    img = fine_image(N, P, r, 8)
    ke, th, qx, qy, info = solve(None, face_k(img, N, ratio))
    h = 1.0 / N
    x = (np.arange(N) + 0.5) * h
    T = -x[:, None] + th
    qxc = 0.5 * (qx + np.roll(qx, 1, 0)); qyc = 0.5 * (qy + np.roll(qy, 1, 1))
    occ = img.reshape(N, 8, N, 8).mean(axis=(1, 3))
    H = np.cumsum(qx, axis=1) * h - np.cumsum(qy[:, -1])[:, None] * h
    return dict(T=T.astype(np.float32), qx=qxc.astype(np.float32), qy=qyc.astype(np.float32),
                occ=occ.astype(np.float32), H=H.astype(np.float64), centres=P, r=r, keff=ke), info


def morph_path(P0, P1, r, nframes, eased=False):
    """In-between arrangements from P0 to P1 for the video. Each particle is paired with one target (minimum total
    periodic travel), moves along the shortest periodic path with an ease-in-out, and overlapping pairs are pushed
    apart so that the particle area stays the same in every frame. The gap kept between neighbours closes
    with the motion, so particles that touch in the final arrangement come into contact gradually."""
    from scipy.optimize import linear_sum_assignment
    d = P1[None, :, :] - P0[:, None, :]
    d -= np.round(d)
    _, j = linear_sum_assignment((d ** 2).sum(-1))
    D = d[np.arange(len(P0)), j]
    frames = []
    ts = np.linspace(0.0, 1.0, nframes)
    if eased:                                             # slow start and end: one solution per video frame
        ts = ts * ts * (3 - 2 * ts)
    for t in ts:
        e = t * t * (3 - 2 * t)
        P = (P0 + e * D) % 1.0
        if 0.0 < t < 1.0:
            dmin = 2 * r * (1 + 0.02 * (1 - e))
            for _ in range(400):
                v = P[:, None, :] - P[None, :, :]; v -= np.round(v)
                dist = np.sqrt((v ** 2).sum(-1)) + np.eye(len(P))
                over = np.clip(dmin - dist, 0, None); np.fill_diagonal(over, 0)
                if over.max() < 1e-5 * r:
                    break
                P = (P + 0.5 * (over[:, :, None] * v / dist[:, :, None]).sum(1)) % 1.0
        frames.append((float(e), P.copy()))
    return frames


def _morph_frame(job):
    i, e, P, r, N, ratio, out = job
    t0 = time.time()
    F, info = field_of(P, r, N, ratio)
    np.savez_compressed(Path(out) / f'morph_{i:03d}.npz', ease=e, **F)
    return i, e, F['keff'], time.time() - t0, info


def run_morph(a, out):
    """Video frames: the dispersed arrangement drifting into the chain arrangement (same particles, same seed)."""
    from concurrent.futures import ProcessPoolExecutor
    r = np.sqrt(a.f / (a.n * pi))
    N = int(round(a.cpd / (2 * r)))
    P0 = arrangement('dispersed', a.n, r, a.seed); P1 = arrangement('chains', a.n, r, a.seed)
    path = morph_path(P0, P1, r, a.frames, a.eased)
    (out / 'morph').mkdir(exist_ok=True)
    jobs = [(i, e, P, r, N, a.ratio, str(out / 'morph')) for i, (e, P) in enumerate(path)]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, e, ke, sec, info in ex.map(_morph_frame, jobs):
            rows.append(dict(frame=i, ease=e, keff=ke, seconds=sec, **info))
            print('frame %3d  ease %.3f  k_eff %.4f  %.1f s' % (i, e, ke, sec), flush=True)
    json.dump(dict(f=a.f, n=a.n, ratio=a.ratio, seed=a.seed, cpd=a.cpd, N=N, r=r, frames=rows),
              open(out / 'morph_summary.json', 'w'), indent=1)


def push_apart(P, dmin, r, iters=2000):
    """Move particles the least needed so that no two centres are closer than dmin (periodic)."""
    P = P.copy()
    for _ in range(iters):
        v = P[:, None, :] - P[None, :, :]; v -= np.round(v)
        d = np.sqrt((v ** 2).sum(-1)) + np.eye(len(P))
        o = np.clip(dmin - d, 0, None); np.fill_diagonal(o, 0)
        if o.max() < 1e-6 * r:
            break
        P = (P + 0.5 * (o[:, :, None] * v / d[:, :, None]).sum(1)) % 1.0
    return P


def run_contact(a, out):
    """Chain arrangement (seed) with touching neighbours, and with a fluid gap of a few % of a diameter kept between
    them, on two grids."""
    r = np.sqrt(a.f / (a.n * pi))
    P = arrangement('chains', a.n, r, a.seed) % 1.0
    res = {}
    for cpd in a.cpd:
        N = int(round(cpd / (2 * r)))
        for g in a.gaps:
            Q = P if g == 0 else push_apart(P, 2 * r * (1 + g), r)
            F, info = field_of(Q, r, N, a.ratio)
            key = str(g) if cpd == a.cpd[0] else f'{g}_cpd{cpd}'
            res[key] = F['keff']
            print('cpd %d  gap %.0f %% of a diameter  k_eff %.4f' % (cpd, 100 * g, F['keff']), flush=True)
    json.dump(res, open(out / 'contact_gap.json', 'w'), indent=1)


def run_fields(a, out):
    """Temperature and heat-flux fields of one realisation per arrangement, for the figures and the video."""
    r = np.sqrt(a.f / (a.n * pi))
    for kind in ('dispersed', 'clustered', 'chains'):
        P = arrangement(kind, a.n, r, a.seed)
        N = int(round(a.cpd / (2 * r)))
        img = fine_image(N, P, r, 8)
        ke, th, qx, qy, info = solve(None, face_k(img, N, a.ratio))
        h = 1.0 / N
        x = (np.arange(N) + 0.5) * h
        T = -x[:, None] + th                                        # temperature, mean gradient -1 along x
        qxc = 0.5 * (qx + np.roll(qx, 1, 0)); qyc = 0.5 * (qy + np.roll(qy, 1, 1))
        occ = img.reshape(N, 8, N, 8).mean(axis=(1, 3))
        # heat function at the cell corners (x faces, top edges), dH/dy = qx, dH/dx = -qy: its contours are
        # heat-flux lines. Along the bottom edge (y-face between rows N-1 and 0) H changes by the flux crossing it.
        H = np.cumsum(qx, axis=1) * h - np.cumsum(qy[:, -1])[:, None] * h
        np.savez_compressed(out / f'field_{kind}.npz', T=T.astype(np.float32), qx=qxc.astype(np.float32),
                            qy=qyc.astype(np.float32), occ=occ.astype(np.float32), H=H.astype(np.float64), centres=P, r=r, keff=ke,
                            f=a.f, ratio=a.ratio)
        print(kind, N, 'k_eff %.4f' % ke, info, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check')
    c.add_argument('--fractions', type=float, nargs='+', default=[0.05, 0.2, 0.5])
    c.add_argument('--ratios', type=float, nargs='+', default=[10.0, 60.0])
    c.add_argument('--cpd', type=int, nargs='+', default=[8, 16, 32, 64])
    c.add_argument('--out', default='run')
    c = sub.add_parser('suspensions')
    c.add_argument('--fractions', type=float, nargs='+', default=[0.02, 0.05, 0.10])
    c.add_argument('--n', type=int, default=30, help='particles per cell')
    c.add_argument('--ratio', type=float, default=60.0, help='k_p / k_f')
    c.add_argument('--seeds', type=int, default=5)
    c.add_argument('--cpd', type=int, default=24, help='cells per particle diameter')
    c.add_argument('--grid_f', type=float, default=0.05, help='fraction at which seed 0 is also run at 2 cpd')
    c.add_argument('--workers', type=int, default=12)
    c.add_argument('--out', default='run')
    c = sub.add_parser('contact')
    c.add_argument('--f', type=float, default=0.10)
    c.add_argument('--n', type=int, default=30)
    c.add_argument('--ratio', type=float, default=60.0)
    c.add_argument('--seed', type=int, default=0)
    c.add_argument('--gaps', type=float, nargs='+', default=[0.0, 0.01, 0.02])
    c.add_argument('--cpd', type=int, nargs='+', default=[24, 48])
    c.add_argument('--out', default='run')
    c = sub.add_parser('morph'); c.add_argument('--eased', action='store_true', help='slow start and end, one solution per video frame')
    c.add_argument('--f', type=float, default=0.10)
    c.add_argument('--n', type=int, default=30)
    c.add_argument('--ratio', type=float, default=60.0)
    c.add_argument('--seed', type=int, default=0)
    c.add_argument('--cpd', type=int, default=24)
    c.add_argument('--frames', type=int, default=61)
    c.add_argument('--workers', type=int, default=12)
    c.add_argument('--out', default='run')
    c = sub.add_parser('fields')
    c.add_argument('--f', type=float, default=0.10)
    c.add_argument('--n', type=int, default=30)
    c.add_argument('--ratio', type=float, default=60.0)
    c.add_argument('--seed', type=int, default=0)
    c.add_argument('--cpd', type=int, default=24)
    c.add_argument('--out', default='run')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    if a.cmd == 'contact':
        return run_contact(a, out)
    if a.cmd == 'morph':
        return run_morph(a, out)
    if a.cmd == 'check':
        run_check(a, out)
    elif a.cmd == 'suspensions':
        run_suspensions(a, out)
    elif a.cmd == 'fields':
        run_fields(a, out)


if __name__ == '__main__':
    main()
