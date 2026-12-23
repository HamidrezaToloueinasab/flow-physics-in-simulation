"""Ray casting of the simulated mixture in a box: the surface between heavy and light, cut faces, soft shadow, openness."""
import numba as nb
import numpy as np
from scipy.ndimage import gaussian_filter, spline_filter1d

W, H = 160., 320.


def field(q, path='run/film_192/'):
    """theta at a saved time, or between saved times by a smooth cubic through the four nearest."""
    k = int(np.floor(q)); a = q - k; get = lambda i: np.load(f'{path}t{min(max(i, 0), 387):04d}.npy').astype(np.float32)      # noqa: E731
    if a < 1e-6: t = get(k)
    else:
        w = (-.5 * a + a * a - .5 * a ** 3, 1 - 2.5 * a * a + 1.5 * a ** 3, .5 * a + 2 * a * a - 1.5 * a ** 3, -.5 * a * a + .5 * a ** 3); t = sum(np.float32(c) * get(k - 1 + i) for i, c in enumerate(w))
    return t / 65535 * 2.04 - 1.02


def load(q):
    t = field(q); n = t.shape[1]; h = W / n; soft = gaussian_filter((t > 0).astype(np.float32), 5. / h, mode=('nearest', 'wrap', 'wrap'))
    for a, mo in ((0, 'mirror'), (1, 'grid-wrap'), (2, 'grid-wrap')): t = spline_filter1d(t, 3, axis=a, output=np.float32, mode=mo)
    return t, soft


@nb.njit(fastmath=True, inline='always')
def lin(G, x, y, z):
    nz, ny, nx = G.shape; h = 160. / nx
    a = x / h; b = y / h; c = min(max((z + 160.) / h - .5, 0.), nz - 1.001); i = int(np.floor(a)); j = int(np.floor(b)); k = int(c); a -= i; b -= j; c -= k
    i0 = i % nx; i1 = (i + 1) % nx; j0 = j % ny; j1 = (j + 1) % ny
    return ((1 - c) * ((1 - b) * ((1 - a) * G[k, j0, i0] + a * G[k, j0, i1]) + b * ((1 - a) * G[k, j1, i0] + a * G[k, j1, i1]))
            + c * ((1 - b) * ((1 - a) * G[k + 1, j0, i0] + a * G[k + 1, j0, i1]) + b * ((1 - a) * G[k + 1, j1, i0] + a * G[k + 1, j1, i1])))


@nb.njit(fastmath=True, inline='always')
def w4(t):
    s = 1 - t
    return (s * s * s / 6, (4 - 6 * t * t + 3 * t ** 3) / 6, (4 - 6 * s * s + 3 * s ** 3) / 6, t ** 3 / 6), (-s * s / 2, (3 * t * t - 4 * t) / 2, (4 * s - 3 * s * s) / 2, t * t / 2)


@nb.njit(fastmath=True)
def cub(C, x, y, z):
    """Cubic spline: value and gradient."""
    nz, ny, nx = C.shape; h = 160. / nx; a = x / h; b = y / h; c = min(max((z + 160.) / h - .5, 1.), nz - 2.001)
    i = int(np.floor(a)); j = int(np.floor(b)); k = int(c); wa, da = w4(a - i); wb, db = w4(b - j); wc, dc = w4(c - k); f = gx = gy = gz = 0.
    for r in range(4):
        kk = min(max(k - 1 + r, 0), nz - 1)
        for q in range(4):
            jj = (j - 1 + q) % ny
            for p in range(4):
                v = C[kk, jj, (i - 1 + p) % nx]; f += v * wa[p] * wb[q] * wc[r]; gx += v * da[p] * wb[q] * wc[r]; gy += v * wa[p] * db[q] * wc[r]; gz += v * wa[p] * wb[q] * dc[r]
    return f, gx / h, gy / h, gz / h


@nb.njit(fastmath=True, inline='always')
def clip(o, d, lo, hi):
    t0 = -1e9; t1 = 1e9; ax = 0
    for m in range(3):
        if abs(d[m]) < 1e-9:
            if o[m] < lo[m] or o[m] > hi[m]: return 1., 0., 0
            continue
        a = (lo[m] - o[m]) / d[m]; b = (hi[m] - o[m]) / d[m]
        if a > b: a, b = b, a
        if a > t0: t0 = a; ax = m
        t1 = min(t1, b)
    return t0, t1, ax


def blocks(C, side, b=8):
    """Largest amount of solid in every block of b cells and its neighbours: lets rays cross empty space in long steps."""
    nz, ny, nx = C.shape; m = (side * C).reshape(nz // b, b, ny // b, b, nx // b, b).max((1, 3, 5))
    for a in (0, 1, 2):
        u, d = np.roll(m, 1, a), np.roll(m, -1, a)
        if a == 0: u[0], d[-1] = m[0], m[-1]
        m = np.maximum(m, np.maximum(u, d))
    return m


@nb.njit(fastmath=True, inline='always')
def empty(B, x, y, z, level):
    nz, ny, nx = B.shape; h = 160. / nx; k = min(max(int((z + 160.) / h), 0), nz - 1); return B[k, int(np.floor(y / h)) % ny, int(np.floor(x / h)) % nx] < level - .05


@nb.njit(parallel=True, fastmath=True)
def surface(C, S, B, eye, ex, ey, ez, fov, nw, nh, lo, hi, level, side, light, cx, cy):
    """side +1: heavy is solid, -1: light is solid. Per pixel: kind (0 none, 1 surface, 2 cut face, 3 seen but empty), normal, position, value, shadow, openness, depth."""
    out = np.zeros((nh, nw, 11), np.float32)
    for j in nb.prange(nh):
        for i in range(nw):
            u = ((i + .5) / nw - .5 + cx) * fov * nw / nh; v = (.5 - (j + .5) / nh + cy) * fov; d = ez + u * ex + v * ey; d = d / np.sqrt((d ** 2).sum())
            t0, t1, ax = clip(eye, d, lo, hi); t0 = max(t0, 0.)
            if t1 <= t0: continue
            o = out[j, i]; o[0] = 3; o[10] = t1; t = t0 + 1e-4; p = eye + t * d; f = side * (cub(C, p[0], p[1], p[2])[0] - level); kind = 0; n = np.zeros(3)
            if f > 0:
                kind = 2; n[ax] = -np.sign(d[ax])
            else:
                g0 = g1 = -9.; ta = t
                while t < t1:
                    q = eye + t * d
                    if empty(B, q[0], q[1], q[2], side * level):
                        t += 5.; g0 = g1 = -9.; ta = t; continue
                    tn = min(t + .6, t1); q = eye + tn * d; g = side * (lin_c(C, q[0], q[1], q[2]) - level); a = b = -1.
                    if g > 0: a, b = t, tn
                    elif g1 > g and g1 >= g0 and g1 > -.25 and g0 > -8:      # grazing: the ray may touch the surface between two samples
                        c = g0 - 2 * g1 + g; x = t + .6 * .5 * (g0 - g) / c if c < -1e-9 else t; q = eye + x * d
                        if side * (cub(C, q[0], q[1], q[2])[0] - level) > 0: a, b = ta, x
                    if b > 0:
                        for _ in range(9):
                            mid = .5 * (a + b); q = eye + mid * d
                            if side * (cub(C, q[0], q[1], q[2])[0] - level) > 0: b = mid
                            else: a = mid
                        t = b; kind = 1; break
                    ta = t; t = tn; g0 = g1; g1 = g
                    if tn >= t1: break
            if kind == 0: continue
            p = eye + t * d; f, gx, gy, gz = cub(C, p[0], p[1], p[2])
            if kind == 1:
                n = -side * np.array([gx, gy, gz]); n = n / (np.sqrt((n ** 2).sum()) + 1e-12)
            o[0] = kind; o[1:4] = n; o[4:7] = p; o[7] = f; o[10] = t
            # shadow: march towards the light inside the box, softened by how deep the ray cuts into the solid
            s = 1.; q0 = p + 1.5 * n; r0, r1, _ = clip(q0, light, lo, hi); x = .5
            while x < min(r1, 140.) and s > 0:
                q = q0 + x * light
                if empty(B, q[0], q[1], q[2], side * level): x += 5.; continue
                s = min(s, 1 - max(side * (lin_c(C, q[0], q[1], q[2]) - level), 0.) * 14 / (1 + .12 * x)); x += 1.6 + .02 * x
            o[8] = max(s, 0.)
            # openness: solid share met on the way out along the normal
            a = 0.; w = 0.
            for m in range(1, 7):
                e = 3.5 * m; q = p + e * n; inside = 1.
                for r in range(3):
                    if q[r] < lo[r] or q[r] > hi[r]: inside = 0.
                g = lin(S, q[0], q[1], q[2]); g = g if side > 0 else 1 - g; k = .8 ** m; a += k * g * inside; w += k
            o[9] = 1 - a / w
    return out


@nb.njit(fastmath=True, inline='always')
def lin_c(C, x, y, z):
    return cub(C, x, y, z)[0]


class Eye:
    """Camera: azimuth and height angle in degrees (negative looks up from below), distance and target in box units."""

    def __init__(self, az, el, dist, at, view=22., cx=0., cy=0.):
        a, e = np.radians([az, el]); f = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]); self.at = np.array(at, float); self.eye = self.at + dist * f
        self.ez = -f; self.ex = np.cross(self.ez, [0, 0, 1.]); self.ex /= np.linalg.norm(self.ex); self.ey = np.cross(self.ex, self.ez); self.fov = 2 * np.tan(np.radians(view) / 2); self.cx, self.cy = cx, cy

    def surface(self, C, S, nw, nh, lo, hi, level=0., side=1, light=(-.4, -.5, .75)):
        l = np.array(light, float); l /= np.linalg.norm(l)
        return surface(C, S, blocks(C, side), self.eye, self.ex, self.ey, self.ez, self.fov, nw, nh, np.array(lo, float), np.array(hi, float), level, side, l, self.cx, self.cy)

    def project(self, P):
        """Picture coordinates (0 to 1, from the left and from the bottom) for a square-pixel picture of aspect asp = width / height."""
        d = np.atleast_2d(P) - self.eye; w = d @ self.ez; return (d @ self.ex) / w / self.fov - 0, (d @ self.ey) / w / self.fov


def halve(a): return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, -1).mean((1, 3))
