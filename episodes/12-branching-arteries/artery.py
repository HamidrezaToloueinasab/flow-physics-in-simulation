"""The opened artery: the simulated junction cut in half along its middle plane, wall coloured by wall shear, red cells inside.

Shape, wall shear and the paths and speeds of the cells come from the simulation (branch.py). The thickness and layers of the
wall, the tissue texture, and the size, tilt and tumbling of the cells are drawn for illustration and are not to scale.
"""
from functools import lru_cache

import matplotlib.pyplot as plt
import numba as nb
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse
from scipy.ndimage import gaussian_filter, map_coordinates

import vessel3d as v3

SHEAR = ['#2b5fd0', '#3fa7d6', '#8fd6cf', '#f6e7c1', '#f7a64a', '#e4472f', '#a3123a']      # 1/3 to 3 times the parent's, log scale
W, H, HT = 616, 842, 11.3                 # picture of one vessel: pixels, and height in parent radii
SS, WALL = 4, .20                         # rays per pixel and direction; drawn wall thickness in parent radii
CLOCK, PERIOD = 2.0, 3.0                  # parent radii per second of video at the parent's mean speed; seconds between cells on one path


def fade(img, lo, hi):
    """Lets the cut ends run out softly: lo at the bottom, hi at the top, as shares of the height."""
    H = img.shape[0]; y = 1 - (np.arange(H) + .5) / H; img = img.copy()
    img[..., 3] *= (np.clip(y / lo, 0, 1) * np.clip((1 - y) / hi, 0, 1))[:, None]; return img


@nb.njit(fastmath=True, inline='always')
def body(F, R, x0, x, y, z, w, cut):
    f = v3.tri(F, R, x0, x, y, z); g = f - w
    return max(max(g, -f), -z) if cut else g


@nb.njit(parallel=True, fastmath=True)
def solid(F, D, R, x0, O_, ex, ey, ev, W, H, px, xmin, xmax, w, cut, li):
    """First hit on the vessel wall as a solid: kind (1 outside, 2 lumen, 3 cut face), normal in the view, shear, F, shadow, place."""
    out = np.zeros((H, W, 10), np.float32)
    for j in nb.prange(H):
        for i in range(W):
            u, v = (i + .5 - W / 2) * px, (H / 2 - j - .5) * px; o = O_ + u * ex + v * ey; t = -5.
            while t < 5.:
                x, y, z = o[0] + t * ev[0], o[1] + t * ev[1], o[2] + t * ev[2]
                if abs(z) > 1.38 or abs(y) > 4.05: t += .03; continue
                g = body(F, R, x0, x, y, z, w, cut)
                if g < .0015 and xmin < x < xmax:
                    f = v3.tri(F, R, x0, x, y, z); a, b, c = v3.grad(F, R, x0, x, y, z); k = 1; s = 0.
                    if cut and z < .008 and f > -.002 and f < w + .002: k = 3; a, b, c = 0., 0., -1.
                    elif cut and f < w * .5: k = 2; s = v3.shear(F, D, R, x0, x - f * a, y - f * b, z - f * c, a, b, c); a, b, c = -a, -b, -c
                    sh = 1.; q = .06
                    while q < 2.6:
                        X, Y, Z = x + q * li[0], y + q * li[1], z + q * li[2]
                        if abs(Z) > 1.38 or abs(Y) > 4.05: break
                        g = body(F, R, x0, X, Y, Z, w, cut); sh = min(sh, 7 * g / q)
                        if sh < 0: sh = 0.; break
                        q += max(g, .02)
                    n = (a, b, c); r = out[j, i]; r[0] = k
                    for m in range(3): r[1] += n[m] * ex[m]; r[2] += n[m] * ey[m]; r[3] -= n[m] * ev[m]
                    r[4] = s; r[5] = f; r[6] = sh; r[7] = x; r[8] = y; r[9] = z; break
                t += max(g * .7, .0015)
    return out


_n = {}


def noise(X, f, seed=0):
    if seed not in _n: _n[seed] = gaussian_filter(np.random.default_rng(seed).normal(size=(64, 64, 64)), 1.1, mode='wrap'); _n[seed] /= _n[seed].std()
    return map_coordinates(_n[seed], [X[..., k] * f for k in range(3)], order=1, mode='grid-wrap')


KEY = np.array([-.5, .5, .72]); KEY /= np.linalg.norm(KEY); HALF = KEY + [0, 0, 1]; HALF /= np.linalg.norm(HALF)
SH = LinearSegmentedColormap.from_list('s', SHEAR, 1024)
tone = lambda s, cm=SH: cm(np.clip(np.log(np.clip(s, .02, None)) / np.log(3) / 2 + .5, 0, 1))[..., :3]     # noqa: E731


def lit(cam): return KEY[0] * cam.ex + KEY[1] * cam.ey - KEY[2] * cam.ev


def hits(c, cam, w, cut): return solid(c.F, c.D, c.R, c.x0, cam.O, cam.ex, cam.ey, cam.ev, W * SS, H * SS, HT / (H * SS), -3.5, 9.5, w, cut, lit(cam))


def tissue_colour(X, deep=(.60, .14, .13), pale=(.90, .52, .45), veins=True):
    a = np.clip(.45 + .07 * noise(X * [.3, 1, 1], 3) + .11 * noise(X * [.10, 1, 1], 20, 1) + .05 * noise(X, 26, 6), 0, 1)[..., None]; c = np.array(deep) * (1 - a) + np.array(pale) * a
    if veins:
        n = noise(X + .25 * noise(X, 3, 3)[..., None], 2.6, 2); n2 = noise(X + .2 * noise(X, 4, 7)[..., None], 5, 8); v = np.clip(np.exp(-(n / .075) ** 2) * np.clip(.75 + .4 * noise(X, 2, 4), 0, 1) + .55 * np.exp(-(n2 / .06) ** 2) * np.clip(.3 + .5 * noise(X, 3, 9), 0, 1), 0, 1); c = c * (1 - .72 * v[..., None] * np.array([.55, 1, .85]))
    return c


def rgba(rgb, a, soft=True):
    img = np.dstack([np.clip(rgb, 0, 1) * a[..., None], a])
    while img.shape[0] > H: img = v3.halve(img)
    q = np.clip(img[..., 3:], 1e-6, 1); return np.clip(np.dstack([img[..., :3] / q, img[..., 3:]]), 0, 1)


def overlay(img, cam, draw):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100); fig.patch.set_alpha(0); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off'); ax.patch.set_alpha(0)
    ax.set_xlim(-HT * W / H / 2, HT * W / H / 2); ax.set_ylim(-HT / 2, HT / 2); draw(ax); fig.canvas.draw(); g = np.asarray(fig.canvas.buffer_rgba()).astype(float) / 255; plt.close(fig)
    a = g[..., 3:]; A = a + img[..., 3:] * (1 - a); return np.dstack([(g[..., :3] * a + img[..., :3] * img[..., 3:] * (1 - a)) / np.clip(A, 1e-6, 1), A])


def cut_base(c, cam):
    o = hits(c, cam, WALL, True); k, n, X = o[..., 0], o[..., 1:4], o[..., 7:10]; sh = (.62 + .38 * o[..., 6])[..., None]
    d = np.clip(n @ KEY, 0, 1)[..., None]; sp = (np.clip(n @ HALF, 0, 1) ** 45)[..., None]; rim = np.clip(1 - n[..., 2:3], 0, 1) ** 2.5
    outer = tissue_colour(X) * (.30 + .80 * d * sh) + .28 * sp * sh + np.array([.35, .08, .06]) * rim
    lumen = tone(o[..., 4]) * (.36 + .74 * d * sh) + .22 * sp * sh
    q = np.clip(o[..., 5] / WALL, 0, 1)[..., None]; fib = (.5 + .5 * np.sin(38 * q + 1.6 * noise(X, 6)[..., None])) * .10
    face = np.where(q < .10, [.98, .86, .74], np.where(q < .68, [.80, .27, .24], [.95, .74, .60])) * (1 - fib) * (.80 + .25 * sh)
    return rgba(np.where((k == 1)[..., None], outer, np.where((k == 2)[..., None], lumen, face)), (k > 0).astype(float))


def ramp(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)


def paths(c, n, core, seed):
    """Flow lines launched in proportion to the flow, each with the time along it and a random phase."""
    g = np.random.default_rng(seed); k = np.arange(n) + .5; u = k / n; rad = np.sqrt(1 - np.sqrt(1 - u * core)); ang = 2 * np.pi * (k * .754878 % 1); out = []   # evenly spread in radius, angle and launch time
    for l, ph in zip(c.lines(np.c_[rad * np.cos(ang), rad * np.sin(ang)], xs=-3.5, n=900), (k * .569840 % 1) * PERIOD):
        l = l[~np.isnan(l[:, 0])]; l = l[l[:, 0] < 9.6]
        if len(l) > 20: out.append((l[:, :3], np.r_[0, np.cumsum(.03 / (.5 * (l[1:, 3] + l[:-1, 3])))] / CLOCK, ph))
    return out, g


@lru_cache(None)
def opened_layers(r):
    c = v3.Case(r); cam = v3.Camera(20, 14); P, g = paths(c, 150, .82, 12); n = len(P); return cut_base(c, cam), cam, P, g.uniform(0, 360, n), g.uniform(0, 6.28, n), g.uniform(.5, 1.1, n) * g.choice([-1, 1], n)


def opened(r, t):
    base, cam, P, th, tilt, spin = opened_layers(r); cells = []
    for i, (l, tt, ph) in enumerate(P):
        for s in np.arange((t + ph) % PERIOD, tt[-1], PERIOD):
            X = np.array([np.interp(s, tt, l[:, k]) for k in range(3)]); a = ramp(X[2], -.26, -.08)                     # the half behind the cut fades in softly
            if a > .01: cells.append((X @ cam.ev, *cam.project(X), a, th[i] + 25 * spin[i] * s, .45 + .55 * abs(np.cos(tilt[i] + spin[i] * s))))
    cells.sort(key=lambda q: -q[0])

    def draw(ax):
        D = .30
        for z0, (_, x, y, a, th, s) in enumerate(cells):
            add = lambda *p, **k: ax.add_patch(Ellipse(*p, lw=0, zorder=2 + z0, **k))                                   # noqa: E731
            add((x + .03, y - .05), D, D * s, angle=th, fc='#000000', alpha=.24 * a)
            for z, col, d in ((1, '#7d0c13', 0), (.90, '#cf2a27', .008), (.76, '#dd3b33', .012), (.50, '#a5171b', .010), (.34, '#8a0f15', .008)): add((x - d, y + d), D * z, D * s * z, angle=th, fc=col, alpha=a)
            add((x - .065, y + .065 * s + .01), .07, .035, angle=35, fc='#ffb9a8', alpha=.75 * a)
    return fade(np.clip(overlay(base, cam, draw), 0, 1), .10, .08)
