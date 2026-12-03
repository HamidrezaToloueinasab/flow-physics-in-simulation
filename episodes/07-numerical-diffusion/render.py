"""
Render the 1080x1080 video, cover and layout options for episode 07 (numerical diffusion).

Each panel shows the slotted disk carried once around by one scheme, with the exact shape as a dashed outline and a
1D cut through the disk (across the slot) underneath: the scheme's profile against the exact one.
Colour: 0 to 1 on a sequential scale; values below 0 or above 1 (impossible for a concentration) in their own
colours, so overshoots stand out.

Usage:
  python render.py --data run_video --media ../media                     (video and cover)
  python render.py --data run_video --media ../media/options --layout six --palette dark --cover_only --cover_name A.png
"""
import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from scipy.ndimage import map_coordinates             # noqa: E402

for up in Path(__file__).resolve().parents:           # shared style: the repository root holds style/
    if (up / 'style' / 'brand.py').exists():
        sys.path.insert(0, str(up)); break
    if (up / 'github' / 'flow-physics-in-simulation' / 'style').exists():
        sys.path.insert(0, str(up / 'github' / 'flow-physics-in-simulation')); break
from style import brand                               # noqa: E402
from style.brand import INK, TEXT, MUTED, COPPER, FRAME, FONT, SIZE, AUTHOR, rich, spaced  # noqa: E402
from style.logo import draw_badge, draw_mark, logo_axes  # noqa: E402

BG = '#ffffff'
L = 0.06
TITLE = ('Why does your simulation ', 'smear sharp fronts?')
STEPS = 628
CROP = (8, 92)                                        # shown part of the 100 x 100 square

PALETTES = {
    'dark': dict(seq=['#0b1f3a', '#1f3f6e', '#b8613a', '#f0b25a', '#fff3d6'], under='#38bdf8', over='#ff2e88',
                 outline='white', cut='white', exact_line='#94a3b8', panel_bg='#0b1f3a'),
    'light': dict(seq=['#ffffff', '#cfe0f2', '#5b8fc7', '#1f4e8c', '#0b1f3a'], under='#10b981', over='#e11d48',
                  outline='#b87333', cut='#b87333', exact_line='#94a3b8', panel_bg='#ffffff'),
}

SCHEMES = {
    'exact': ('Exact', 'the shape only turns'),
    'upwind': ('Upwind', '1st order'),
    'lw': ('Lax–Wendroff', '2nd order, no limiter'),
    'tvd-minmod': ('Limiter: minmod', '2nd order, limited'),
    'tvd-vanleer': ('Limiter: van Leer', '2nd order, limited'),
    'tvd-superbee': ('Limiter: superbee', '2nd order, limited'),
    'weno5': ('WENO5', '5th order, weighted'),
}
LAYOUT_SCHEMES = {
    'six': ['exact', 'upwind', 'lw', 'tvd-vanleer', 'tvd-superbee', 'weno5'],
    'four': ['upwind', 'lw', 'tvd-vanleer', 'weno5'],
}


class Colour:
    """Value -> RGB: sequential 0..1; below 0 and above 1 blend towards their own colours over 0.25."""

    def __init__(self, pal):
        self.cmap = LinearSegmentedColormap.from_list('seq', pal['seq'])
        self.lo, self.hi = self.cmap(0.0)[:3], self.cmap(1.0)[:3]
        self.under, self.over = np.array(to_rgb(pal['under'])), np.array(to_rgb(pal['over']))

    def __call__(self, c):
        rgb = self.cmap(np.clip(c, 0, 1))[..., :3]
        a = np.clip(-c / 0.25, 0, 1)[..., None]                       # 0 at c = 0, full colour at c = -0.25
        b = np.clip((c - 1) / 0.25, 0, 1)[..., None]                  # 0 at c = 1, full colour at c = 1.25
        rgb = np.where((c < 0)[..., None], np.array(self.lo) * (1 - a) + self.under * a, rgb)
        rgb = np.where((c > 1)[..., None], np.array(self.hi) * (1 - b) + self.over * b, rgb)
        return rgb


class Data:
    def __init__(self, folder, names):
        self.c = {n: np.load(Path(folder) / f'disk_{n}.npz')['c'] for n in set(names) | {'exact'}}
        self.step = np.load(Path(folder) / 'disk_exact.npz')['step']
        self.n = len(self.step)


def disk_outline(theta):
    """Exact slotted-disk outline turned by theta about (50, 50)."""
    a0 = np.arctan2(-np.sqrt(15 ** 2 - 2.5 ** 2), 2.5)                               # right slot edge on the circle
    a1 = -np.pi - a0                                                                  # left slot edge on the circle
    ang = np.linspace(a0, a1 + 2 * np.pi, 240)                                        # counter-clockwise, over the top
    x = 50 + 15 * np.cos(ang); y = 75 + 15 * np.sin(ang)
    x = np.concatenate([x, [47.5, 47.5, 52.5, 52.5]])
    y = np.concatenate([y, [y[-1], 85, 85, y[0]]])
    ct, st = np.cos(theta), np.sin(theta)
    return 50 + ct * (x - 50) - st * (y - 50), 50 + st * (x - 50) + ct * (y - 50)


def cut_line(theta, half=21, n=400):
    """Line through the disk centre, across the slot, turned with the disk. Returns s, x(s), y(s)."""
    cx, cy = 50 - 25 * np.sin(theta), 50 + 25 * np.cos(theta)
    s = np.linspace(-half, half, n)
    return s, cx + s * np.cos(theta), cy + s * np.sin(theta)


def exact_cut(s):
    return ((np.abs(s) > 2.5) & (np.abs(s) <= 15)).astype(float)


WIN = (30.0, 70.0, 55.0, 95.0)                        # view window around the disk, in the starting frame


class Panel:
    """View that turns with the disk: the exact shape stays still, so every change is the scheme's error."""

    def __init__(self, fig, rect_img, rect_cut, D, name, pal, col, fs=10):
        self.D, self.name, self.pal, self.col = D, name, pal, col
        ax = self.ax = fig.add_axes(rect_img)
        ax.set_facecolor(pal['panel_bg'])
        npx = int(rect_img[2] * fig.get_size_inches()[0] * fig.dpi * 1.5)
        x0, x1, y0, y1 = WIN
        u = x0 + (np.arange(npx) + 0.5) * (x1 - x0) / npx
        v = y0 + (np.arange(npx) + 0.5) * (y1 - y0) / npx
        self.U, self.V = np.meshgrid(u, v)
        self.im = ax.imshow(np.zeros((npx, npx, 3)), origin='lower', extent=[x0, x1, y0, y1], interpolation='antialiased')
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(FRAME); sp.set_linewidth(0.8)
        ax.plot(*disk_outline(0.0), ls=(0, (2.5, 2)), color=pal['outline'], lw=1.1, alpha=0.85)
        s, xc, yc = cut_line(0.0)
        ax.plot(xc, yc, color=pal['cut'], lw=1.0, alpha=0.7)
        tag = dict(boxstyle='round,pad=0.25,rounding_size=0.4', fc='white', ec='none', alpha=0.88)
        self.rng = ax.text(0.97, 0.04, '', transform=ax.transAxes, ha='right', va='bottom', fontsize=fs - 0.5,
                           color=INK, fontfamily=FONT['sans_med'], bbox=tag) if name != 'exact' else None
        cx = self.cx = fig.add_axes(rect_cut)
        cx.set_xlim(-21, 21); cx.set_ylim(-0.5, 1.5)
        cx.axhspan(1, 1.5, color=pal['over'], alpha=0.10, lw=0)
        cx.axhspan(-0.5, 0, color=pal['under'], alpha=0.10, lw=0)
        for v in (0, 1):
            cx.axhline(v, color=FRAME, lw=0.8)
        s = np.linspace(-21, 21, 2001)
        cx.plot(s, exact_cut(s), ls=(0, (3, 2)), color=pal['exact_line'] if pal is PALETTES['dark'] else MUTED, lw=1.2)
        self.prof, = cx.plot([], [], color=INK, lw=1.6)
        self.fills = []
        cx.set_xticks([]); cx.set_yticks([0, 1]); cx.tick_params(labelsize=fs - 1, colors=MUTED, length=0, pad=2)
        for sp in cx.spines.values():
            sp.set_visible(False)

    def update(self, k):
        theta = 2 * np.pi * self.D.step[k] / STEPS
        c = self.D.c[self.name][k]
        ct, st = np.cos(theta), np.sin(theta)
        X = 50 + ct * (self.U - 50) - st * (self.V - 50)            # where each view pixel is now
        Y = 50 + st * (self.U - 50) + ct * (self.V - 50)
        self.im.set_data(self.col(map_coordinates(c, [Y - 0.5, X - 0.5], order=1, mode='nearest')))
        s, x, y = cut_line(theta)
        prof = map_coordinates(c, [y - 0.5, x - 0.5], order=1, mode='nearest')
        self.prof.set_data(s, prof)
        for f in self.fills:
            f.remove()
        self.fills = [self.cx.fill_between(s, 1, np.maximum(prof, 1), color=self.pal['over'], lw=0, alpha=0.9),
                      self.cx.fill_between(s, 0, np.minimum(prof, 0), color=self.pal['under'], lw=0, alpha=0.9)]
        if self.rng is not None:
            self.rng.set_text(f'min {c.min():+.2f}   max {c.max():.2f}'.replace('+0.00', '0.00').replace('-0.00', '0.00'))


def header(fig, sub):
    fig.text(L, 0.940, spaced('FLOW PHYSICS IN SIMULATION') + '   ·   ' + spaced('Nº 07'), color=COPPER,
             fontsize=12.5, fontfamily=FONT['sans_semi'])
    rich(fig, L, 0.872, [(TITLE[0], FONT['display'], SIZE['title'], INK),
                         (TITLE[1], FONT['display_it'], SIZE['title'], COPPER)])
    fig.text(L, 0.832, sub, color=MUTED, fontsize=SIZE['sub'], fontfamily=FONT['serif_it'])
    bw = 0.072; bh = bw * 1.48 / 1.96
    draw_badge(logo_axes(fig, [1 - L - bw, 0.958 - bh, bw, bh], kind='badge'), lw=0.55)


def footer(fig):
    fig.add_artist(plt.Line2D([L, 1 - L], [0.042, 0.042], color=FRAME, lw=1))
    mh = 0.024; mw = mh * 1.66 / 1.18
    draw_mark(logo_axes(fig, [L, 0.010, mw, mh], kind='mark'), lw=0.45)
    fig.text(L + mw + 0.010, 0.016, AUTHOR, color=INK, fontsize=13, fontfamily=FONT['sans_semi'])
    fig.text(1 - L, 0.016, '2D finite-volume advection, Python', color=MUTED, fontsize=12, ha='right',
             fontfamily=FONT['sans'])


def key(fig, x, y, pal, col, outline_sample=True):
    """Colour bar from -0.3 to 1.3 with the impossible ranges marked, plus line samples."""
    w, hb = 0.36, 0.016
    fig.text(x, y + hb + 0.012, 'Concentration (starts at 0 outside the disk and 1 inside)', fontsize=10.5,
             color=INK, fontfamily=FONT['sans_med'], va='bottom')
    cax = fig.add_axes([x, y, w, hb])
    v = np.linspace(-0.3, 1.3, 400)
    cax.imshow(col(v)[None], aspect='auto', extent=[-0.3, 1.3, 0, 1])
    cax.set_yticks([]); cax.set_xticks([0, 1]); cax.set_xticklabels(['0', '1'])
    cax.tick_params(labelsize=9.5, colors=TEXT, length=3, color=FRAME)
    for sp in cax.spines.values():
        sp.set_visible(False)
    fig.text(x, y - 0.034, 'below 0: impossible', fontsize=9.5, color=MUTED, va='center')
    fig.text(x + w, y - 0.034, 'above 1: impossible', fontsize=9.5, color=MUTED, va='center', ha='right')
    kx = x + w + 0.05
    sx = fig.add_axes([kx, y + 0.012, 0.05, 0.02]); sx.set_axis_off(); sx.set_xlim(0, 1); sx.set_ylim(0, 1)
    sx.add_patch(plt.Rectangle((0, 0), 1, 1, color=pal['panel_bg'], ec=FRAME, lw=0.6))
    sx.plot([0.1, 0.9], [0.5, 0.5], ls=(0, (2.5, 2)), color=pal['outline'], lw=1.4)
    fig.text(kx + 0.06, y + 0.022, 'exact shape', fontsize=10, color=TEXT, va='center')
    sx2 = fig.add_axes([kx, y - 0.026, 0.05, 0.02]); sx2.set_axis_off(); sx2.set_xlim(0, 1); sx2.set_ylim(0, 1)
    sx2.add_patch(plt.Rectangle((0, 0), 1, 1, color=pal['panel_bg'], ec=FRAME, lw=0.6))
    sx2.plot([0.1, 0.9], [0.5, 0.5], color=pal['cut'], lw=1.2)
    fig.text(kx + 0.06, y - 0.016, 'where the cut is taken', fontsize=10, color=TEXT, va='center')
    lx = kx + 0.24
    l3 = fig.add_axes([lx, y + 0.012, 0.05, 0.02]); l3.set_axis_off(); l3.set_xlim(0, 1); l3.set_ylim(0, 1)
    l3.plot([0.05, 0.95], [0.5, 0.5], ls=(0, (3, 2)), color=MUTED, lw=1.3)
    fig.text(lx + 0.06, y + 0.022, 'exact cut', fontsize=10, color=TEXT, va='center')
    l4 = fig.add_axes([lx, y - 0.026, 0.05, 0.02]); l4.set_axis_off(); l4.set_xlim(0, 1); l4.set_ylim(0, 1)
    l4.plot([0.05, 0.95], [0.5, 0.5], color=INK, lw=1.6)
    fig.text(lx + 0.06, y - 0.016, 'scheme', fontsize=10, color=TEXT, va='center')


class Dial:
    """Small map of the whole square: the disk's circular path and where the disk is now."""

    def __init__(self, fig, rect, pal):
        ax = fig.add_axes(rect)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect('equal'); ax.set_axis_off()
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(50 + 25 * np.cos(t), 50 + 25 * np.sin(t), color=FRAME, lw=1.2)
        ax.plot([50], [50], '+', color=MUTED, ms=5)
        self.arc, = ax.plot([], [], color=COPPER, lw=2.2)
        self.dot, = ax.plot([], [], 'o', ms=6, color=COPPER, mec='white', mew=1)

    def update(self, theta):
        t = np.linspace(np.pi / 2, np.pi / 2 + theta, 100)
        self.arc.set_data(50 + 25 * np.cos(t), 50 + 25 * np.sin(t))
        self.dot.set_data([50 + 25 * np.cos(np.pi / 2 + theta)], [50 + 25 * np.sin(np.pi / 2 + theta)])


def build(fig, D, layout, pal):
    col = Colour(pal)
    names = LAYOUT_SCHEMES[layout]
    header(fig, 'A slotted disk carried once around. The view turns with it, so the exact shape stays still.')
    top = 0.772                                                       # title baseline of the first row
    panels = []
    if layout == 'six':
        ncol, w, hc, tg, cg, rg = 3, 0.225, 0.055, 0.024, 0.006, 0.030
        gx = (1 - 2 * L - ncol * w) / (ncol - 1)
        for k, nm in enumerate(names):
            r, ci = divmod(k, ncol)
            x = L + ci * (w + gx)
            yt = top - r * (tg + w + cg + hc + rg)
            y_img = yt - 0.008 - w
            panel_title(fig, x, yt, nm, 13, 10)
            panels.append(Panel(fig, [x, y_img, w, w], [x, y_img - cg - hc, w, hc], D, nm, pal, col))
    else:                                                             # 2 x 2, cut beside each image
        w, wc, hc, rg = 0.285, 0.135, 0.13, 0.034
        gx = 1 - 2 * L - 2 * (w + 0.012 + wc)
        for k, nm in enumerate(names):
            r, ci = divmod(k, 2)
            x = L + ci * (w + 0.012 + wc + gx)
            yt = top - r * (0.024 + w + rg)
            y_img = yt - 0.008 - w
            panel_title(fig, x, yt, nm, 14.5, 11)
            panels.append(Panel(fig, [x, y_img, w, w], [x + w + 0.012, y_img + (w - hc) / 2, wc, hc], D, nm, pal, col))
    dial = Dial(fig, [1 - L - 0.052, 0.786, 0.052, 0.052], pal)
    t_txt = fig.text(1 - L - 0.058, 0.806, '', fontsize=12, color=INK, ha='right', va='center',
                     fontfamily=FONT['sans_semi'])
    key(fig, L, 0.082, pal, col)
    footer(fig)

    def upd(k):
        for p in panels:
            p.update(k)
        frac = D.step[k] / STEPS
        dial.update(2 * np.pi * frac)
        t_txt.set_text(f'Turn {frac:.2f}')
    return upd, names


def panel_title(fig, x, y, nm, size, dsize):
    title, desc = SCHEMES[nm]
    tw = rich(fig, x, y, [(title, FONT['sans_semi'], size, INK)])
    fig.text(x + tw + 0.008, y, desc, fontsize=dsize, color=MUTED, va='baseline')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='run_video')
    ap.add_argument('--media', required=True)
    ap.add_argument('--layout', default='six', choices=sorted(LAYOUT_SCHEMES))
    ap.add_argument('--palette', default='dark', choices=sorted(PALETTES))
    ap.add_argument('--cover_only', action='store_true')
    ap.add_argument('--cover_t', type=float, default=1.0, help='in turns')
    ap.add_argument('--cover_name', default='cover.png')
    ap.add_argument('--video_name', default='numerical_diffusion.mp4')
    ap.add_argument('--every', type=int, default=1)
    a = ap.parse_args()
    media = Path(a.media); media.mkdir(parents=True, exist_ok=True)
    brand.apply()
    D = Data(a.data, LAYOUT_SCHEMES[a.layout])
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor=BG)
    upd, _ = build(fig, D, a.layout, PALETTES[a.palette])
    if not a.cover_only:
        w = imageio.get_writer(media / a.video_name, fps=30 / a.every, codec='libx264', quality=8,
                               pixelformat='yuv420p', macro_block_size=8)
        seq = [0] * 30 + list(range(D.n)) + [D.n - 1] * 75
        for k in seq[::a.every]:
            upd(k)
            fig.canvas.draw()
            w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        w.close()
    kc = int(np.argmin(np.abs(D.step / STEPS - a.cover_t)))
    upd(kc)
    fig.savefig(media / a.cover_name, dpi=100, facecolor=BG)
    plt.close(fig)


if __name__ == '__main__':
    main()
