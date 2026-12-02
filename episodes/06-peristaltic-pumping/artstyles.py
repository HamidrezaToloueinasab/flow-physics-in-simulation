"""
Artistic panel styles for the episode 06 renderer. Each panel is drawn as one RGB image composed in numpy
(dye, glow, walls), plus the dashed trapped-pocket outline and labels on top.

Styles
  marble       soft, continuous dye in a five-colour cycle (paper-marbling look); flat walls
  glow         dark panel, tracer trails that glow; colour = mean speed of that bit of fluid relative to the wave
               (deep blue: left behind, gold: rides with the wave, i.e. trapped)
  tissue       marbled dye inside shaded, fibred muscle-like walls
  streamlines  streamlines of the flow seen by an observer riding the wave, through-flow in navy, trapped loops in copper
"""
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.ndimage import gaussian_filter
from contourpy import contour_generator

MARBLE = ['#0b1f3a', '#2f6fae', '#f3e9dc', '#d9784a', '#7a2e3a']
STRIPES = 5                                            # stripes per wavelength
GLOW = LinearSegmentedColormap.from_list('glow', ['#2a4bb8', '#2f9be0', '#4fd1d9', '#f2b33d', '#e07a24'])
CREAM = np.array(to_rgb('#fbf7f1'))
NAVY_BG = np.array(to_rgb('#07111f'))


def _rgb(hexes):
    return np.array([to_rgb(c) for c in hexes])


class ArtPanel:
    def __init__(self, fig, rect, D, phi, style, fs=10, readout=True, ymax=2.25, ink='#0b1f3a', font=None, walls=None):
        self.D, self.phi, self.tr, self.style, self.ymax = D, phi, D.tr[phi], style, ymax
        self.walls = walls or {'glow': 'rim', 'tissue': 'tissue', 'streamlines': 'tissue'}.get(style, 'flat')
        self.ax = ax = fig.add_axes(rect)
        W = D.W
        fw, fh = fig.get_size_inches() * fig.dpi
        self.nx, self.ny = int(rect[2] * fw * 2), int(rect[3] * fh * 2)
        self.xc = (np.arange(self.nx) + 0.5) * W / self.nx
        self.yc = -ymax + (np.arange(self.ny) + 0.5) * 2 * ymax / self.ny
        self.im = ax.imshow(np.zeros((self.ny, self.nx, 3)), origin='lower', extent=[0, W, -ymax, ymax],
                            interpolation='antialiased', aspect='auto', zorder=1)
        ax.set_xlim(0, W); ax.set_ylim(-ymax, ymax); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        tr = self.tr
        if style in ('marble', 'tissue'):
            band = np.floor(tr['x0'] / (D.lam / STRIPES)).astype(int) % len(MARBLE)
            self.cols = _rgb(MARBLE)[band]
        elif style == 'glow':
            speed = (tr['X'][-1] - tr['X'][0]) / tr['t'][-1]                # mean speed, units of c
            self.cols = GLOW(np.clip(speed, 0, 1))[:, :3]
        dark = style == 'glow'
        self.lines = [ax.plot([], [], ls=(0, (2.5, 2)), color='white', lw=1.4 if dark else 1.7, alpha=0.9,
                              zorder=3)[0] for _ in range(16)]
        if style == 'streamlines':
            self._prepare_streamlines()
        tag = dict(boxstyle='round,pad=0.3,rounding_size=0.5', fc='white', ec='none', alpha=0.9)
        ax.text(0.012, 0.5, 'wave  ⟶', transform=ax.transAxes, ha='left', va='center', color=ink, fontsize=fs,
                fontfamily=font, bbox=tag, zorder=6)
        self.read = ax.text(0.988, 0.5, '', transform=ax.transAxes, ha='right', va='center', color=ink, fontsize=fs,
                            fontfamily=font, bbox=tag, zorder=6) if readout else None

    # ------------------------------------------------------------ layers
    def _splat(self, x, y, cols, w=None):
        ix = np.clip((np.mod(x, self.D.W) / self.D.W * self.nx).astype(int), 0, self.nx - 1)
        iy = np.clip(((y + self.ymax) / (2 * self.ymax) * self.ny).astype(int), 0, self.ny - 1)
        idx = iy * self.nx + ix
        n = self.nx * self.ny
        w = np.ones(len(x)) if w is None else w
        cnt = np.bincount(idx, w, n).reshape(self.ny, self.nx)
        rgb = np.stack([np.bincount(idx, w * cols[:, c], n).reshape(self.ny, self.nx) for c in range(3)], -1)
        return rgb, cnt

    def _marble(self, k):
        rgb, cnt = self._splat(self.tr['X'][k], self.tr['Y'][k], self.cols)
        s = 1.3
        rgb = np.stack([gaussian_filter(rgb[..., c], s) for c in range(3)], -1)
        cnt = gaussian_filter(cnt, s)
        col = rgb / np.maximum(cnt, 1e-9)[..., None]
        a = (1 - np.exp(-cnt * 3.0))[..., None]
        return a * col + (1 - a) * CREAM

    def _glow(self, k):
        """Every sixth tracer, with a fading trail drawn from the last 14 frames (two samples per frame)."""
        X, Y, sel = self.tr['X'], self.tr['Y'], slice(None, None, 12)
        cols = self.cols[sel]
        acc = 0
        for j in range(14):
            k1, k0 = max(k - j, 0), max(k - j - 1, 0)
            for f in (0.0, 0.5):
                x = (1 - f) * X[k1][sel] + f * X[k0][sel]
                y = (1 - f) * Y[k1][sel] + f * Y[k0][sel]
                rgb, _ = self._splat(x, y, cols, np.full(len(cols), 0.86 ** (j + f)))
                acc = acc + rgb
        core = 1 - np.exp(-0.9 * np.stack([gaussian_filter(acc[..., c], 0.6) for c in range(3)], -1))
        bloom = 1 - np.exp(-0.5 * np.stack([gaussian_filter(acc[..., c], 4.0) for c in range(3)], -1))
        return np.clip(NAVY_BG + core + 0.22 * bloom, 0, 1)

    def _walls(self, img, t):
        h = 1 + self.phi * np.sin(2 * np.pi * (self.xc - t) / self.D.lam)
        d = np.abs(self.yc)[:, None] - h[None, :]                         # depth into the wall
        wall = d > 0
        dd = np.clip(d, 0, None)
        if self.walls == 'rim':
            base = np.array(to_rgb('#0f1d33'))
            edge = np.exp(-dd / 0.05)[..., None] * np.array(to_rgb('#e8894f'))
            col = base + 1.0 * edge + 0.5 * np.exp(-dd / 0.012)[..., None] * np.array(to_rgb('#ffd9b0'))
        elif self.walls in ('tissue', 'muscle'):
            u = np.clip(d / 0.9, 0, 1)[..., None]
            if self.walls == 'tissue':
                light, deep, amp, sheen = np.array(to_rgb('#f4cbbf')), np.array(to_rgb('#9a4b45')), 0.075, 0.35
            else:
                light, deep, amp, sheen = np.array(to_rgb('#c85a4e')), np.array(to_rgb('#3d0f14')), 0.11, 0.22
            col = light * (1 - u) + deep * u
            xs = self.xc[None, :]
            fibre = amp * np.sin(2 * np.pi * (d / 0.13 + 0.18 * np.sin(2 * np.pi * (xs - t) / 3.3)))
            col = col * (1 + fibre[..., None])
            col = col + sheen * np.exp(-dd / 0.03)[..., None] * (1 - col)                # wet sheen at the lumen
            col = col * (1 - 0.45 * np.exp(-dd / 0.012)[..., None])                     # thin dark rim
            if self.style == 'glow':                                                      # soft shadow on the fluid
                img = img * (1 - 0.35 * np.exp(-np.clip(-d, 0, None) / 0.06))[..., None]
        else:
            col = np.broadcast_to(np.array(to_rgb('#e7b4a8')), img.shape)
            col = col * (1 - 0.35 * np.exp(-np.clip(d, 0, None) / 0.015)[..., None])
        return np.where(wall[..., None], np.clip(col, 0, 1), img)

    def _prepare_streamlines(self):
        d = self.D.field[self.phi]
        lam = float(d['lam'])
        xi = np.append(d['xi'], lam)                                  # close the period: no seam
        h = np.append(d['h'], d['h'][0])
        psi = np.vstack([d['psi'], d['psi'][:1]])
        y = d['eta'][None, :] * h[:, None]
        X = np.repeat(xi[:, None], len(d['eta']), 1)
        q = float(d['Qh'])
        through = np.linspace(min(q, 0), max(q, 0), 13)[1:-1]         # between the axis (psi = 0) and the wall (Qh)
        other = psi.max() if q < 0 else psi.min()
        loops = np.linspace(0, other, 7)[1:-1] if abs(other) > 1e-6 else np.array([])
        lv = np.concatenate([through, loops])
        gen = contour_generator(X, y, psi)
        segs, cols = [], []
        trapped = psi.max() > 1e-6 and psi.min() < 0 if self.D.tr[self.phi]['outline'] else False
        q = float(d['Qh'])
        for level in lv:
            group = gen.lines(level)
            closed = trapped and ((q < 0 and level > 0) or (q > 0 and level < 0))
            for s in group:
                if len(s) > 4:
                    segs.append(s); cols.append('#c2652c' if closed else '#1c3d6e')
        self.sl = (segs, cols)
        self.lc = LineCollection([], linewidths=1.1, zorder=2, alpha=0.95)
        self.ax.add_collection(self.lc)

    # ------------------------------------------------------------ frame
    def update(self, k):
        D, t = self.D, self.tr['t'][k]
        if self.style in ('marble', 'tissue'):
            img = self._marble(k)
        elif self.style == 'glow':
            img = self._glow(k)
        else:
            img = np.broadcast_to(CREAM, (self.ny, self.nx, 3)).copy()
            segs, cols = self.sl
            out, oc = [], []
            for s, c in zip(segs, cols):
                for shift in (-2 * D.lam, -D.lam, 0.0, D.lam):
                    for sgn in (1, -1):
                        out.append(np.column_stack([s[:, 0] + np.mod(t, D.lam) + shift, sgn * s[:, 1]])); oc.append(c)
            self.lc.set_segments(out); self.lc.set_color(oc)
        self.im.set_data(self._walls(img, t))
        i = 0
        if self.style != 'streamlines':
            for seg in self.tr['outline']:
                for shift in (-2 * D.lam, -D.lam, 0.0, D.lam):
                    for sgn in (1, -1):
                        if i < len(self.lines):
                            self.lines[i].set_data(seg[:, 0] + np.mod(t, D.lam) + shift, sgn * seg[:, 1])
                            i += 1
        for ln in self.lines[i:]:
            ln.set_data([], [])
        if self.read is not None:
            self.read.set_text(f'net flow {100 * self.tr["theta"]:.0f} %')
