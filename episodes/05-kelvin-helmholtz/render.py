"""
Render the 1080x1080 video, cover and layout options for episode 05 (Kelvin-Helmholtz waves).

--data must hold movie_J0.npz, movie_J0.15.npz, movie_J0.3.npz and theory_curve.json.

Usage:
  python render.py --data run_fine160 --media media --layout side             (final video and cover, t = 160)
  python render.py --data run_b --media options --layout bars --cover_only --cover_t 70 --cover_name A.png
"""
import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle              # noqa: E402
import matplotlib.patheffects as pe                   # noqa: E402

for up in Path(__file__).resolve().parents:           # shared style: the repository root holds style/
    if (up / 'style' / 'brand.py').exists():
        sys.path.insert(0, str(up)); break
    if (up / 'github' / 'flow-physics-in-simulation' / 'style').exists():
        sys.path.insert(0, str(up / 'github' / 'flow-physics-in-simulation')); break
from style import brand                              # noqa: E402
from style.brand import INK, TEXT, MUTED, COPPER, FRAME, FONT, SIZE, AUTHOR, rich, spaced  # noqa: E402
from style.logo import draw_badge, draw_mark, logo_axes  # noqa: E402

BG = '#ffffff'
CASES = [  # J in file names, label, description, line colour
    ('0', '0', 'no layering*', COPPER),
    ('0.15', '0.15', 'weak layering', '#2f6fae'),
    ('0.3', '0.30', 'strong layering', INK),
]
CMAPS = {  # heavy (buoyancy -1) first, light (+1) last
    'brand': ['#0b1f3a', '#2f5f96', '#c9d6e6', '#f7f3ee', '#ecc9a2', '#b87333', '#6e3a12'],
    'dusk': ['#0b1f3a', '#2a2a5e', '#5b2c6f', '#9c3d6e', '#d9604f', '#f29a4a', '#fbd38a', '#fff4d6'],
    'glow': ['#06132a', '#0b3b66', '#1f7a9c', '#9fe0e6', '#fffbea', '#f6c26b', '#d9782f', '#8a3b12', '#4a1d08'],
    'cloud': ['#f8fafc', '#e2e8f0', '#b9cde3', '#6fa3d6', '#2f73b8', '#174a8b', '#0b2a5c'],
}
CMAP = LinearSegmentedColormap.from_list('brand', CMAPS['brand'], N=512)


def set_cmap(name):
    global CMAP
    CMAP = LinearSegmentedColormap.from_list(name, CMAPS[name], N=512)


L = 0.06
TITLE = ('Why do clouds roll ', 'into waves?')
SUB = 'Same wind shear, same small disturbance, three strengths of layering'
NOTE = ('Heavy = denser air (for example colder); light = less dense air (for example warmer).\n'
        'Ri: starting Richardson number at the centre of the shear layer.\n'
        '* At Ri = 0 the colour is a passive dye: it shows the mixing but has no weight.')
HALO = [pe.withStroke(linewidth=3, foreground='#0b1f3a')]
Y_LIM = (3e-5, 0.6)
ANCHOR = {'0': 10.0, '0.15': 20.0}           # theory curves are drawn through the simulation at these times
T_THEORY = {'0': (10.0, 28.0), '0.15': (20.0, 48.0)}


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, data):
        self.t, self.th, self.amp = None, {}, {}
        for key, *_ in CASES:
            d = np.load(data / f'movie_J{key}.npz')
            self.t, self.x, self.z = d['times'], d['x'], d['z']
            self.th[key], self.amp[key] = d['theta'], d['amplitude'][:, 1]
        self.Lx = 2 * np.pi / 0.25
        c = json.loads((data / 'theory_curve.json').read_text())
        self.theory = {}
        for key, t0 in ANCHOR.items():
            tt = np.linspace(0, 80, 801)
            g = np.interp(tt, c['t'], c[key])
            lnA = np.concatenate([[0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(tt))])
            a0 = np.interp(t0, self.t, np.log(self.amp[key]))
            lo, hi = T_THEORY[key]
            s = (tt >= lo) & (tt <= hi)
            self.theory[key] = (tt[s], np.exp(lnA[s] - np.interp(t0, tt, lnA) + a0))


# ---------------------------------------------------------------- drawing helpers
def header(fig):
    fig.text(L, 0.940, spaced('FLOW PHYSICS IN SIMULATION') + '   ·   ' + spaced('Nº 05'), color=COPPER,
             fontsize=12.5, fontfamily=FONT['sans_semi'])
    rich(fig, L, 0.872, [(TITLE[0], FONT['display'], SIZE['title'], INK),
                         (TITLE[1], FONT['display_it'], SIZE['title'], COPPER)])
    fig.text(L, 0.832, SUB, color=MUTED, fontsize=SIZE['sub'], fontfamily=FONT['serif_it'])
    bw = 0.072; bh = bw * 1.48 / 1.96
    draw_badge(logo_axes(fig, [1 - L - bw, 0.958 - bh, bw, bh], kind='badge'), lw=0.55)


def footer(fig):
    fig.add_artist(plt.Line2D([L, 1 - L], [0.042, 0.042], color=FRAME, lw=1))
    mh = 0.024; mw = mh * 1.66 / 1.18
    draw_mark(logo_axes(fig, [L, 0.010, mw, mh], kind='mark'), lw=0.45)
    fig.text(L + mw + 0.010, 0.016, AUTHOR, color=INK, fontsize=13, fontfamily=FONT['sans_semi'])
    fig.text(1 - L, 0.016, '2D spectral simulation in Python', color=MUTED, fontsize=12, ha='right',
             fontfamily=FONT['sans'])


class Panel:
    """One buoyancy field; view cropped to |z| <= zmax."""

    def __init__(self, fig, rect, D, zmax, wind=True, fs=11):
        self.ax = fig.add_axes(rect)
        self.im = self.ax.imshow(np.zeros((4, 4)), origin='lower', cmap=CMAP, vmin=-1, vmax=1, aspect='auto',
                                 extent=[0, D.Lx, D.z[0], D.z[-1]], interpolation='antialiased')
        self.ax.set_xlim(0, D.Lx); self.ax.set_ylim(-zmax, zmax)
        self.ax.set_xticks([]); self.ax.set_yticks([])
        for s in self.ax.spines.values():
            s.set_color(INK); s.set_linewidth(1.0)
        if wind:
            # labelled arrows on a light tag, readable over any colour the flow brings past
            tag = dict(boxstyle='round,pad=0.35,rounding_size=0.6', fc='white', ec='none', alpha=0.88)
            for x, y, txt, ha in ((0.025, 0.89, 'wind  ⟶', 'left'), (0.975, 0.11, '⟵  wind', 'right')):
                self.ax.text(x, y, txt, transform=self.ax.transAxes, ha=ha, va='center', color=INK, fontsize=fs,
                             fontfamily=FONT['sans_semi'], bbox=tag, zorder=5)

    def update(self, theta):
        self.im.set_data(theta.astype(np.float32))


def panel_title(fig, x, y, lab, desc, size=17, dsize=12, inline=True, color=INK):
    w = rich(fig, x, y, [('Ri', FONT['display_it'], size, color), (f' = {lab}', FONT['display'], size, color)])
    if inline:
        fig.text(x + w + 0.012, y, desc, fontsize=dsize, color=TEXT, va='baseline')
    else:
        fig.text(x, y - 0.022, desc, fontsize=dsize, color=TEXT, va='baseline')


def colour_key(fig, x, y, w=0.20):
    fig.text(x, y + 0.007, 'Air', fontsize=11.5, color=INK, va='center', fontfamily=FONT['sans_med'])
    cax = fig.add_axes([x + 0.034, y, w, 0.014])
    cax.imshow(np.linspace(-1, 1, 256)[None, :], cmap=CMAP, aspect='auto')
    cax.set_xticks([]); cax.set_yticks([])
    for s in cax.spines.values():
        s.set_visible(False)
    fig.text(x + 0.034, y - 0.016, 'heavier', fontsize=10, color=TEXT, va='center')
    fig.text(x + 0.034 + w, y - 0.016, 'lighter', fontsize=10, color=TEXT, va='center', ha='right')


def strength_chart(fig, rect, D, fs=11, label_x=None, legend=True, right_room=14, legend_loc='upper left'):
    t_end = float(round(D.t[-1]))
    right_room *= t_end / 80                     # room for the end labels, in proportion to the time axis
    label_x = t_end + 0.14 * right_room if label_x is None else label_x   # clear of the end dots
    cx = fig.add_axes(rect)
    cx.set_yscale('log'); cx.set_xlim(0, t_end + right_room); cx.set_ylim(*Y_LIM)
    cx.set_xticks(np.arange(0, t_end + 1, 20 if t_end <= 100 else 40))
    cx.set_yticks([1e-4, 1e-3, 1e-2, 1e-1]); cx.set_yticklabels(['0.0001', '0.001', '0.01', '0.1'])
    cx.minorticks_off(); cx.tick_params(labelsize=fs, colors=TEXT, length=0)
    cx.set_xlabel('Time, h/U₀', fontsize=fs, color=MUTED)
    cx.set_ylabel('rms velocity of the two-billow wave, U₀', fontsize=fs, color=MUTED)
    for sp in ('top', 'right'):
        cx.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        cx.spines[sp].set_color(FRAME)
    cx.grid(alpha=0.25)
    lines, dots = {}, {}
    for key, lab, desc, col in CASES:
        if key in D.theory:
            cx.plot(*D.theory[key], ls=(0, (3, 2.2)), color='#111827', lw=1.5, zorder=3.6)
        lines[key], = cx.plot([], [], color=col, lw=3.2, zorder=3)
        dots[key], = cx.plot([], [], 'o', color=col, ms=8, mec='white', mew=1.5, zorder=4)
        cx.plot([label_x, label_x + 2.6 * right_room / 14], [D.amp[key][-1]] * 2, color=col, lw=3.2, solid_capstyle='round')
        cx.text(label_x + 3.4 * right_room / 14, D.amp[key][-1], f'Ri = {lab}', color=INK, fontsize=fs, va='center',
                fontfamily=FONT['sans_med'])
    if legend:
        cx.plot([], [], color='#111827', lw=1.5, ls=(0, (3, 2.2)), label='Growth rate from linear theory')
        cx.plot([], [], color=MUTED, lw=3.2, label='Simulation')
        cx.legend(frameon=False, fontsize=fs - 1, loc=legend_loc, labelcolor=TEXT, handlelength=2.4)
    return lines, dots


def time_text(fig, x, y, size=12.5):
    return fig.text(x, y, '', fontsize=size, color=INK, ha='right', va='baseline', fontfamily=FONT['sans_semi'])


# ---------------------------------------------------------------- layouts: each returns (panels, updater)
def build_bars(fig, D):
    """Option A: three stacked panels with a live strength bar beside each."""
    header(fig)
    zmax, w = 5.3, 0.46
    h = 2 * zmax / D.Lx * w
    ys = [0.587 - k * (h + 0.030) for k in range(3)]
    xb = L + w + 0.045
    wb = 1 - L - xb
    panels, bars, vals = [], [], []
    lo, hi = np.log10(Y_LIM[0]), np.log10(0.2)
    t_txt = time_text(fig, L + w, 0.587 + h + 0.010)
    for k, (key, lab, desc, col) in enumerate(CASES):
        y = ys[k]
        panels.append(Panel(fig, [L, y, w, h], D, zmax))
        panel_title(fig, xb, y + h - 0.030, lab, desc, size=21, dsize=13)
        fig.text(xb, y + h * 0.40, 'rms velocity of the two-billow wave, U₀', fontsize=10.5, color=MUTED)
        ax = fig.add_axes([xb, y + h * 0.24, wb, 0.020]); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.add_patch(Rectangle((0, 0), 1, 1, fc='#eef1f5', ec='none'))
        bars.append(ax.add_patch(Rectangle((0, 0), 0.0, 1, fc=col, ec='none')))
        vals.append(fig.text(xb + wb, y + h * 0.40, '', fontsize=12, color=INK, ha='right', fontfamily=FONT['sans_semi']))
        for d, lb in ((-4, '0.0001'), (-3, '0.001'), (-2, '0.01'), (-1, '0.1')):
            fig.text(xb + wb * (d - lo) / (hi - lo), y + h * 0.24 - 0.018, lb, fontsize=8.5, color=MUTED, ha='center')
    colour_key(fig, L, 0.078)
    fig.text(L + 0.265, 0.077, NOTE, fontsize=10, color=TEXT, va='center', linespacing=1.5)
    footer(fig)

    def upd(k):
        for i, (key, *_rest) in enumerate(CASES):
            a = D.amp[key][k]
            bars[i].set_width(float(np.clip((np.log10(a) - lo) / (hi - lo), 0, 1)))
            vals[i].set_text(np.format_float_positional(a, precision=2, fractional=False))
        t_txt.set_text(f'Time: {D.t[k]:.0f} h/U₀')
    return panels, upd


def build_chart(fig, D):
    """Option B: three panels in a row, strength against time underneath."""
    header(fig)
    zmax = 9.2
    gap = 0.025
    w = (1 - 2 * L - 2 * gap) / 3
    h = 2 * zmax / D.Lx * w
    y = 0.540
    panels = []
    for k, (key, lab, desc, col) in enumerate(CASES):
        x = L + k * (w + gap)
        panel_title(fig, x, y + h + 0.016, lab, desc, size=17, dsize=11.5)
        panels.append(Panel(fig, [x, y, w, h], D, zmax, fs=10))
    colour_key(fig, L, 0.500)
    fig.text(L + 0.265, 0.501, NOTE, fontsize=10.5, color=TEXT, va='center', linespacing=1.5)
    fig.text(L, 0.435, 'Billow strength over time (log scale)', fontsize=13, color=INK, fontfamily=FONT['sans_semi'])
    t_txt = time_text(fig, 1 - L, 0.435)
    lines, dots = strength_chart(fig, [L + 0.062, 0.112, 1 - 2 * L - 0.062, 0.300], D)
    footer(fig)

    def upd(k):
        for key, *_rest in CASES:
            lines[key].set_data(D.t[:k + 1], D.amp[key][:k + 1])
            dots[key].set_data([D.t[k]], [D.amp[key][k]])
        t_txt.set_text(f'Time: {D.t[k]:.0f} h/U₀')
    return panels, upd


def build_hero(fig, D):
    """Option C: one large Ri = 0 panel, the two layered cases underneath."""
    header(fig)
    zb, w = 6.4, 1 - 2 * L
    hb = 2 * zb / D.Lx * w
    yb = 0.320
    panels = [None] * 3
    key, lab, desc, col = CASES[0]
    panels[0] = Panel(fig, [L, yb, w, hb], D, zb, fs=12)
    panel_title(fig, L, yb + hb + 0.012, lab, desc, size=20, dsize=13)
    t_txt = time_text(fig, 1 - L, yb + hb + 0.012)
    gap = 0.03
    ws = (w - gap) / 2
    zs = 4.2
    hs = 2 * zs / D.Lx * ws
    for j, i in enumerate((1, 2)):
        key, lab, desc, col = CASES[i]
        x = L + j * (ws + gap)
        panels[i] = Panel(fig, [x, 0.115, ws, hs], D, zs, fs=9, wind=False)
        panel_title(fig, x, 0.115 + hs + 0.010, lab, desc, size=16, dsize=12)
    colour_key(fig, L, 0.078)
    fig.text(L + 0.265, 0.077, NOTE, fontsize=10, color=TEXT, va='center', linespacing=1.5)
    footer(fig)

    def upd(k):
        t_txt.set_text(f'Time: {D.t[k]:.0f} h/U₀')
    return panels, upd


def build_side(fig, D):
    """Option D: three panels stacked on the left, a tall strength chart on the right."""
    header(fig)
    zmax, w = 5.3, 0.42
    h = 2 * zmax / D.Lx * w
    ys = [0.595 - k * (h + 0.050) for k in range(3)]
    panels = []
    for k, (key, lab, desc, col) in enumerate(CASES):
        panels.append(Panel(fig, [L, ys[k], w, h], D, zmax, fs=10))
        panel_title(fig, L, ys[k] + h + 0.010, lab, desc, size=15, dsize=11)
    x0 = L + w + 0.085
    fig.text(x0 - 0.062, 0.782, 'Billow strength over time (log scale)', fontsize=12, color=INK,
             fontfamily=FONT['sans_semi'])
    t_txt = time_text(fig, 1 - L, 0.782, size=12)
    lines, dots = strength_chart(fig, [x0, 0.185, 1 - L - x0, 0.575], D, fs=10, right_room=24)
    colour_key(fig, L, 0.078)
    fig.text(L + 0.265, 0.077, NOTE, fontsize=10, color=TEXT, va='center', linespacing=1.5)
    footer(fig)

    def upd(k):
        for key, *_rest in CASES:
            lines[key].set_data(D.t[:k + 1], D.amp[key][:k + 1])
            dots[key].set_data([D.t[k]], [D.amp[key][k]])
        t_txt.set_text(f'Time: {D.t[k]:.0f} h/U₀')
    return panels, upd


LAYOUTS = dict(bars=build_bars, chart=build_chart, hero=build_hero, side=build_side)


# ---------------------------------------------------------------- output
def set_frame(D, panels, upd, k):
    for p, (key, *_rest) in zip(panels, CASES):
        p.update(D.th[key][k])
    upd(k)


def sequence(D, fps=30, hold_s=2.0):
    """One stored frame (0.25 h/U0) per video frame, then a hold on the last one."""
    return list(range(len(D.t))) + [len(D.t) - 1] * int(round(hold_s * fps))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='run_fine160')
    ap.add_argument('--media', required=True)
    ap.add_argument('--layout', default='chart', choices=sorted(LAYOUTS))
    ap.add_argument('--cover_only', action='store_true')
    ap.add_argument('--cover_t', type=float, default=160.0)
    ap.add_argument('--cover_name', default='cover.png')
    ap.add_argument('--video_name', default='kelvin_helmholtz.mp4')
    ap.add_argument('--cmap', default='dusk', choices=sorted(CMAPS))
    ap.add_argument('--every', type=int, default=1, help='use every n-th stored frame (quick previews)')
    a = ap.parse_args()
    data, media = Path(a.data), Path(a.media)
    media.mkdir(parents=True, exist_ok=True)
    brand.apply()
    set_cmap(a.cmap)
    D = Data(data)
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor=BG)
    panels, upd = LAYOUTS[a.layout](fig, D)
    kc = int(np.argmin(np.abs(D.t - a.cover_t)))
    if not a.cover_only:
        w = imageio.get_writer(media / a.video_name, fps=30 / a.every, codec='libx264', quality=8,
                               pixelformat='yuv420p', macro_block_size=8)
        for k in sequence(D, fps=30)[::a.every]:
            set_frame(D, panels, upd, k)
            fig.canvas.draw()
            w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        w.close()
    set_frame(D, panels, upd, kc)
    fig.savefig(media / a.cover_name, dpi=100, facecolor=BG)
    plt.close(fig)


if __name__ == '__main__':
    main()
