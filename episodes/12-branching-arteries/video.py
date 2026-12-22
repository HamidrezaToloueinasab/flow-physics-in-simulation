"""Video and cover of episode 12. The last frame is the cover.

  python video.py --data run --out media                 # video.mp4 and cover.png
  python video.py --data run --out media --only cover    # cover.png
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--data', default='run'); ap.add_argument('--out', default='media'); ap.add_argument('--only', choices=('video', 'cover'))
ap.add_argument('--workers', type=int, default=max((os.cpu_count() or 2) * 3 // 4, 1))
if __name__ == '__main__':
    a = ap.parse_args(); os.environ['RUN_DIR'] = a.data; os.environ.setdefault('OMP_NUM_THREADS', '1')      # before numba and the drawing modules load
    if a.only != 'cover': os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import imageio.v2 as imageio                         # noqa: E402
import matplotlib                                    # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import vessel3d as v3                                # noqa: E402
from artery import SHEAR, opened, ramp               # noqa: E402
from style import brand                              # noqa: E402
from style.brand import AUTHOR, COPPER, FONT, SIZE, rich, spaced  # noqa: E402
from style.logo import draw_badge, draw_mark, logo_axes  # noqa: E402

FPS, SEC = 30, 14.0
brand.apply(); plt.rcParams.update({'mathtext.fontset': 'cm'})
_FB = FONT['sans'][1:]
T = dict(label=['Jost Medium'] + _FB, strong=['Jost SemiBold'] + _FB, note=['Fraunces Text Italic'] + _FB)
S = dict(page='#0b1020', ink='#f4efe6', text='#d9dde6', muted='#98a3b8', frame='#26314a', shear=SHEAR, cost='#f6e7c1', pump='#f0603a', blood='#5aa9e6')
M = 2 ** (-1 / 3); CASES = (.6, M, 1.0)
NAMES = {.6: 'too narrow', M: "Murray's size", 1.: 'too wide'}
L, WIDTH, Y0 = .06, .285, .362; GAP = (1 - 2 * L - 3 * WIDTH) / 2
m = lambda s: f'${s}$'                               # noqa: E731


def page(S):
    fig = plt.figure(figsize=(10.8, 10.8), dpi=200, facecolor=S['page'])
    g = np.random.default_rng(1); yy, xx = np.mgrid[0:2160, 0:2160] / 2160; b = np.array(to_rgb(S['page']))
    z = np.exp(-((xx - .5) ** 2 + (yy - .42) ** 2) / .16)[..., None]; im = b * (.82 + .75 * z) + g.normal(0, 1.3 / 255, (2160, 2160, 1))
    ax = fig.add_axes([0, 0, 1, 1], zorder=-5); ax.axis('off'); ax.imshow(np.clip(im, 0, 1), interpolation='none', aspect='auto')
    rich(fig, L, .940, [(spaced('FLOW PHYSICS IN SIMULATION') + '   ·   ' + spaced('Nº') + '  ', T['strong'], 13.5, COPPER), (r'$\mathbf{12}$', T['strong'], 14.6, COPPER)])
    rich(fig, L, .872, [('Why arteries branch ', FONT['display'], SIZE['title'], S['ink']), ('the way they do', FONT['display_it'], SIZE['title'], COPPER)])
    fig.text(L, .832, 'Too narrow costs pumping. Too wide costs blood.', color=S['muted'], fontsize=SIZE['sub'] - 1, fontfamily=FONT['serif_it'])
    bw = .072; bh = bw * 1.48 / 1.96; draw_badge(logo_axes(fig, [1 - L - bw, .958 - bh, bw, bh], kind='badge'), lw=.55)
    fig.add_artist(plt.Line2D([L, 1 - L], [.042, .042], color=S['frame'], lw=1)); mh = .024; mw = mh * 1.66 / 1.18
    draw_mark(logo_axes(fig, [L, .010, mw, mh], kind='mark'), lw=.45, light=True)
    fig.text(L + mw + .01, .016, AUTHOR, color=S['ink'], fontsize=13, fontfamily=T['strong'])
    fig.text(1 - L, .016, r'$\mathrm{3D}$ lattice Boltzmann, steady flow, $Re = 30$, Python', color=S['muted'], fontsize=12.5, ha='right', fontfamily=T['note'])
    return fig


def key(fig, S, x, y, w=.26, fs=12):
    ax = fig.add_axes([x, y, w, .011]); ax.axis('off'); cm = LinearSegmentedColormap.from_list('s', S['shear'], 512)
    ax.imshow(np.linspace(0, 1, 512)[None], cmap=cm, aspect='auto', extent=(0, 1, 0, 1))
    fig.text(x, y + .019, 'wall shear stress, parent' + m('=1'), color=S['text'], fontsize=fs, fontfamily=T['label'])
    for v, s in ((1 / 3, r'\frac{1}{3}'), (.5, r'\frac{1}{2}'), (1, '1'), (2, '2'), (3, '3')):
        fig.text(x + w * (np.log(v) / np.log(3) / 2 + .5), y - .010, m(s), color=S['muted'], fontsize=fs + (2 if 'frac' in s else 0), ha='center', va='top')


def chart(fig, t, P, B, cm, fs=12.5):
    """Energy cost against branch size: maintaining the blood (below) and pumping it (on top); the outline is the total."""
    ax = fig.add_axes([L + .075, .118, .515, .195]); ax.patch.set_alpha(0); ax.set_xlim(.585, 1.015); ax.set_ylim(0, 140)
    e = .6 + .4 * ramp(t, 1.2, 7.2); q = np.linspace(.6, e, 400); Y = lambda r: 100 * (P(r) + B(r))                 # noqa: E731
    for g in (50, 100): ax.axhline(g, color=S['frame'], lw=.7, zorder=0)
    ax.fill_between(q, 0, 100 * B(q), color=S['blood'], alpha=.34, lw=0, zorder=2); ax.fill_between(q, 100 * B(q), Y(q), color=S['pump'], alpha=.40, lw=0, zorder=2)
    ax.plot(q, Y(q), color=S['cost'], lw=2.4, zorder=4)
    a = ramp(e, .74, .78)
    ax.text(.612, 72, 'pumping the blood', color='#ffb39c', fontsize=fs, fontfamily=T['label'], alpha=a, zorder=6)
    ax.text(.612, 18, 'maintaining the blood', color='#a9d4f5', fontsize=fs, fontfamily=T['label'], alpha=a, zorder=6)
    for r, tt, dx, ha in ((.6, m(r'128\,\%'), .012, 'left'), (M, 'lowest total, ' + m(r'100\,\%'), 0, 'center'), (1., m(r'113\,\%'), 0, 'center')):
        b = ramp(e, r, r + .02) if r < 1 else ramp(t, 7.1, 7.5)
        if r == .6: b = 1.
        ax.text(r + dx, Y(r) + 9 if r > .6 else Y(r) + 2, tt, color=S['ink'], fontsize=fs, ha=ha, va='bottom' if r > .6 else 'center', fontfamily=T['label'], alpha=b, zorder=8)
    dot = lambda r, z: ax.plot([r], [Y(r)], 'o', ms=11, color=cm(np.clip(np.log(1 / (2 * r ** 3)) / np.log(3) / 2 + .5, 0, 1)), mec=S['ink'], mew=1.2, zorder=z, clip_on=False)   # noqa: E731
    for r in CASES:
        if e >= r - 1e-9: dot(r, 6)
    if e < 1: dot(e, 7)
    ax.set_xticks([.6, .7, M, .9, 1]); ax.set_xticklabels([m(k) for k in ('0.6', '0.7', '0.794', '0.9', '1')]); ax.set_yticks([0, 50, 100]); ax.set_yticklabels([m('0'), m(r'50\,\%'), m(r'100\,\%')])
    ax.tick_params(labelsize=fs, colors=S['text'], length=0, pad=6)
    for n, sp in ax.spines.items(): sp.set_visible(n == 'bottom'); sp.set_color(S['frame'])
    ax.set_xlabel('branch radius, as a share of the parent\'s', color=S['muted'], fontsize=fs, fontfamily=T['note'], labelpad=5)
    ax.set_ylabel('energy cost', color=S['muted'], fontsize=fs, fontfamily=T['note'], labelpad=6)
    fig.text(L, .336, 'What each size costs the body', color=S['ink'], fontsize=14.5, fontfamily=T['strong'])


def frame(t):
    fig = page(S); x, p, b, P, B, best = v3.costs(); cm = LinearSegmentedColormap.from_list('s', S['shear'], 512)
    for i, r in enumerate(CASES):
        x0 = L + i * (WIDTH + GAP); fig.figimage(opened(r, t), int(round(x0 * 2160)), int(round(Y0 * 2160)), zorder=5)
        fig.text(x0 + WIDTH / 2, .785, NAMES[r], ha='center', color=S['ink'], fontsize=15.5, fontfamily=T['strong'])
    for i, tt in enumerate(('hard to pump through', 'lowest total cost', 'more blood to maintain')):
        fig.text(L + i * (WIDTH + GAP) + WIDTH / 2, .760, tt, ha='center', color=S['muted'], fontsize=12.5, fontfamily=T['note'])
    chart(fig, t, P, B, cm)
    key(fig, S, .70, .285, .24)
    for yy, tt in ((.217, 'At Murray\'s size, parent and'), (.190, 'branches feel the same shear.')):
        fig.text(.70, yy, tt, color=S['ink'], fontsize=13.5, fontfamily=T['strong'], alpha=ramp(t, 5.0, 5.8))
    for yy, tt in ((.150, 'Coronary data point to about'), (.126, m('0.75') + ': only about ' + m(r'1\,\%') + ' above'), (.102, 'the lowest cost.')):
        fig.text(.70, yy, tt, color=S['muted'], fontsize=12.5, fontfamily=T['note'], alpha=ramp(t, 7.6, 8.4))
    fig.canvas.draw(); a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(); plt.close(fig); return a


def main():
    n = int(round(FPS * SEC)); out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    if a.only != 'cover':
        for r in CASES: v3.Case(r)                   # writes the dense grids once, before the workers start
        wr = imageio.get_writer(out / 'video.mp4', fps=FPS, codec='libx264', quality=None, pixelformat='yuv420p', macro_block_size=8, output_params=[
            '-crf', '13', '-preset', 'slow', '-vf', 'scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int',
            '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', '-movflags', '+faststart'])
        with ProcessPoolExecutor(a.workers) as ex:
            for img in ex.map(frame, [k / FPS for k in range(n)], chunksize=4): wr.append_data(img)
        wr.close(); print('saved', out / 'video.mp4')
    if a.only != 'video':
        imageio.imwrite(out / 'cover.png', frame((n - 1) / FPS)); print('saved', out / 'cover.png')


if __name__ == '__main__':
    main()
