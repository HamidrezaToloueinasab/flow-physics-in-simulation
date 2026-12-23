"""Video and cover of episode 13 (without sound).

  python video.py                      media/video.mp4 and media/cover.png, about 25 min on 20 processes
  python video.py frame 5 10.7 21      single frames at these seconds, to run/
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ == '__main__' and 'frame' not in sys.argv: os.environ['NUMBA_NUM_THREADS'] = '1'; os.environ['OMP_NUM_THREADS'] = '1'
from cast3d import Eye                               # noqa: E402
from look import BOX, CURVE, DOT, EDGE, INK, L, MUTED, PAGE, T, TEXT, hero, np, page, plt  # noqa: E402

FPS, SEC, HOLD = 30, 21.6, 1.8; T0, T1 = 8., 58.     # simulated time shown, at one constant pace; then the last moment is held
COVER = 10.7                                         # the cover shows the mushroom heads, not the last frame
ramp = lambda x, a, b: float(np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1)))      # noqa: E731
FIT = (.165, .835, .292, .752)                       # the box stays inside this part of the page


def clock(t): return T0 + (T1 - T0) * min(t / (SEC - HOLD), 1.)


def camera(t):
    """The shown box grows with the fingers, the camera pulls back and turns slowly."""
    u = clock(t); g = ramp(u, 17, 42); late = ramp(u, 38, 58); half = 46 + 62 * g + 36 * late; turn = -70 + 23 * t / SEC
    zr = (-half, 30 + 30 * g + 12 * late)
    at = (80, 80, sum(zr) / 2); e = Eye(turn, 7, 760, at, 17.2); c = np.array([(x, y, z) for x in (0, 160) for y in (0, 160) for z in zr], float); asp = BOX[2] / BOX[3]
    a, b = e.project(c); w, h = np.ptp(a) / asp * BOX[2], np.ptp(b) * BOX[3]; m = ((w / (FIT[1] - FIT[0])) ** 10 + (h / (FIT[3] - FIT[2])) ** 10) ** .1; e.fov *= m
    a, b = e.project(c); e.cx = (a.max() + a.min()) / 2 / asp - ((FIT[0] + FIT[1]) / 2 - .5) / BOX[2]; e.cy = (b.max() + b.min()) / 2 - ((FIT[2] + FIT[3]) / 2 - BOX[1] - BOX[3] / 2) / BOX[3]
    return e, zr


def box(fig, e, zr):
    asp = BOX[2] / BOX[3]; pr = lambda q: (lambda a, b: (BOX[0] + BOX[2] * (.5 + a[0] / asp - e.cx), BOX[1] + BOX[3] * (.5 + b[0] - e.cy)))(*e.project(np.array(q, float)))      # noqa: E731
    c = [(0, 0), (160, 0), (160, 160), (0, 160)]; seg = [((*a, zr[0]), (*a, zr[1])) for a in c] + [((*c[i], z), (*c[(i + 1) % 4], z)) for z in zr for i in range(4)]
    for p, q in seg:
        (x0, y0), (x1, y1) = pr(p), pr(q); fig.add_artist(plt.Line2D([x0, x1], [y0, y1], color=EDGE, lw=.9, alpha=.6, zorder=-2))


def growth(fig, u):
    """The chart is filled in while the ripples grow: curve, points, then the reading."""
    J = json.load(open('run/growth_curve.json')); w0 = J['cw'][int(np.argmax(J['ct']))]; m = max(J['ct']); ax = fig.add_axes((.13, .098, .81, .150)); ax.set_facecolor('none'); x = np.geomspace(.27, 5.2, 500); o = np.argsort(J['cw']); y = 100 * np.interp(np.log(x), np.log(np.array(J['cw'])[o] / w0), np.array(J['ct'])[o]) / m
    ax.set_xscale('log'); ax.set_xlim(.27, 5.2); ax.set_ylim(0, 118); e = ramp(u, 9, 15); k = np.log(x) <= np.log(.27) + e * (np.log(5.3) - np.log(.27)); ax.fill_between(x[k], 0, np.clip(y[k], 0, None), color=CURVE, alpha=.14, lw=0); ax.plot(x[k], y[k], color=CURVE, lw=2.4)
    q = np.array(J['width']) / w0; g = 100 * np.array(J['sim']) / m
    for a, b in zip(q, g):
        if b > 0: ax.plot(a, b, 'o', ms=6.8, mfc=DOT, mec=PAGE, mew=1, alpha=ramp(u, 13 + 3.0 * np.log(a / .27) / 3, 14 + 3.0 * np.log(a / .27) / 3))
    for a in ('top', 'right'): ax.spines[a].set_visible(False)
    for a in ('left', 'bottom'): ax.spines[a].set_color(MUTED); ax.spines[a].set_alpha(.5)
    ax.tick_params(colors=MUTED, labelsize=12.5, length=0, pad=5); ax.minorticks_off(); ax.set_xticks([1 / 3, .5, 1, 2, 4]); ax.set_xticklabels([r'$1/3$', r'$1/2$', r'$1$', r'$2$', r'$4$']); ax.set_yticks([0, 50, 100]); ax.set_yticklabels([r'$0$', r'$50\,\%$', r'$100\,\%$'])
    ax.set_xlabel('width of the ripple (fastest ' + r'$= 1$)', color=TEXT, fontsize=13, fontfamily=T['label'], labelpad=3); ax.set_ylabel('growth rate', color=TEXT, fontsize=13, fontfamily=T['label'], labelpad=4)
    n = dict(fontfamily=T['note'], fontsize=13); ax.text(.292, 92, 'short ripples are\nsmeared out', color=MUTED, ha='left', va='center', linespacing=1.25, alpha=ramp(u, 14.5, 16), **n); ax.text(5.1, 109, 'long ripples are slow', color=MUTED, ha='right', va='center', alpha=ramp(u, 16, 17.5), **n)
    ax.text(1, 22, 'the middle sizes grow fastest', color=TEXT, fontsize=13.5, fontfamily=T['note'], ha='center', alpha=ramp(u, 17, 18.5)); ax.text(5.1, 12, 'line: theory   dots: simulation', color=MUTED, fontsize=12, fontfamily=T['label'], ha='right', alpha=ramp(u, 16, 17.5))


STAGES = [(8, 13, 'almost flat, with tiny ripples'), (13, 20.5, 'the ripples grow'), (20.5, 28, 'one size takes over'), (28, 36, 'mushroom heads roll up'), (36, 99, 'the fingers merge and mix')]


def words(fig, u):
    k = lambda x, y, a, b, t, ha: [fig.text(x, y, a, color=INK, fontsize=17, fontfamily=T['strong'], ha=ha)] + [fig.text(x, y - .023, c, color=MUTED, fontsize=13.5, fontfamily=T['note'], ha=ha, alpha=v) for c, v in ((b, 1 - ramp(u, 24, 25)), (t, ramp(u, 25, 26)))]      # noqa: E731
    k(L, .782, 'heavy fluid', 'on top', 'sinks in fingers', 'left'); k(1 - L, .320, 'light fluid', 'below (clear)', 'rises between them (clear)', 'right')
    for i, (a, b, c) in enumerate(STAGES):
        v = (1 if i == 0 else ramp(u, a, a + .8)) * (1 - ramp(u, b - .8, b))
        if v > 0: fig.text(1 - L, .782, c, color=CURVE, fontsize=17, fontfamily=T['note'], ha='right', alpha=v)


def frame(t):
    u = clock(t); e, zr = camera(t); fig = page(); box(fig, e, zr); h = hero(u / .15, e, zr); a = h[..., 3:]; rgb = np.where(a > 1e-4, h[..., :3] / np.maximum(a, 1e-4), 0)
    ax = fig.add_axes(BOX, zorder=-1); ax.axis('off'); ax.imshow(np.clip(np.dstack([rgb, a]), 0, 1), interpolation='none', aspect='auto'); words(fig, u); growth(fig, u)
    fig.canvas.draw(); im = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(); plt.close(fig); return im


if __name__ == '__main__':
    import imageio.v2 as iio
    if 'frame' in sys.argv:
        Path('run').mkdir(exist_ok=True)
        for t in sys.argv[2:]: iio.imwrite('run/frame_%05.2f.png' % float(t), frame(float(t)))
        sys.exit()
    n = int(round(FPS * SEC)); Path('media').mkdir(exist_ok=True); iio.imwrite('media/cover.png', frame(COVER))
    wr = iio.get_writer('media/video.mp4', fps=FPS, codec='libx264', quality=None, pixelformat='yuv420p', macro_block_size=8, output_params=[
        '-crf', '13', '-preset', 'slow', '-vf', 'scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int',
        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', '-movflags', '+faststart'])
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 20))) as ex:
        for i, img in enumerate(ex.map(frame, [k / FPS for k in range(n)])):
            wr.append_data(img)
            if i % 45 == 0: print('frame', i, 'of', n, flush=True)
    wr.close()
