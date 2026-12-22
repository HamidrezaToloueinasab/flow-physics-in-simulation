"""Video for Nº 11, on the cover's layout (A, coolwarm). The dispersed and clustered cells stay as they are; the third
cell starts from the dispersed arrangement and its particles drift into chains, while the chain series of the chart
appears. The last frame is the cover.

Every frame of the moving cell is a separate steady conduction solution, so nothing is blended:
  python conduct.py morph --frames 210 --eased --out run
  python video.py --data run --out media/video.mp4 [--workers 12]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

import render as R


class MorphField(R.Field):
    def __init__(self, path):
        z = np.load(path)
        self.kind = 'chains'
        self.T, self.qx, self.qy, self.H = z['T'], z['qx'], z['qy'], z['H']
        self.q = np.hypot(self.qx, self.qy)
        self.P, self.r, self.keff = z['centres'], float(z['r']), float(z['keff'])
        self.ease = float(z['ease'])
        self.N = self.T.shape[0]


def ramp(x, a, b):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def frame_image(Fs, F3, S, last):
    fig = plt.figure(figsize=(10.8, 10.8), dpi=R.DPI, facecolor=R.ST['page'])
    e = F3.ease
    if e <= 0.0:
        lab = ('dispersed', 'dispersed')
    elif last:
        lab = (R.NAMES['chains'], 'chains')
    else:
        lab = ('rearranging into chains', 'chains')
    labels = [(R.NAMES['dispersed'], 'dispersed'), (R.NAMES['clustered'], 'clustered'), lab]
    R.layout_A(fig, [Fs[0], Fs[1], F3], S, labels=labels, alpha={'chains': ramp(e, 0.80, 1.0)})
    R.footer(fig)
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return a


@lru_cache(None)
def setup(data, theme):
    R.use_theme(theme); R.brand.apply(); plt.rcParams.update({'mathtext.fontset': 'cm'})
    return [R.Field(data, k) for k in R.KINDS], R.susp_stats(data)


def job(a):
    data, theme, path, last = a
    Fs, S = setup(data, theme)
    return frame_image(Fs, MorphField(path), S, last)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='run'); ap.add_argument('--out', default='../media/video.mp4')
    ap.add_argument('--fps', type=int, default=30); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--theme', default='coolwarm', choices=tuple(R.THEMES))
    a = ap.parse_args()
    M = sorted((Path(a.data) / 'morph').glob('morph_*.npz'))
    hold0, hold1 = 2.0, 3.0                               # still at the start and at the end, s
    wr = imageio.get_writer(a.out, fps=a.fps, codec='libx264', quality=None, pixelformat='yuv420p', macro_block_size=8, output_params=[
        '-crf', '13', '-preset', 'slow', '-vf', 'scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int',
        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', '-movflags', '+faststart'])
    n = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, img in enumerate(ex.map(job, [(a.data, a.theme, p, k == len(M) - 1) for k, p in enumerate(M)])):
            for _ in range(1 + round(a.fps * (hold0 if i == 0 else hold1 if i == len(M) - 1 else 0))):
                wr.append_data(img); n += 1
    wr.close()
    print('saved', a.out, n, 'frames')
    return img.astype(np.float32)


if __name__ == '__main__':
    last = main()
    cover = Path(__file__).parent / 'media' / 'cover.png'
    if not cover.exists():
        cover = Path(__file__).parent.parent / 'media' / 'cover.png'
    if cover.exists():
        from PIL import Image
        c = np.asarray(Image.open(cover).convert('RGB')).astype(np.float32)
        if c.shape == last.shape:
            print('last frame vs cover, max pixel difference:', float(np.abs(last - c).max()))
