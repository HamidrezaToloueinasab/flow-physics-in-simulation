"""Video for Nº 11, on the cover's layout (A, coolwarm). The dispersed and clustered cells stay as they are; the third
cell starts from the dispersed arrangement and its particles drift into chains, while the chain series of the chart
appears. The last frame is the cover.

Each solved frame of the third cell is a separate steady conduction solution (conduct.py morph). Between two solved
frames the rendered images are blended.

Usage:  python video.py --data run --out media/video.mp4 [--fps 30]
"""
import argparse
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
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor=R.ST['page'])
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
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(np.float32)
    plt.close(fig)
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='run')
    ap.add_argument('--out', default='../media/video.mp4')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--theme', default='coolwarm', choices=tuple(R.THEMES))
    a = ap.parse_args()
    R.use_theme(a.theme)
    R.brand.apply()
    plt.rcParams.update({'mathtext.fontset': 'cm'})

    Fs = [R.Field(a.data, k) for k in R.KINDS]
    S = R.susp_stats(a.data)
    M = [MorphField(p) for p in sorted((Path(a.data) / 'morph').glob('morph_*.npz'))]
    imgs = [frame_image(Fs, F, S, i == len(M) - 1) for i, F in enumerate(M)]
    n = len(M) - 1

    hold0, morph, hold1 = 2.0, 7.0, 3.0
    n0, nm, n1 = (int(round(t * a.fps)) for t in (hold0, morph, hold1))
    plan = [0.0] * n0 + [n * ramp(i / (nm - 1), 0.0, 1.0) for i in range(nm)] + [float(n)] * n1
    wr = imageio.get_writer(a.out, fps=a.fps, codec='libx264', quality=8, pixelformat='yuv420p', macro_block_size=8)
    for s in plan:
        i = min(int(np.floor(s)), n - 1); w = s - i
        img = imgs[i] if w == 0 else (1 - w) * imgs[i] + w * imgs[i + 1]
        if s >= n:
            img = imgs[n]
        wr.append_data(np.clip(img, 0, 255).astype(np.uint8))
    wr.close()
    print('saved', a.out, len(plan), 'frames')
    return imgs[n]


if __name__ == '__main__':
    last = main()
    cover = Path(__file__).parent / 'media' / 'cover.png'
    if not cover.exists():
        cover = Path(__file__).parent.parent / 'media' / 'cover.png'
    if cover.exists():
        from PIL import Image
        c = np.asarray(Image.open(cover).convert('RGB')).astype(np.float32)
        print('last frame vs cover, max pixel difference:', float(np.abs(last - c).max()))
