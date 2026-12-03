"""
Frames for the episode 07 video: the slotted disk (Zalesak) turned once about (50, 50) by each scheme.

Grid: the 100 x 100 square at 1 cell per unit, padded by 25 cells per side (as in checks.py); 628 steps per turn,
a frame every 2 steps (315 frames). Saved cropped to the square: <out>/disk_<scheme>.npz with c[frame, y, x] and
the step of each frame. The exact solution is the starting disk turned by the same angle (cell averages by
8 x 8 sampling), in disk_exact.npz.

Usage: python frames.py --out run_video
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from advect import rotate_2d, zalesak

SCHEMES = [('upwind', None), ('lw', None), ('tvd', 'minmod'), ('tvd', 'vanleer'), ('tvd', 'superbee'),
           ('weno5', None)]
N, PAD, STEPS, EVERY = 100, 25, 628, 2


def exact_disk(angle, n=N, sub=8):
    """Cell averages of the slotted disk turned by angle (counter-clockwise) about (50, 50), on the square."""
    s = (np.arange(n * sub) + 0.5) * 100 / (n * sub)
    X, Y = np.meshgrid(s, s)
    ca, sa = np.cos(-angle), np.sin(-angle)                   # rotate the sample points back to the start
    Xr = 50 + ca * (X - 50) - sa * (Y - 50)
    Yr = 50 + sa * (X - 50) + ca * (Y - 50)
    inside = (Xr - 50) ** 2 + (Yr - 75) ** 2 <= 15 ** 2
    slot = (np.abs(Xr - 50) <= 2.5) & (Yr <= 85)
    return (inside & ~slot).astype(float).reshape(n, sub, n, sub).mean((1, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='run_video')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    frames = list(range(0, STEPS + 1, EVERY))
    c0, h = zalesak(N, pad=PAD)
    crop = slice(PAD, PAD + N)
    info = {}
    for s, lim in SCHEMES:
        nm = s if lim is None else f'{s}-{lim}'
        t0 = time.time()
        _, kept = rotate_2d(c0, h, s, STEPS, 1, lim or 'vanleer', pad=PAD, frames=set(frames))
        C = np.array([k[crop, crop] for k in kept], np.float32)
        np.savez_compressed(out / f'disk_{nm}.npz', c=C, step=np.array(frames))
        info[nm] = dict(frames=len(C), min=float(C.min()), max=float(C.max()), secs=round(time.time() - t0, 1))
        print(nm, info[nm], flush=True)
    E = np.array([exact_disk(2 * np.pi * k / STEPS) for k in frames], np.float32)
    np.savez_compressed(out / 'disk_exact.npz', c=E, step=np.array(frames))
    info['exact'] = dict(frames=len(E), turn_back_error=float(np.abs(E[-1] - E[0]).max()))
    (out / 'frames.json').write_text(json.dumps(dict(N=N, pad=PAD, steps_per_turn=STEPS, every=EVERY, **info), indent=1))


if __name__ == '__main__':
    main()
