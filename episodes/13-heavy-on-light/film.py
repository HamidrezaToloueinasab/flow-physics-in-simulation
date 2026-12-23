"""The film case: a flat interface with tiny random ripples of many sizes.   python film.py N --save 0.15 --end 90 --out run/film_N
Writes theta as uint16 (0 = light, 65535 = heavy, range -1.02 to 1.02), one file per saved time, and stats.json."""
import argparse
import json
import os
import time
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument('N', type=int); ap.add_argument('--save', type=float, default=.15); ap.add_argument('--end', type=float, default=90.)
ap.add_argument('--out', default=''); ap.add_argument('--threads', type=int, default=22); ap.add_argument('--fields', type=int, default=1); ap.add_argument('--rms', type=float, default=.1)
a = ap.parse_args(); os.environ['NUMBA_NUM_THREADS'] = str(a.threads)
import numpy as np                      # noqa: E402
from rt3d import Flow                   # noqa: E402

W, H = 160., 320.; N = a.N; out = Path(a.out or f'run/film_{N}'); out.mkdir(parents=True, exist_ok=True)
F = Flow(N, N, 2 * N, W, H, single=True, workers=a.threads)
rng = np.random.default_rng(12); M = 24; eta = np.zeros((N, N)); g = 2 * np.pi / W     # the same ripples on every grid: modes up to 24
ex = np.exp(1j * g * np.outer(np.arange(-M, M + 1), F.x)); c = rng.normal(size=(2 * M + 1, 2 * M + 1)) + 1j * rng.normal(size=(2 * M + 1, 2 * M + 1))
c[np.hypot(*np.mgrid[-M:M + 1, -M:M + 1]) > M] = 0; c[M, M] = 0; eta = (ex.T @ c @ ex).real; scale = np.sqrt((np.abs(c + np.conj(c[::-1, ::-1])) ** 2).sum()) / 2; eta *= a.rms / scale
F.set_theta(eta, 2.); S = []; k = 0; t0 = time.time(); F.peak[:] = 0


def save():
    global k
    b, p = F.budget(); z = F.z; dz = H / (2 * N); b['h'] = float((1 - np.clip(p, -1, 1) ** 2).sum() * dz)
    lo, hi = np.where(p > -.98)[0].min(), np.where(p < .98)[0].max(); b['low'], b['high'] = float(z[lo]), float(z[hi])
    th = F.theta(); b['reach'] = float(np.abs(z[np.where((th.min((1, 2)) < 0) & (th.max((1, 2)) > 0))[0]]).max(initial=0)); b['tmin'], b['tmax'] = float(th.min()), float(th.max())
    e = np.abs(F.q[3]) ** 2; e = e[:, :, 1:].sum((0, 1)); cut = N // 3; b['tail'] = float(e[cut - 4:cut - 1].mean() / e.max())
    if a.fields: np.save(out / f't{k:04d}.npy', np.round(np.clip((th + 1.02) / 2.04, 0, 1) * 65535).astype(np.uint16))
    S.append(b); k += 1; json.dump(S, open(out / 'stats.json', 'w'))
    if k % 20 == 1: print('t %.2f h %.2f low %.1f high %.1f reach %.1f wmax %.2f ke %.4f tail %.1e  %.0f s' % (F.t, b['h'], b['low'], b['high'], b['reach'], b['wmax'], b['ke'], b['tail'], time.time() - t0), flush=True)
    return b


save(); F.step(.01)
while F.t < a.end:
    left = k * a.save - F.t; dt = F.dt_cfl(.9, .1); n = max(int(np.ceil(left / dt - 1e-6)), 1); F.step(left / n)
    if n == 1 and save()['reach'] > .47 * H: break
print('done t %.2f in %.0f s' % (F.t, time.time() - t0))
