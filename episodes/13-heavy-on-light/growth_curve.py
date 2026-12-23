"""How fast each ripple width grows in the film run (height of the interface, t = 11 to 17) against the eigenvalue theory at the thickness of that moment.

  python growth_curve.py          needs the fields of film.py 192; writes run/growth_curve.json
"""
import json
import numpy as np
from theory import growth
R = 'run/film_192/'; W = 160.; S = json.load(open(R + 'stats.json')); idx = range(73, 114, 5)
kk = np.hypot(np.fft.fftfreq(192, 1 / 192)[:, None], np.arange(97)[None]); wt = np.where((np.arange(97) == 0), 1, 2)[None]
A, T = [], []
for i in idx:
    t = np.load(R + f't{i:04d}.npy', mmap_mode='r')[150:234].astype(float) / 65535 * 2.04 - 1.02; c = np.argmax(t > 0, 0)[None]      # first heavy cell
    up, dn = np.take_along_axis(t, c, 0)[0], np.take_along_axis(t, c - 1, 0)[0]; m = (c[0] - 1 - dn / (up - dn)) * W / 192; p = np.abs(np.fft.rfft2(m)) ** 2 * wt
    A.append([p[(kk >= q - .5) & (kk < q + .5)].sum() for q in range(1, 17)]); T.append(S[i]['t'])
T = np.array(T); A = .5 * np.log(np.array(A)); sim = np.polyfit(T, A, 1)[0]
q = np.arange(1, 17); th = np.array([np.mean([growth(2 * np.pi * a / W, np.sqrt(4 + 4 * t), 1., 160., 140) for t in (11, 14, 17)]) for a in q])
for a, s, t in zip(q, sim, th): print('width %.1f  simulation %.3f  theory %.3f' % (W / a, s, t))
kc = np.linspace(.5, 17, 60); cur = [np.mean([growth(2 * np.pi * a / W, np.sqrt(4 + 4 * t), 1., 160., 140) for t in (11, 14, 17)]) for a in kc]
json.dump(dict(width=(W / q).tolist(), sim=sim.tolist(), theory=th.tolist(), cw=(W / kc).tolist(), ct=cur, t=[T[0], T[-1]]), open('run/growth_curve.json', 'w'))
