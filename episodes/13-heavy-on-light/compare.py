"""Film case on two grids: mixing height, motion energy, and the energy balance of the finer one.

  python compare.py run/film_128/stats.json run/film_192/stats.json        (or the two copies in results/)
"""
import json
import sys

import numpy as np

A, B = (json.load(open(p)) for p in sys.argv[1:3]); n = min(len(A), len(B))
g = lambda S, k: np.array([s[k] for s in S[:n]])     # noqa: E731
t = g(A, 't'); assert np.allclose(t, g(B, 't'), atol=1e-4)
for q in range(0, n, max(n // 14, 1)):
    a, b = A[q], B[q]
    print('t %5.2f  mixing height %.2f %.2f  motion %.4f %.4f  reach of the fingers %.1f %.1f' % (a['t'], a['h'], b['h'], a['ke'], b['ke'], a['reach'], b['reach']))
s = t > 10
print('largest difference after t = 10: height %.3f %%, motion %.3f %%' % tuple(100 * np.abs(g(A, k)[s] / g(B, k)[s] - 1).max() for k in ('h', 'ke')))
c = lambda y: float(((y[1:] + y[:-1]) / 2 * np.diff(t)).sum())      # noqa: E731
r = g(B, 'pe')[0] - g(B, 'pe')[-1]
print('finer grid: motion + friction + diffusion against the energy released %+.3f %%, change of the heavy share %.1e'
      % (100 * ((g(B, 'ke')[-1] + c(g(B, 'eps')) + c(g(B, 'dif'))) / r - 1), np.abs(g(B, 'heavy') - g(B, 'heavy')[0]).max()))
