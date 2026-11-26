"""Grid check of episode 05: standard grid (512 x 576) against fine grid (768 x 864), walls +-12.

Usage: python compare_grids.py [standard_run fine_run]   (default run_b run_fine)
"""
import json
import sys
from pathlib import Path

import numpy as np

STD, FINE = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('run_b', 'run_fine')
out = {}
for J in ('0', '0.15', '0.3'):
    c, f = np.load(f'{STD}/movie_J{J}.npz'), np.load(f'{FINE}/movie_J{J}.npz')
    t, tf = c['times'], f['times']
    assert len(t) == len(tf) and np.abs(t - tf).max() < 1e-6
    r = dict(times_match=float(np.abs(t - tf).max()))
    for m, name in ((1, 'k=0.5'), (0, 'k=0.25')):
        a, b = c['amplitude'][:, m], f['amplitude'][:, m]
        rel = np.abs(a / b - 1)
        win = {}
        for lo, hi in [(a, a + 20) for a in range(0, int(t[-1] + 0.01), 20)]:
            s = (t >= lo) & (t < hi + 0.01)
            win[f'{lo}-{hi:.0f}'] = float(rel[s].max())
        nb = len(rel) // 4                         # largest difference in each block of 4 frames (1 h/U0)
        series = dict(t=[float(x) for x in t[2:4 * nb:4]], max_rel=[float(x) for x in rel[:4 * nb].reshape(nb, 4).max(1)])
        r[name] = dict(series=series, max_rel=float(rel.max()), t_of_max=float(t[rel.argmax()]), peak_coarse=float(a.max()), peak_fine=float(b.max()),
                       t_peak_coarse=float(t[a.argmax()]), t_peak_fine=float(t[b.argmax()]), windows=win)
    # fields: saved points shared by both grids (every 2nd coarse and every 3rd fine point), no interpolation
    assert np.allclose(c['x'][::2], f['x'][::3]) and np.allclose(c['z'][::2], f['z'][::3])
    errs = {}
    for tt in range(20, int(t[-1] + 0.01) + 1, 10 if t[-1] < 100 else 20):
        i = int(np.argmin(np.abs(t - tt)))
        d = c['theta'][i][::2, ::2].astype(float) - f['theta'][i][::3, ::3].astype(float)
        w = c['vorticity'][i][::2, ::2].astype(float) - f['vorticity'][i][::3, ::3].astype(float)
        errs[tt] = dict(theta_max=float(np.abs(d).max()), vorticity_max=float(np.abs(w).max()),
                        vorticity_scale=float(np.abs(c['vorticity'][i]).max()))
    r['shared_point_differences'] = errs
    out[J] = r
    print('J', J)
    for k, v in r.items():
        print('  ', k, v)
Path(FINE, 'grid_check.json').write_text(json.dumps(out, indent=2))
