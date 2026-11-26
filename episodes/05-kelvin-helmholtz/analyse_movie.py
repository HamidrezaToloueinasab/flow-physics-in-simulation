"""Analysis of the movie runs of episode 05: billow growth against frozen-profile theory, drift of Ri, snapshots.

Frozen-profile theory: the base profile diffuses as in the movie (1D diffusion, Pr = 1, no billows), and at each
time the eigenvalue problem is solved for that profile as if it stood still.
"""
import json
import sys
from pathlib import Path

import numpy as np

from frozen_theory import diffused, frozen

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else 'run')
META = [json.loads(q.read_text()) for q in sorted(RUN.glob('movie*.json')) if q.name != 'movie_analysis.json']
NU, ALPHA, HALF = 1 / META[0]['Re'], META[0]['alpha'], META[0]['half']


out = {}
for J in (0.0, 0.15, 0.30):
    d = np.load(RUN / f'movie_J{J:g}.npz')
    t, amp, z = d['times'], d['amplitude'], d['z']
    vz = -d['vorticity'].astype(float).mean(axis=2)          # x-mean of dU/dz
    tz = np.gradient(d['theta'].astype(float).mean(axis=2), z, axis=1)
    c = int(np.argmin(np.abs(z)))
    a2 = amp[:, 1]
    k = int(np.argmax(a2))
    rows = []
    for t0 in (5, 15, 25, 35, 45, 55, 65, 75):
        i, j = np.searchsorted(t, t0 - 2.0), min(np.searchsorted(t, t0 + 2.0), len(t) - 1)
        sim = float(np.log(a2[j] / a2[i]) / (t[j] - t[i]))
        fz, fr = frozen(t0, J, HALF, NU, ALPHA)
        Uz0 = float(diffused(float(t0), np.array([0.0]), NU)[1][0])
        rows.append(dict(t=t0, sim=sim, frozen=fz, frozen_freq=fr, Ri_centre_diffusion_only=J / Uz0,
                         mean_dUdz_centre=float(vz[np.searchsorted(t, t0), c]),
                         Ri_centre_from_x_mean=float(J * tz[np.searchsorted(t, t0), c] / vz[np.searchsorted(t, t0), c] ** 2)))
    out[f'{J:g}'] = dict(rows=rows, case=[c for m in META for c in m['cases'] if c['J'] == J][0], amp2_start=float(a2[0]), amp2_max=float(a2[k]), t_max=float(t[k]), amp2_end=float(a2[-1]),
                         amp1_start=float(amp[0, 0]), amp1_end=float(amp[-1, 0]),
                         first_t_amp1_exceeds_amp2=float(t[np.argmax(amp[:, 0] > a2)]) if (amp[:, 0] > a2).any() else None,
                         theta_min=float(d['theta'].min()), theta_max=float(d['theta'].max()))
    print('J', J, {k: v for k, v in out[f'{J:g}'].items() if k != 'rows'})
    for r in rows:
        print('  ', {k: round(v, 5) for k, v in r.items()})
    th, vo = d['theta'].astype(float), d['vorticity'].astype(float)
    ext, over = [], []
    for i in range(len(t)):
        up = z[np.where((th[i] < 0.9).any(axis=1) & (z > 0))[0]]
        dn = z[np.where((th[i] > -0.9).any(axis=1) & (z < 0))[0]]
        ext.append([float(dn.min()), float(up.max())])
        over.append(float((np.diff(th[i], axis=0) < -2e-2).mean()))
    ext, over = np.array(ext), np.array(over)
    q = out[f'{J:g}']
    q['overturn_first_t'] = float(t[np.argmax(over > 2e-4)]) if (over > 2e-4).any() else None
    q['overturn_max_percent'], q['overturn_max_t'] = float(100 * over.max()), float(t[np.argmax(over)])
    q['extent_min_max'] = [float(ext[:, 0].min()), float(ext[:, 1].max())]
    q['extent_t_of_max'] = float(t[np.argmax(ext[:, 1])])
    q['wall_vorticity_max'] = float(np.abs(vo[:, [0, -1], :]).max())
    print('   extent', q['extent_min_max'], 'at t', q['extent_t_of_max'], 'first overturning', q['overturn_first_t'],
          'max overturned %', round(q['overturn_max_percent'], 2), 'at t', q['overturn_max_t'], 'wall vorticity', q['wall_vorticity_max'])
    t1 = t[amp[:, 0] > 1.05 * a2]
    print('   times with amp1 > 1.05 amp2:', (float(t1.min()), float(t1.max())) if len(t1) else None)
(RUN / 'movie_analysis.json').write_text(json.dumps(out, indent=2))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

T_END = float(np.load(RUN / 'movie_J0.npz')['times'][-1])
T = [15, 25, 35, 45, 60, 80] if T_END < 100 else [20, 40, 60, 80, 100, 120, 140, 160]
fig, ax = plt.subplots(3, len(T), figsize=(3.3 * len(T), 11), constrained_layout=True)
for r, J in enumerate((0.0, 0.15, 0.30)):
    d = np.load(RUN / f'movie_J{J:g}.npz')
    for c, tt in enumerate(T):
        i = int(np.argmin(np.abs(d['times'] - tt)))
        ax[r, c].pcolormesh(d['x'], d['z'], d['theta'][i].astype(float), cmap='RdBu_r', vmin=-1, vmax=1, shading='auto')
        ax[r, c].set(title=f'J={J:g} t={d["times"][i]:.1f}', ylim=(-8, 8), aspect='equal')
fig.savefig(RUN / 'check_snapshots.png', dpi=70)
fig, ax = plt.subplots(figsize=(8, 5))
for J in (0.0, 0.15, 0.30):
    d = np.load(RUN / f'movie_J{J:g}.npz')
    l, = ax.semilogy(d['times'], d['amplitude'][:, 1], label=f'J={J:g}, k=0.5')
    ax.semilogy(d['times'], d['amplitude'][:, 0], '--', color=l.get_color(), label=f'J={J:g}, k=0.25')
ax.legend(); ax.set(xlabel='time', ylabel='rms velocity of the harmonic')
fig.savefig(RUN / 'check_amplitudes.png', dpi=80)
