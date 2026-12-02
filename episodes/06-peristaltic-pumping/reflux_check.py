"""Reflux against pressure rise, and whether trapped tracers stay with the wave.

(1) phi = 0.7, lam = 10: fraction of tracers (uniform in area) whose mean lab-frame drift over 4 periods is backward,
    for Theta from free pumping down to a blocked pump.
(2) Tracers near the axis under the wave crest: largest distance from their starting place in the wave frame over
    20 periods (trapped: stays well below a wavelength; not trapped: grows without bound).
"""
import json
from pathlib import Path

import numpy as np

from fields import Field, fourier_up, cheb_bary, track
from stokes import Channel


def case(phi, lam, theta, nx=128, ny=40):
    c = Channel(phi, lam, nx, ny)
    psi, _ = c.solve(theta - 1)
    u, v = c.Dy @ psi, -(c.Dx @ psi)
    eta_f = np.linspace(0, 1, 121)
    d = dict(phi=phi, lam=lam, xi=np.arange(512) * lam / 512, eta=eta_f)
    for name, f in (('psi', psi), ('u', u), ('v', v)):
        d[name] = cheb_bary(c.eta, fourier_up(f.reshape(nx, ny + 1), 512), eta_f)
    return Field(d)


lam, out = 10.0, {}
rng = np.random.default_rng(2)
x0 = rng.uniform(0, lam, 24000); y0 = rng.uniform(-1.7, 1.7, 24000)
c07 = Channel(0.7, lam, 128, 40).pumping_line()['theta0']
rows = []
for frac in (1.0, 0.75, 0.5, 0.25, 0.0):
    F = case(0.7, lam, frac * c07)
    k = np.abs(y0) < F.h(x0); xs, ys = x0[k][:8000], y0[k][:8000]
    x1, _ = track(F, xs, ys, 4 * lam, lam / 300)
    sp = (x1 - xs) / (4 * lam)
    rows.append(dict(theta=frac * c07, theta_over_free=frac, reflux_fraction=float((sp < 0).mean()),
                     mean_speed=float(sp.mean())))
    print(json.dumps(rows[-1]), flush=True)
out['reflux_phi0.7'] = rows
rows = []
for phi in (0.3, 0.7, 0.95):
    th = Channel(phi, lam, 128, 40).pumping_line()['theta0']
    F = case(phi, lam, th)
    xt = np.full(5, lam / 4); yt = np.linspace(-0.2, 0.2, 5)
    x, y, dev = xt.copy(), yt.copy(), np.zeros(5)
    for p in range(20):                                         # one period at a time
        x, y = track(F, x, y, lam, lam / 300, t0=p * lam)
        dev = np.maximum(dev, np.abs(x - xt - (p + 1) * lam))  # distance behind or ahead of the wave
    rows.append(dict(phi=phi, theta=th, start_y=yt.tolist(), max_offset_from_wave_after_whole_periods=dev.tolist(),
                     mean_speed_20_periods=((x - xt) / (20 * lam)).tolist()))
    print(json.dumps(rows[-1]), flush=True)
out['trapped'] = rows
Path('run_video', 'reflux_check.json').write_text(json.dumps(out, indent=1))
