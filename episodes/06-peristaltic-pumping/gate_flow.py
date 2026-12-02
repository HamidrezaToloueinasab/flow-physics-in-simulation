"""
Flow through a fixed gate (a cross-section at fixed x), forward and backward, for the episode 06 video cases.

Mass conservation makes the wave-frame flow rate the same at every section, so the lab-frame flow through a fixed
section is exactly
    Q(t) / (2 a c) = Theta + phi sin(2 pi (x_g - c t) / lam).
Check: integrate the computed lab-frame velocity across the gate at 12 times per period and compare.
Shares per wave of a full squeeze (2ac): forward = mean of max(Q, 0), backward = mean of min(Q, 0), net = Theta.

Usage: python gate_flow.py --data run_video        (reads field_phi*.npz from fields.py, writes gate_flow.json)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from fields import Field

GATE_X = 10.0                                          # same place as the white gate in render.py


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='run_video')
    ap.add_argument('--phis', type=float, nargs='+', default=[0.3, 0.7, 0.95])
    a = ap.parse_args()
    out = {}
    for phi in a.phis:
        d = dict(np.load(Path(a.data) / f'field_phi{phi:g}.npz'))
        lam, theta = float(d['lam']), float(d['theta'])
        F = Field(dict(d, lam=lam, phi=phi))
        err = 0.0
        for t in np.arange(12) * lam / 12:
            hh = F.h(GATE_X - t)
            ys = np.linspace(-hh, hh, 2001)
            u, _ = F.lab(np.full_like(ys, GATE_X), ys, t)
            q_field = np.trapezoid(u, ys) / 2
            q_formula = theta + phi * np.sin(2 * np.pi * (GATE_X - t) / lam)
            err = max(err, abs(q_field - q_formula))
        s = np.linspace(0, 1, 1000001)[:-1]
        q = theta + phi * np.sin(2 * np.pi * s)
        out[f'{phi:g}'] = dict(theta=theta, max_err_formula=err, forward=float(np.mean(np.maximum(q, 0))),
                               backward=float(np.mean(np.minimum(q, 0))), net=float(np.mean(q)),
                               share_of_period_backward=float(np.mean(q < 0)), q_min=float(q.min()),
                               q_max=float(q.max()))
        r = out[f'{phi:g}']
        print(f'phi {phi:g}: forward {r["forward"]:.4f}, backward {r["backward"]:.5f}, net {r["net"]:.4f}, '
              f'backward {100 * r["share_of_period_backward"]:.1f} % of the time; field vs formula {err:.1e}')
    (Path(a.data) / 'gate_flow.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
