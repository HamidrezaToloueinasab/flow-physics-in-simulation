"""Checks of the junction runs: grid study, balances, wall shear, and the branch size with the lowest cost.

  python checks.py --data run
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

ap = argparse.ArgumentParser(); ap.add_argument('--data', default='run'); a = ap.parse_args()
J = [json.load(open(p)) for p in glob.glob(os.path.join(a.data, 'j_*.json'))]
M = 2 ** (-1 / 3)
g = sorted([j for j in J if abs(j['ratio'] - M) < 1e-3], key=lambda j: j['R'])
print('grid study at 0.7937')
for j in g:
    print('  R %2d  power %.4f  dissipation/power %.4f  flow in %.5f out %.5f' % (j['R'], j['power'], j['dissipation'] / j['power'], j['flow_in'], j['flow_out']))
print('  last change %.3f %%' % (100 * (g[-1]['power'] / g[-2]['power'] - 1)))
s = [max((j for j in J if j['ratio'] == r), key=lambda j: j['R']) for r in sorted({j['ratio'] for j in J})]      # finest grid of each
# Murray's b for the parent: friction 8 mu Q^2/(pi R^4) per length is half of b pi R^2, so b*volume = 2*volume/pi in units of 8 pi mu U^2 R
for j in s:
    j['blood'] = 2 * j['volume'] / np.pi; j['cost'] = j['power'] + j['blood']
x = np.array([j['ratio'] for j in s]); y = np.array([j['cost'] for j in s]); c = CubicSpline(x, y * x ** 4)
def best(f):
    return minimize_scalar(f, bounds=(.62, .98), method='bounded', options=dict(xatol=1e-7)).x
o = best(lambda r: c(r) / r ** 4)
print('branch sizes, finest grid of each')
for j in s:
    r = j['ratio']
    print('  ratio %.4f R %d  power %7.3f  blood %7.3f  cost %7.3f (+%.1f %%)  diss/power %.4f  flow out/in %.5f  daughter/parent shear %.4f (theory %.4f)  gradient/theory %.4f'
          % (r, j['R'], j['power'], j['blood'], j['cost'], 100 * (j['cost'] / (c(o) / o ** 4) - 1), j['dissipation'] / j['power'], j['flow_out'] / j['flow_in'],
             j['shear_daughter'] / j['shear_parent'], 1 / (2 * r ** 3), j['grad_daughter'] * 2 * r ** 4))
print('lowest cost, whole junction: %.4f' % o)
for k in range(1, len(x) - 1):
    d = CubicSpline(np.delete(x, k), np.delete(y * x ** 4, k)); print('   without %.3f: %.4f' % (x[k], best(lambda r: d(r) / r ** 4)))
G = CubicSpline(x, [j['grad_daughter'] * j['ratio'] ** 4 for j in s])
print('lowest cost, straight daughters only (measured gradient): %.4f' % best(lambda r: G(r) / r ** 4 + 2 * 2 * r * r))
