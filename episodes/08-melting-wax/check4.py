"""
Check 4 for episode 08: the 2D cavity with gravity off must melt exactly like the 1D Neumann solution.

Runs melt_lbm.py melt on 64 x 64 with Ra = 0 (Ste = 0.1) to Fo = 3.2, then compares the melted fraction with
2 lambda sqrt(Fo), and checks that the front is the same in every row and that the melt stays still.
Writes <out>/check4.json.

Usage: python check4.py --out run_check4
"""
import argparse
import json
import subprocess
import sys
from math import sqrt
from pathlib import Path

import numpy as np

from melt_lbm import neumann_lambda


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='run_check4')
    a = ap.parse_args()
    out = Path(a.out)
    subprocess.run([sys.executable, str(Path(__file__).with_name('melt_lbm.py')), 'melt', '--out', str(out),
                    '--N', '64', '--Ra', '0', '--Pr', '1', '--Ste', '0.1', '--kappa', '0.1666666667',
                    '--Fo_end', '3.2', '--dFo', '0.1'], check=True)
    d = json.loads((out / 'melt_N64.json').read_text())
    f = np.load(out / 'final_N64.npz')
    lam = neumann_lambda(0.1)
    err = max(abs(h['liquid'] - 2 * lam * sqrt(h['Fo'])) for h in d['history'])
    phi = f['phi']
    res = dict(N=64, Ste=0.1, lam=lam, liquid_end=d['history'][-1]['liquid'],
               exact_end=2 * lam * sqrt(d['history'][-1]['Fo']), max_liquid_fraction_error=err,
               front_rows_max_difference=float(np.abs(phi - phi[:, :1]).max()),
               max_speed=float(np.abs(f['u']).max() + np.abs(f['v']).max()),
               energy_err=d['history'][-1]['energy_err'])
    (out / 'check4.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
