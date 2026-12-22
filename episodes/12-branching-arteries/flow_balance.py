"""Is the flow difference between inlet and outlet a loss, or the error of summing over square cells?
For each run: the flow summed over the outlet cells, and the same sum for the exact parabola on the same cells."""
import glob, os, sys
import numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else 'run'
for p in sorted(glob.glob(os.path.join(d, 'j_*_R*.npz'))):
    z = np.load(p); P, A, R, r, U = z['P'], z['A'], int(z['R']), float(z['ratio']), float(z['U'])
    Q = np.pi * R * R * U; H = 2.6
    def flow(i, yc, rad, ub):
        m = P[:, 0] == i; q2 = ((P[m, 1] + .5 - yc * R) ** 2 + (P[m, 2] + .5) ** 2) / (rad * R) ** 2
        return 4 * A[m, 1].sum() / Q, 4 * (2 * ub * (1 - q2)).sum() / Q
    a, ae = flow(R, 0, 1, U); b, be = flow(P[:, 0].max() - R, H, r, U / (2 * r * r))
    print('ratio %.4f R %2d  out/in as summed %.5f  exact parabola, same cells %.5f  loss after correction %+.3f %%' % (r, R, b / a, be / ae, 100 * (b / be / (a / ae) - 1)))
