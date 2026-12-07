"""
Overview of the episode 08 checks (working figure, not for posting) and a summary JSON.

Reads run/neumann.json, run/liquid_N128_Ra100000.json, run_check4/check4.json and run_melt/melt_N*.json.
Writes run/check_overview.png and run/checks_summary.json.

Usage: python checks_plot.py
"""
import json
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402

from melt_lbm import neumann_lambda                   # noqa: E402

GRIDS = (64, 128, 192, 256)


def beckermann(Fo, Ste, Nu3):
    """Melt fraction (square cavity, cold wall at the melting point) from Beckermann (1989): conduction s = sqrt(2 tau)
    until s = 1 / Nu3, then s = s_o + Nu3 (tau - tau_o); tau = Ste Fo."""
    tau = Ste * np.asarray(Fo)
    so = 1 / Nu3
    to = so ** 2 / 2
    return np.where(tau < to, np.sqrt(2 * tau), so + Nu3 * (tau - to))


def main():
    run = Path('run')
    neu = json.loads((run / 'neumann.json').read_text())['runs']
    liq = json.loads((run / 'liquid_N128_Ra100000.json').read_text())
    c4 = json.loads(Path('run_check4/check4.json').read_text())
    H = {N: json.loads(Path(f'run_melt/melt_N{N}.json').read_text()) for N in GRIDS}
    Ste = H[256]['Ste']
    h256 = H[256]['history']
    F = np.array([r['Fo'] for r in h256])
    contact = next(r['Fo'] for r in h256 if r['Nu_cold'] > 0.01)
    sel = (F > 0.15) & (F < contact)
    Nu3 = float(np.mean([r['Nu_hot'] for r, s in zip(h256, sel) if s]))

    fig, ax = plt.subplots(2, 2, figsize=(13, 10), dpi=100)
    a = ax[0, 0]
    for Ste_, col in zip((0.01, 0.1, 1.0), ('#0284c7', '#c2410c', '#059669')):
        rs = [r for r in neu if r['Ste'] == Ste_]
        a.loglog([r['N'] for r in rs], [abs(r['front_err_max']) for r in rs], 'o-', color=col, label=f'front, Ste = {Ste_:g}')
        a.loglog([r['N'] for r in rs], [r['T_err_max'] for r in rs], 's--', color=col, alpha=0.6,
                 label=f'temperature, Ste = {Ste_:g}')
    n = np.array([50, 400])
    a.loglog(n, 2e-3 * 50 / n, ':', color='k', label='slope 1')
    a.set_title('1. 1D melting vs Neumann: largest error (front as share of length)')
    a.set_xlabel('cells'); a.legend(fontsize=8)

    a = ax[0, 1]
    lam = neumann_lambda(Ste)
    Fo = np.linspace(0, 2, 400)
    for N in GRIDS:
        h = H[N]['history']
        a.plot([0] + [r['Fo'] for r in h], [0] + [r['liquid'] for r in h], label=f'{N}²')
    a.plot(Fo, 2 * lam * np.sqrt(Fo), 'k--', label='conduction only (Neumann)')
    Fb = Fo[Fo <= contact]
    a.plot(Fb, beckermann(Fb, Ste, Nu3), ':', color='m', lw=2,
           label=f'Beckermann (1989) with Nu₃ = {Nu3:.2f} (until front meets cold wall)')
    a.axvline(contact, color='grey', lw=0.8)
    a.set_ylim(0, 1.02); a.set_xlabel('Fo'); a.set_ylabel('melted fraction')
    a.set_title(f'5. 2D melting, Ra = 1e6, Pr = 50, Ste = {Ste:g}'); a.legend(fontsize=8)

    a = ax[1, 0]
    for N in GRIDS:
        h = H[N]['history']
        a.plot([r['Fo'] for r in h], [r['Nu_hot'] for r in h], label=f'hot wall {N}²')
        a.plot([r['Fo'] for r in h], [r['Nu_cold'] for r in h], '--', alpha=0.6)
    a.set_ylim(0, 30); a.set_xlabel('Fo'); a.set_ylabel('Nu'); a.legend(fontsize=8)
    a.set_title('Hot-wall (solid) and cold-wall (dashed) Nusselt number')

    a = ax[1, 1]
    f = np.load('run_melt/frames_N256.npz')
    for Fo_s, col in ((0.1, '#0284c7'), (0.25, '#059669'), (0.5, '#c2410c'), (1.0, '#7c3aed'), (1.5, '#111827')):
        k = int(np.argmin(np.abs(f['Fo'] - Fo_s)))
        phi = f['phi'][k].astype(float)
        n = phi.shape[0]
        x = (np.arange(n) + 0.5) / n
        a.contour(x, x, phi.T, levels=[0.5], colors=[col])
        a.plot([], [], color=col, label=f'Fo = {f["Fo"][k]:.2f}')
    a.set_aspect('equal'); a.set_xlim(0, 1); a.set_ylim(0, 1); a.legend(fontsize=8, loc='lower right')
    a.set_title('Melt front (256²), hot wall on the left')
    fig.tight_layout()
    fig.savefig(run / 'check_overview.png')

    def at(N, Fo_, key):
        h = H[N]['history']
        return float(np.interp(Fo_, [r['Fo'] for r in h], [r[key] for r in h]))

    summary = dict(
        check1_neumann={f'Ste={r["Ste"]:g},N={r["N"]}': dict(front_err_max=r['front_err_max'], T_err_max=r['T_err_max'],
                                                             order_front=r.get('order_front'), energy_err=r['energy_err'])
                        for r in neu},
        check2_energy=dict(max_abs_rel_error_2d=max(abs(r['energy_err']) for N in GRIDS for r in H[N]['history']),
                           max_abs_rel_error_1d=max(abs(r['energy_err']) for r in neu)),
        check3_liquid=liq, check4_no_gravity=c4,
        check5_melt=dict(Ra=H[256]['Ra'], Pr=H[256]['Pr'], Ste=Ste, Nu3_mean_before_contact=Nu3, contact_Fo_256=contact,
                         contact_Fo={N: next(r['Fo'] for r in H[N]['history'] if r['Nu_cold'] > 0.01) for N in GRIDS},
                         liquid={str(Fo_): {N: at(N, Fo_, 'liquid') for N in GRIDS if Fo_ <= H[N]['history'][-1]['Fo']}
                                 for Fo_ in (0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0)},
                         Nu_hot={str(Fo_): {N: at(N, Fo_, 'Nu_hot') for N in GRIDS if Fo_ <= H[N]['history'][-1]['Fo']}
                                 for Fo_ in (0.25, 0.5, 1.0, 1.5)},
                         neumann={str(Fo_): 2 * lam * sqrt(Fo_) for Fo_ in (0.05, 0.1, 0.25, 0.5, 1.0, 1.5)},
                         beckermann={str(Fo_): float(beckermann(Fo_, Ste, Nu3)) for Fo_ in (0.05, 0.1, 0.25, 0.5)},
                         max_mach={N: max(r['max_mach'] for r in H[N]['history']) for N in GRIDS}))
    (run / 'checks_summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary['check5_melt'], indent=1))


if __name__ == '__main__':
    main()
