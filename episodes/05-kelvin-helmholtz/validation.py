"""
Validation figure for episode 05 (Kelvin-Helmholtz billows).

(a) Growth rate against wavenumber from the eigenvalue solver (Re = 1000, Pr = 1, walls at +-8), with the rates
    measured in the time-dependent solver and the published benchmarks.
(b) Billow strength on the standard grid (512 x 576) against the fine grid (768 x 864), up to t = 160.

Usage:
  python validation.py --theory run/theory_checks.json --parker run/theory_parker.json --linear run_lin2/linear.json \
                       --grid run_fine160/grid_check.json --media ../media
The growth-rate curves take about half a minute and are kept in validation_curves.json next to --linear.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402

from kh_spectral import growth_rate                   # noqa: E402

for up in Path(__file__).resolve().parents:           # shared style: the repository root holds style/
    if (up / 'style' / 'brand.py').exists():
        sys.path.insert(0, str(up)); break
    if (up / 'github' / 'flow-physics-in-simulation' / 'style').exists():
        sys.path.insert(0, str(up / 'github' / 'flow-physics-in-simulation')); break
from style import brand                               # noqa: E402
from style.brand import INK, TEXT, MUTED, COPPER, FRAME, FONT, AUTHOR  # noqa: E402

CASES = [('0', 0.0, COPPER), ('0.15', 0.15, '#2f6fae'), ('0.3', 0.30, INK)]
RE, HALF = 1000.0, 8.0


def curves(path):
    if path.exists():
        return json.loads(path.read_text())
    ks = np.round(np.arange(0.025, 1.0001, 0.025), 3)
    out = dict(k=ks.tolist(), Re=RE, half=HALF)
    for key, J, _ in CASES:
        out[key] = [growth_rate(k, J, 1 / RE, 1 / RE, HALF)[0] for k in ks]
    path.write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--theory', required=True)
    ap.add_argument('--parker', required=True)
    ap.add_argument('--linear', required=True)
    ap.add_argument('--grid', required=True)
    ap.add_argument('--media', required=True)
    a = ap.parse_args()
    th, pk = json.loads(Path(a.theory).read_text()), json.loads(Path(a.parker).read_text())
    lin, grid = json.loads(Path(a.linear).read_text()), json.loads(Path(a.grid).read_text())
    cv = curves(Path(a.linear).with_name('validation_curves.json'))
    media = Path(a.media); media.mkdir(parents=True, exist_ok=True)

    # onset at Re = 4000 (Parker et al.): where the steady mode's growth changes sign, finest grid
    Js, g = np.array(pk['J']), np.array(pk['steady'][max(pk['steady'], key=int)])
    i = int(np.where(np.diff(np.sign(g)) < 0)[0][0])
    onset = Js[i] + (Js[i + 1] - Js[i]) * g[i] / (g[i] - g[i + 1])
    clamped = th['boujo']['clamped'][max(th['boujo']['clamped'], key=int)]

    brand.apply()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=100, facecolor='white')

    # (a) growth rate against wavenumber
    k = np.array(cv['k'])
    for key, J, col in CASES:
        y = np.array(cv[key])
        a1.plot(k, np.where(y > 0, y, np.nan), color=col, lw=1.8, label=f'Ri = {J:g}, theory' + (
            ':\nslow viscous mode,\ngrowth < 0.001' if J > 0.25 else ''))
    for r in lin['runs']:
        if r['J'] < 0.25:
            col = [c for key, J, c in CASES if J == r['J']][0]
            a1.plot(r['alpha'], r['growth_sim'], 'o', ms=9, mfc='white', mec=col, mew=2, zorder=5)
    a1.plot([], [], 'o', ms=9, mfc='white', mec=MUTED, mew=2, label='simulation')
    a1.set_xlim(0, 1.0); a1.set_ylim(0, 0.36)
    a1.set_xlabel('Wavenumber, k h'); a1.set_ylabel('Growth rate, U₀/h')
    a1.set_title('(a) Growth of small waves, Re = 1000, walls at ±8h', fontsize=11.5, color=INK, loc='left')
    a1.legend(frameon=False, fontsize=9, loc='upper right')
    r0, r1 = [r for r in lin['runs'] if r['J'] == 0][0], [r for r in lin['runs'] if r['J'] == 0.15][0]
    rows = ['time-dependent vs eigenvalues, k = 0.5:',
            f'  Ri = 0     {r0["growth_sim"]:.6f} vs {r0["growth_theory"]:.6f}',
            f'  Ri = 0.15  {r1["growth_sim"]:.6f} vs {r1["growth_theory"]:.6f}',
            'eigenvalues vs published:',
            f'  Boujo et al., growth  {clamped:.5f} vs {th["boujo"]["published"]}',
            f'  Parker et al., onset  {onset:.5f} vs {0.2494}']
    a1.text(0.02, 0.97, '\n'.join(rows), transform=a1.transAxes, ha='left', va='top', fontsize=8.2,
            family='monospace', color=INK, bbox=dict(boxstyle='round,pad=0.4', fc='white', ec=FRAME))
    a1.grid(alpha=0.25)

    # (b) grid check
    for key, J, col in CASES:
        s = grid[key]['k=0.5']['series']
        a2.semilogy(s['t'], np.maximum(s['max_rel'], 1e-14), color=col, lw=1.6, label=f'Ri = {J:g}')
    a2.set_xlim(0, 160); a2.set_xticks(range(0, 161, 40)); a2.set_ylim(1e-14, 1e-2)
    a2.set_xlabel('Time, h/U₀'); a2.set_ylabel('Relative difference in billow strength')
    a2.set_title('(b) Standard (512 × 576) vs fine grid (768 × 864)', fontsize=11.5, color=INK, loc='left')
    a2.legend(frameon=False, fontsize=9.5, loc='upper left')
    worst = {key: grid[key]['k=0.5']['max_rel'] for key, _, _ in CASES}
    a2.text(0.98, 0.04, 'largest difference up to t = 160:\n' +
            '\n'.join(f'Ri = {J:<4g} {worst[key]:.1e}' for key, J, _ in CASES),
            transform=a2.transAxes, ha='right', va='bottom', fontsize=8.5, family='monospace', color=INK,
            bbox=dict(boxstyle='round,pad=0.4', fc='white', ec=FRAME))
    a2.grid(alpha=0.25)

    fig.suptitle('Validation: Kelvin–Helmholtz billows (tanh shear and stratification, Pr = 1) vs. theory and benchmarks',
                 fontfamily=FONT['serif'][0], fontsize=14, color=INK)
    fig.text(0.99, 0.01, f'{AUTHOR} | 2D Fourier pseudo-spectral, Python', ha='right', fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(media / 'validation.png'); plt.close(fig)


if __name__ == '__main__':
    main()
