"""
First-comment figure for episode 06 (peristaltic pumping): net flow against squeeze depth at free pumping.

Long-wave theory 3 phi^2 / (2 + phi^2) against the Stokes solver at wavelength 10a (sweep.json, 38 depths), the three
video cases highlighted, the trapping range shaded from the onset found at 10a, and a box with the long-wave checks.

Usage:
  python validation.py --data run_video --run run --media ../media
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402

for up in Path(__file__).resolve().parents:           # shared style: the repository root holds style/
    if (up / 'style' / 'brand.py').exists():
        sys.path.insert(0, str(up)); break
    if (up / 'github' / 'flow-physics-in-simulation' / 'style').exists():
        sys.path.insert(0, str(up / 'github' / 'flow-physics-in-simulation')); break
from style import brand                               # noqa: E402
from style.brand import INK, TEXT, MUTED, COPPER, FRAME, FONT, AUTHOR  # noqa: E402

CASES = [(0.3, 'gentle squeeze'), (0.7, 'a pocket is trapped'), (0.95, 'nearly closing')]


def ratios(rows, phi, key):
    """Gap to theory at successive wavelengths for one phi: the factor by which it falls per doubling."""
    r = sorted((x for x in rows if abs(x['phi'] - phi) < 1e-9), key=lambda x: x['lam'])
    return [a[key] / b[key] for a, b in zip(r, r[1:])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='folder with sweep.json and fields.json')
    ap.add_argument('--run', required=True, help='folder with longwave.json and trapping.json')
    ap.add_argument('--media', required=True)
    ap.add_argument('--name', default='net_flow.png')
    a = ap.parse_args()
    data, run = Path(a.data), Path(a.run)
    sw = json.loads((data / 'sweep.json').read_text())
    gate = json.loads((data / 'gate_flow.json').read_text())
    lw = json.loads((run / 'longwave.json').read_text())
    tp = json.loads((run / 'trapping.json').read_text())
    media = Path(a.media); media.mkdir(parents=True, exist_ok=True)

    onset = {float(r['lam']): r['phi_onset'] for r in tp if 'grid' not in r}
    lam = float(sw['lam'])
    on10, on200 = onset[lam], onset[200.0]
    last = {phi: ratios(lw, phi, 'rel_theta')[-1] for phi in (0.3, 0.6, 0.9)}

    brand.apply()
    fig, ax = plt.subplots(figsize=(10, 7.2), dpi=120, facecolor='white')
    p = np.linspace(0, 0.9999, 600)
    ax.axvspan(on10, 1, color=COPPER, alpha=0.10, lw=0)
    ax.text(on10 + 0.012, 99, 'a pocket is trapped\ninside each wave', color=COPPER, fontsize=11,
            fontfamily=FONT['sans_med'], va='top')
    ax.plot(p, 100 * 3 * p**2 / (2 + p**2), ls=(0, (4, 2.5)), color='#111827', lw=1.8,
            label='Long-wave theory, 3φ²/(2 + φ²)')
    ax.plot(sw['phi'], 100 * np.array(sw['theta']), 'o', ms=5, color=MUTED,
            label=f'Simulation, wavelength {lam:g}× half-width')
    for phi, desc in CASES:
        th = gate[f'{phi:g}']['theta']
        ax.plot([phi], [100 * th], 'o', ms=12, mfc=COPPER, mec='white', mew=1.8, zorder=5)
        ax.annotate(f'φ = {phi:g}: net {100 * th:.0f} %', (phi, 100 * th), xytext=(-14, 0),
                    textcoords='offset points', ha='right', va='center', fontsize=11.5, color=INK,
                    fontfamily=FONT['sans_med'], bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.9))
    ax.plot([], [], 'o', ms=10, mfc=COPPER, mec='white', label='Cases in the video')
    ax.set_xlim(0, 1); ax.set_ylim(0, 102)
    ax.set_xlabel('Squeeze depth φ = wave amplitude ÷ mean half-width', fontsize=12)
    ax.set_ylabel('Net flow, % of a full squeeze', fontsize=12)
    ax.tick_params(labelsize=11, colors=TEXT, length=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(FRAME)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=11, loc='upper left', labelcolor=TEXT)

    rows = ['Checks against long-wave theory',
            '  gap in net flow, factor per doubling of wavelength:',
            '    ' + ', '.join(f'{last[k]:.2f} (φ = {k:g})' for k in last),
            f'  trapping onset, wavelength 200a: {on200:.5f}',
            f'                 theory √13 − 3:   {np.sqrt(13) - 3:.5f}',
            f'  trapping onset, wavelength {lam:g}a:  {on10:.4f}']
    ax.text(0.985, 0.03, '\n'.join(rows), transform=ax.transAxes, ha='right', va='bottom', fontsize=9.5,
            multialignment='left', family='monospace', color=INK, bbox=dict(boxstyle='round,pad=0.5', fc='white', ec=FRAME))
    ax.text(0.0, 1.075, 'How much does a squeeze pump?', transform=ax.transAxes, fontfamily=FONT['serif'][0],
            fontsize=17, color=INK, ha='left', va='bottom')
    ax.text(0.0, 1.03, '2D channel, Stokes flow, no pressure difference. 100 % = average channel width × wave speed.',
            transform=ax.transAxes, fontsize=11, color=MUTED, ha='left', va='bottom')
    fig.text(0.99, 0.012, f'{AUTHOR} | Fourier–Chebyshev Stokes solver, Python', ha='right', fontsize=9, color=MUTED)
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    fig.savefig(media / a.name); plt.close(fig)
    print('saved', media / a.name)


if __name__ == '__main__':
    main()
