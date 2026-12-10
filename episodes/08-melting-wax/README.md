# Nº 08 · Why does flow speed up melting?

<p align="center">
  <img src="media/cover.png" width="560" alt="A block of wax heated from the left: conduction only (flat front) next to the simulation with flow in the melt (tilted front, circulation), above a chart of melted share against time">
</p>

<p align="center"><a href="media/melting_wax.mp4"><b>▶ Watch the video (MP4, 17 s)</b></a></p>

When wax melts, the heat it takes in goes into turning solid into liquid (latent heat), not into raising its
temperature. How fast a block melts is a moving-boundary problem, the Stefan problem: the front moves as heat reaches
it, and how much heat reaches it depends on where the front is. This episode compares melting by conduction alone
with melting when the melt is free to flow.

## What the video shows

A square block of wax-like material starts solid at its melting point. The left wall is held hot, the right wall at
the melting point, and the top and bottom are insulated. Time is the Fourier number Fo = κt/H², with κ the thermal
diffusivity of the melt and H the size of the block.

- **Left, conduction only:** the melt is held still. The front stays flat and moves as √t; this panel is the exact
  Neumann solution, s = 2λ√Fo with √π λ erf(λ) exp(λ²) = Ste (λ = 0.22002 at Ste = 0.1).
- **Right, with flow in the melt:** the 2D simulation. Warm melt rises along the hot wall, runs along the top and
  sinks along the front as it cools, so the top melts first and the front tilts. Lines are streamfunction contours at
  a fixed spacing (closer lines mean faster flow); arrowheads on every third line, where it crosses x = 0.3, x = 0.7
  and y = 0.5, point along the local velocity.
- **Colour:** melt temperature from the melting point (dark violet) to the hot wall (pale gold), with soft relief
  shading and a glow on the hottest melt; the solid wax is dark blue with a fixed texture; the melt front glows gold.
- **Type:** labels in Jost, notes in Fraunces Text italic, equations and numbers in Computer Modern (matplotlib
  mathtext).
- **Chart:** melted share of the block against time for both cases.

| Fo | Melted, with flow (256²) | Melted, conduction only | Hot-wall Nu, with flow | Hot-wall Nu, conduction only |
|:--:|:--:|:--:|:--:|:--:|
| 0.1 | 14.6 % | 13.9 % | 9.6* | 7.30 |
| 0.25 | 28.8 % | 22.0 % | 10.37 | 4.62 |
| 0.5 | 53.8 % | 31.1 % | 10.60 | 3.27 |
| 1.0 | 81.2 % | 44.0 % | 10.19 | 2.31 |
| 1.5 | 93.1 % | 53.9 % | 9.80 | 1.89 |
| 2.0 | 98.4 % | 62.2 % | 9.45 | 1.63 |

Nu = qH/(kΔT) on the hot wall (ΔT = hot wall minus melting point). Conduction only: Nu = 1/(erf(λ)√(π Fo)), which
falls as 1/√t. \* Near its minimum, from the run log.

Half the block has melted at Fo = 0.46 with flow and at Fo = 1.29 by conduction alone (2.8× sooner); 80 % at
Fo = 0.96 and 3.31 (3.4×).

## Why it matters

- Sizing a latent-heat store (a tank of wax or another phase-change material) with a conduction-only estimate would,
  in a cavity like this one, predict melting about three times too slow. Once the melt layer is thick enough to
  circulate, the heat flow through the hot wall stops falling and stays at about ten times what conduction alone would
  carry across the whole block.
- The flow has to be resolved. On 64 × 64 the block was 71 % melted at Fo = 1, against 81 % on 256 × 256.

## Model and method

| | |
|---|---|
| Geometry | square cavity, hot left wall (T = 1), right wall at the melting point (T = 0), insulated top and bottom; no-slip walls |
| Material | same conductivity and heat capacity in solid and melt, no density change on melting; Boussinesq buoyancy in the melt |
| Parameters | Ra = gβΔT H³/(νκ) = 10⁶, Pr = ν/κ = 50 (paraffin-like), Ste = cΔT/L = 0.1; solid starts at the melting point |
| Flow | D2Q9 lattice Boltzmann, two-relaxation-time (TRT) collision, Guo forcing (from episode 04) |
| Phase change | D2Q5 total-enthalpy lattice Boltzmann (TRT), as in Fu et al. (2026, Sect. 2): H = T + L φ, with T and the liquid fraction φ read from H; fixed grid, no front tracking |
| Solid | after collision f ← φ f + (1 − φ) f_eq(ρ, u = 0) (Huang & Wu volumetric condition, Fu et al. eq. 40) |
| Thermal walls | anti-bounce-back (fixed T) on the side walls, bounce-back (no flux) on top and bottom; the heat crossing each wall is summed from the populations every step |
| Grids | 64², 128², 192², 256² (κ = 0.01 in lattice units; peak Mach number 0.10, 0.039, 0.024, 0.018) |

## Validation

<p align="center">
  <img src="media/melt_check.png" width="680" alt="Top: 1D front position against the Neumann solution for Ste = 0.01, 0.1 and 1, and the front error falling at first order. Bottom: melted share against time on 128, 192 and 256 cells with the exact conduction-only curve">
</p>

1. **1D melting against Neumann** (`melt_lbm.py neumann`, front run to 80 % of the length): largest front error, as a
   share of the length, from 50 to 400 cells: 2.0e-5 → 2.7e-6 (Ste = 0.01), 1.2e-4 → 1.4e-5 (0.1), 4.6e-4 → 3.3e-5 (1);
   order 1.00, 1.05, 1.08. Largest temperature error at 400 cells 1.3e-3, 1.1e-3, 6.6e-4. First order, as expected for
   a fixed-grid enthalpy method.
2. **Energy**: heat in through the walls equals the enthalpy stored, to 3e-11 (1D) and 2e-12 (2D) relative.
3. **Solver unchanged without phase change** (`melt_lbm.py liquid`, all liquid, Pr = 0.71, Ra = 10⁵, 128²):
   Nu = 4.5276 on both walls; episode 04 gave 4.5287, de Vahl Davis (1983) 4.519.
4. **2D with gravity off** (`check4.py`, 64², Ste = 0.1, to 79 % melted): the front is the same in every row to
   1.6e-14, the melt stays still (speed 5e-14), and the melted share is within 1.9e-4 of Neumann.
5. **2D melting on four grids** (`melt_lbm.py melt`):

   | Fo | 128² | 192² | 256² |
   |:--:|:--:|:--:|:--:|
   | 0.25 | 0.296 | 0.291 | 0.288 |
   | 0.5 | 0.542 | 0.543 | 0.538 |
   | 1.0 | 0.785 | 0.805 | 0.812 |
   | 1.5 | 0.907 | 0.924 | 0.931 |

   192² and 256² differ by at most 1.0 % in melted share and by at most 0.13 % in hot-wall Nu at Fo = 1 and 1.5. A Richardson
   estimate (observed order 1.2–1.8) puts 256² within 1–2 % of the grid limit. The time at which the front first
   touches the cold wall (top corner) is the least converged quantity: Fo = 0.33, 0.44, 0.495 and 0.525 from 64² to
   256². Early on the run follows Neumann (Fo = 0.02: 0.0623 against 0.0622).

   Beckermann's (1989) scaling for this case (cold wall at the melting point) is s̄ = √(2 Ste Fo) in the conduction
   regime and s̄ = s̄₀ + Nu₃ (Ste Fo − τ₀) once convection is steady. With our own hot-wall Nu₃ = 10.44 it gives 0.152,
   0.309 and 0.570 at Fo = 0.1, 0.25 and 0.5, against 0.146, 0.288 and 0.538: 4–7 % high, as expected since it leaves
   out the heat that warms the melt (Ste = 0.1). Because it uses our own Nu, this is a consistency check, not an
   independent benchmark.

## Run it

```bash
python melt_lbm.py neumann --out run                                         # check 1 (about 50 min; --ns 50 100 200: 2.5 min)
python melt_lbm.py liquid --out run --N 128 --Ra 1e5 --kappa 0.048038        # check 3 (about 10 s)
python check4.py --out run_check4                                            # check 4 (gravity off, a few seconds)
for N in 64 128; do
  python melt_lbm.py melt --out run_melt --N $N --Ra 1e6 --Pr 50 --Ste 0.1 --kappa 0.01 --Fo_end 1.5 --dFo 0.005
done                                                                         # 20 s and 3 min
python melt_lbm.py melt --out run_melt --N 192 --Ra 1e6 --Pr 50 --Ste 0.1 --kappa 0.01 --Fo_end 2.0 --dFo 0.005   # about 20 min
python melt_lbm.py melt --out run_melt --N 256 --Ra 1e6 --Pr 50 --Ste 0.1 --kappa 0.01 --Fo_end 2.0 --dFo 0.005 \
       --frames --stride 2                                                   # about 1 h; frames for the video (~40 MB)
python checks_plot.py                                                        # summary -> run/checks_summary.json
python render.py --media media                                               # 1080×1080 video and cover
python validation.py --run results --melt results --media media              # first-comment figure, from results/
```

Results of all runs are in `results/` (the 256² frames are not stored; regenerate them with the command above).
Re-running from this folder reproduces the 2D runs, check 3 and check 4 exactly; the 1D runs agree to about seven
significant figures (same step counts; the last digits depend on the order of parallel sums).

## Limits

- 2D, laminar, constant properties: no density change on melting and the same properties in solid and melt.
- One case (Ra = 10⁶, Pr = 50, Ste = 0.1). The 2D result is checked for grid convergence and against its conduction
  limit, not against an experiment; published 2D melting benchmarks are given as a range of accepted results
  (Zimmerman & Kowalski 2019, Sect. 6.1).
- First-order accuracy at the front, as for any fixed-grid enthalpy method.

## References

- F. Font (2018). A one-phase Stefan problem with size-dependent thermal conductivity. *Appl. Math. Model.* 63,
  172–178. [doi:10.1016/j.apm.2018.06.052](https://doi.org/10.1016/j.apm.2018.06.052) (Neumann solution, eq. 7–8)
- Q. Fu, Y. Han, X. Li, X. Shan (2026). A regularized lattice Boltzmann model for the solid–liquid phase change.
  [arXiv:2610.36642](https://arxiv.org/abs/2610.36642)
- C. Beckermann (1989). A general correlation for melting in rectangular enclosures. *J. Heat Transfer* 111, 1111–1115.
- G. de Vahl Davis (1983). Natural convection of air in a square cavity: a bench mark numerical solution.
  *Int. J. Numer. Methods Fluids* 3, 249–264. [doi:10.1002/fld.1650030305](https://doi.org/10.1002/fld.1650030305)
- A. G. Zimmerman, J. Kowalski (2019). [arXiv:1907.04414](https://arxiv.org/abs/1907.04414) (2D melting benchmarks,
  Sect. 5–6)
