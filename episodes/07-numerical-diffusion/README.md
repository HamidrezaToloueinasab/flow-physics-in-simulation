# Nº 07 · Why does your simulation smear sharp fronts?

<p align="center">
  <img src="media/cover.png" width="560" alt="A slotted disk after one turn with five advection schemes: upwind blurred, Lax–Wendroff with overshoots, van Leer, superbee and WENO5 sharp">
</p>

<p align="center"><a href="media/numerical_diffusion.mp4"><b>▶ Watch the video (MP4, 14 s)</b></a></p>

Carrying a shape along with the flow is the simplest job a CFD code does. The exact solution of the advection equation

$$\frac{\partial c}{\partial t} + \mathbf{u}\cdot\nabla c = 0$$

moves the shape without changing it. On a grid, every scheme changes it: it smears the shape, makes it ring, or
both. This episode puts five standard finite-volume schemes through the same test.

## What the video shows

A slotted disk (Zalesak, 1979) is carried once around a circle by a solid-body rotation, with five schemes on the
same 100 × 100 grid and the same time step. Each panel turns with the disk, so the exact shape (dashed outline) stays
still and every change you see is numerical error. Below each panel, a cut across the slot compares the scheme's
profile with the exact one. The concentration starts at 1 inside the disk and 0 outside; values below 0 (blue) or
above 1 (pink) are impossible for a concentration.

| Scheme | Order (smooth data) | Range during the turn | Range after one turn | Error after one turn* |
|---|---|---|---|---|
| Upwind | 1 | 0 to 1 | 0 to 0.58 | 1.09 |
| Lax–Wendroff | 2 | −0.42 to 1.47 | −0.42 to 1.26 | 0.80 |
| Limiter: minmod (not in the video) | ≈ 2 | 0 to 1 | 0 to 0.80 | 0.62 |
| Limiter: van Leer | ≈ 2 | 0 to 1 | 0 to 0.95 | 0.43 |
| Limiter: superbee | ≈ 2 | 0 to 1 | 0 to 0.999 | 0.19 |
| WENO5 | 5 | −0.047 to 1.039 | −0.0003 to 1.008 | 0.28 |

\* Sum of |c − c_exact| over the grid, divided by the disk's mass (`results/checks.json`, `disk_100`).

- **Upwind** never makes wiggles, but it blurs the disk. Its leading error acts like an extra diffusivity
  D = uΔx(1 − C)/2, with C = uΔt/Δx the Courant number: numerical diffusion.
- **Lax–Wendroff** keeps fronts sharper, but its leading error is dispersive: it rings, giving negative
  concentrations and more than was ever put in.
- **Flux limiters** blend the two: Lax–Wendroff where the solution is smooth, upwind at jumps and extremes. They
  never create new extremes, but they also flatten smooth peaks.
- **WENO5** weights three candidate stencils by how smooth the data is on each; a stencil that crosses a jump gets
  almost no weight. Fifth order where the solution is smooth, with small overshoots at jumps.

### Why there is no free lunch

Godunov (1959) proved that a linear scheme that creates no new extremes (a monotone scheme) is at most first-order
accurate for linear advection. Limiters and WENO get around the theorem by being nonlinear: their coefficients depend
on the solution itself (Toro, 2026, Sect. 3).

## Why it matters

- A plume, a mixing layer or a thermal front that looks spread out may be the scheme, not the physics. Numerical
  diffusion is proportional to the cell size, so a front that keeps sharpening as the grid is refined is a warning
  sign.
- A concentration below zero or a temperature above the hottest wall can be the signature of a higher-order scheme
  without a limiter.

## Model and method

| | |
|---|---|
| Equation | linear advection, explicit finite volume, periodic grid |
| 1D tests | sine wave (order of accuracy); square pulse, Gaussian and triangle (profile test, 200 cells, C = 0.5, five laps) |
| 2D test | slotted disk, radius 15 centred at (50, 75), slot 5 wide and 25 deep, in the 100 × 100 square, 1 cell per unit; solid-body rotation about (50, 50), 628 steps per turn (C ≤ 0.5 in the square). The grid is padded by 25 cells per side so smeared material never reaches the periodic edge |
| 2D splitting | each step is an x sweep and a y sweep, in alternating order; every row is a 1D problem with its own Courant number |
| Upwind | F = u c_i (u > 0) |
| Lax–Wendroff | F = u [c_i + (1 − C)/2 (c_{i+1} − c_i)] |
| Limiters | Sweby's form F = u [c_i + (1 − C)/2 φ(r)(c_{i+1} − c_i)], r = (c_i − c_{i−1})/(c_{i+1} − c_i); minmod, van Leer, superbee |
| WENO5 | Jiang–Shu reconstruction (linear weights 1/10, 6/10, 3/10; ε = 10⁻⁶), third-order SSP Runge–Kutta in time |

The 2D disk dimensions match the descriptions in Lyras & Lee (2021, Sect. 3.3) and Pirozzoli et al. (2019,
Sect. 3.2), scaled by 100.

## Validation

<p align="center">
  <img src="media/profile_check.png" width="680" alt="Top: square, Gaussian and triangle after five laps for the five schemes. Bottom: error against grid size on a sine wave with orders 0.99, 2.00, 1.97, 2.19 and 5.00">
</p>

`checks.py` → `results/checks.json`:

1. **Modified equation** (Gaussian σ = 0.03, 400 cells, C = 0.5): the variance of an upwind-advected Gaussian grows
   at 2D = uΔx(1 − C), to a relative 4e-13. Upwind is exactly a random walk, c_i ← (1 − C) c_i + C c_{i−1}, whose
   variance grows by C(1 − C)Δx² per step. Lax–Wendroff adds no variance: its error is dispersive.
2. **Order of accuracy** (sine wave, one lap, 20 → 640 cells): upwind 0.99, Lax–Wendroff 2.00; limiters 1.92 (minmod),
   2.19 (van Leer), 1.97 (superbee) in the average error but 1.31, 1.44, 1.26 in the largest error (limiters lose accuracy
   at smooth extrema, Shu 1997); WENO5 5.00 (time step ∝ Δx^(5/3) so the Runge–Kutta error stays below the spatial one).
3. **New extremes** (profile test, five laps): exact range 0 to 1. Upwind 0.24 to 0.64; Lax–Wendroff −0.241 to
   1.266; minmod 0.007 to 0.981; van Leer and superbee 0 to 1.000; WENO5 −0.001 to 1.001. Gaussian peak (exact 1):
   upwind 0.35, Lax–Wendroff 0.80, minmod 0.57, van Leer 0.76, superbee 0.92, WENO5 0.97. Square-edge width (10–90 %):
   exact 0.8 cells, superbee 2.8, WENO5 7.5, van Leer 10.0, minmod 17.7, Lax–Wendroff 22.
4. **Total variation**: the largest growth over any single step is exactly 0 for upwind and the three limiters
   (they are TVD); Lax–Wendroff 0.53; WENO5 0.023 (not TVD, essentially non-oscillatory).
5. **2D disk, one turn**: mass change ≤ 5e-14 (relative) for every scheme; largest value within 3 cells of the grid
   edge ≤ 2e-4 (upwind) and far smaller for the rest. A first run without padding let upwind material reach the
   periodic edge (0.09), but changed the results by under 0.3 %.

`split_check.py` → `results/split_check.json` (smooth Gaussian hump, width 5, one turn, grids 50, 100, 200): the 2D
solver converges at order 2.01 (Lax–Wendroff), 2.03 (van Leer) and 4.5 (WENO5) between the two finest grids, with mass
kept to 1e-13. Upwind (0.41 → 0.55) is still far from its asymptotic order on these grids.

## Run it

```bash
python checks.py --out run                                    # checks 1–5 -> run/checks.json (about 20 s)
python split_check.py --out run                               # 2D splitting check -> run/split_check.json (about 45 s)
python frames.py --out run_video                              # one turn per scheme, 315 frames each (~60 MB)
python render.py --data run_video --media media               # 1080×1080 video and cover
python validation.py --run run --media media                  # first-comment figure
```

## Limits

- Linear advection with a known velocity: no coupling to the flow; nonlinear fluxes and shocks are not tested.
- A uniform Cartesian grid and dimensional splitting; unstructured and implicit codes have their own versions of
  the same trade-off.
- One turn only, on one grid (100 × 100) in 2D.

## References

- S. K. Godunov (1959). A finite difference method for the computation of discontinuous solutions of the equations of
  fluid dynamics (title as given by Toro). *Mat. Sb.* 47, as stated in Toro (2026), Sect. 3.1.
- E. F. Toro (2026). Philip L. Roe, the British Scientist. The Cranfield Years and Beyond.
  [arXiv:2610.14087](https://arxiv.org/abs/2610.14087)
- S. T. Zalesak (1979). Fully multidimensional flux-corrected transport algorithms for fluids. *J. Comput. Phys.* 31,
  335–362. [doi:10.1016/0021-9991(79)90051-2](https://doi.org/10.1016/0021-9991(79)90051-2)
- C.-W. Shu (1997). Essentially non-oscillatory and weighted essentially non-oscillatory schemes for hyperbolic
  conservation laws. ICASE Report 97-65 (NASA CR-97-206253).
- K. G. Lyras, J. Lee (2021). A finite volume coupled level set and volume of fluid method with a mass conservation
  step for simulating two-phase flows. [arXiv:2110.02336](https://arxiv.org/abs/2110.02336)
- S. Pirozzoli, S. Di Giorgio, A. Iafrati (2019). On algebraic TVD-VOF methods for tracking material interfaces.
  [arXiv:1903.11949](https://arxiv.org/abs/1903.11949)
