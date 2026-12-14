# Nº 10 · Is your mesh fine enough?

<p align="center">
  <img src="media/cover.png" width="560" alt="Lid-driven square cavity at Re = 1000 on a 384 by 384 mesh, with one large vortex and two small corner eddies; three round lenses show the corner where the lid meets the wall on 64, 128 and 384 cells; below, the strength of the main vortex against the number of cells, with the error band from each set of three meshes and the exact answer as a dashed line">
</p>

<p align="center"><a href="media/grid_convergence.mp4"><b>▶ Watch the video (MP4, 15 s)</b></a></p>

"Grid independent" often means that two meshes gave nearly the same answer. This episode tests what that is worth on a
flow whose answer is known to seven digits: the lid-driven square cavity at Re = 1000, against the spectral solution of
Botella & Peyret (1998). The same flow is solved on six meshes and the grid convergence index (GCI) is computed for
every set of three, following the ASME procedure of Celik et al. (2008).

## What the video shows

- **Cavity:** a square box of fluid whose lid (top edge, copper) slides to the right. The lid drags the fluid round in
  one large clockwise vortex; two small eddies turn the other way in the lower corners (blue lines). Colour is the
  speed, from still (dark violet) to the lid speed (pale gold); white lines are streamfunction contours at fixed
  levels, with arrowheads along the flow; the cross marks the centre of the main vortex on that mesh.
- **Meshes:** the video steps through 64, 96, 128, 192, 256 and 384 cells across. On 64 to 128 cells the mesh is drawn
  faintly over the flow.
- **Lenses:** the corner where the lid meets the right-hand wall, cell by cell (no smoothing), on 64, 128 and 384
  cells. The lens of the mesh being shown is ringed in copper.
- **Chart:** the strength of the main vortex (|ψ| at its centre, in units of lid speed × side) against the number of
  cells; for each set of three meshes, the GCI band on the finest of the three (blue: holds the exact answer; pink: just
  misses) and the extrapolated value (yellow diamond); the dashed line is the spectral answer 0.1189366.
- **Type:** labels in Jost, notes in Fraunces Text italic, equations and numbers in Computer Modern.

### Results

| cells across | 64 | 96 | 128 | 192 | 256 | 384 |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| \|ψ\| at the vortex centre | 0.1078515 | 0.1123987 | 0.1143268 | 0.1160350 | 0.1168169 | 0.1175565 |
| error against the spectral answer | −9.32 % | −5.50 % | −3.88 % | −2.44 % | −1.78 % | −1.16 % |
| vortex centre (x, y) | 0.5356, 0.5671 | 0.5306, 0.5655 | 0.5330, 0.5656 | 0.5321, 0.5653 | 0.5317, 0.5653 | 0.5313, 0.5652 |

Spectral answer (Botella & Peyret 1998, N = 160): 0.1189366 at (0.5308, 0.5652).

| meshes | measured order p | GCI (fine mesh) | true error (share of the fine value) | extrapolated value, error | band holds? | GCI with p = 2 |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| 64 / 96 / 128 | 1.46 | 4.02 % | 4.03 % | 0.1180067, 0.78 % | just misses (by 9.9e-6) | 2.71 % |
| 96 / 128 / 192 | 1.36 | 2.51 % | 2.50 % | 0.1183625, 0.48 % | yes (by 0.007 points) | 1.47 % |
| 128 / 192 / 256 | 1.25 | 1.93 % | 1.81 % | 0.1186241, 0.26 % | yes | 1.08 % |
| 192 / 256 / 384 | 1.16 | 1.30 % | 1.17 % | 0.1187829, 0.13 % | yes | 0.63 % |

- The 256 and 384 meshes differ by 0.63 %, while the 384 result is 1.16 % off the exact answer: two meshes that agree
  do not show how far both still are from the answer.
- The GCI band holds the answer in three of four sets, with thin margins; the 1.25 safety factor is what carries it.
- With the textbook order p = 2 instead of the measured order, every band is smaller than the true error.
- Richardson extrapolation from 192 / 256 / 384 cells is 9 times closer to the answer than the 384 mesh itself.

**Why the order is low.** The scheme is formally second order, but the measured order is 1.46 falling to 1.16. Where
the moving lid meets a fixed side wall, the wall speed jumps from U to 0 at a single point; the velocity gradient there
is unbounded, every mesh smears the jump over a cell, and the error spreads into the whole flow. With a regularised lid,
u = 16 x²(1 − x)² U, which falls smoothly to zero at both corners (`--smooth`), the same solver gives p = 2.41
(64 / 96 / 128) and 2.60 (96 / 128 / 192).

## Model and method

| | |
|---|---|
| Flow | square cavity, side L, lid speed U along +x; Re = UL/ν = 1000; steady |
| Scheme | D2Q9 lattice Boltzmann, TRT collision (Λ = 1/4); half-way bounce-back walls; moving-wall bounce-back lid (Ladd 1994), corner links included in the lid |
| Speed | diffusive scaling U = 0.1 · 64/N (Mach 0.17 at 64 cells, 0.03 at 384), ν fixed (τ = 0.519); compressibility and grid errors shrink together |
| Steady state | relative change of \|ψ\|min below 1e-7 per lid pass (time L/U), three passes in a row; 141–161 passes |
| Quantity | ψ = ∫ u dy from the bottom wall; minimum and its position from a bicubic spline over the 9 × 9 nodes around the node minimum |
| GCI | Celik et al. (2008), Steps 1–5, eqs. 3–7: apparent order by fixed-point iteration, ψ_ext, e_a, e_ext, GCI_fine = 1.25 e_a / (r^p − 1) |
| Meshes | 64, 96, 128, 192, 256, 384 (refinement ratios 1.5 and 1.33, above the recommended 1.3). 32 cells diverged; 48 cells never settled below 1.7e-7 per pass and is left out |

## Validation

<p align="center">
  <img src="media/gci_check.png" width="680" alt="Top left: error of the vortex strength against cells, real lid near slope 1, smooth lid near slope 2. Top right: change per lid pass falling below 1e-7 on every mesh. Bottom: GCI with the measured order, GCI with order 2, and the true error for each set of three meshes">
</p>

1. **GCI routine:** `gci_triplet` reproduces Table 1 of Celik et al. (2008), all three columns (p 1.53 / 0.75 / 1.51,
   φ_ext 6.1685 / 10.8801 / 6.0269, GCI 2.2 / 1.1 / 0.5 %).
2. **Steady state** on every mesh: last change 5.6e-8 to 8.6e-8 per lid pass.
3. **Lid speed (Mach number):** 64 cells at U = 0.1 / 0.05 / 0.025: 0.1078515 / 0.1078387 / 0.1078334, a spread of
   0.017 % against a grid error of 9.3 %.
4. **Reference:** the sequence converges to the spectral value from below; at 384 cells the vortex centre is within
   0.0005 L. For comparison, the second-order finite-difference solutions of Erturk et al. are 0.13 % short at 601 cells.
5. **Corner singularity:** the smooth-lid runs (results/smooth_lid) recover an order above 2.

## Run it

```bash
python cavity_lbm.py run --N 64 96 128 192 256 384 --out run          # about 50 min in all (384: 34 min)
python cavity_lbm.py run --N 64 --U0 0.05 --tag _U05 --out run         # lid-speed check
python cavity_lbm.py run --N 64 --U0 0.025 --tag _U025 --out run
python cavity_lbm.py gci --out run
python cavity_lbm.py run --smooth --N 64 96 128 192 --out run_smooth  # regularised lid, about 7 min
python cavity_lbm.py gci --out run_smooth
python render.py --data run --smooth run_smooth --video media/grid_convergence.mp4 --out media/cover.png
python validation.py --data run --smooth run_smooth --media media      # first-comment figure
```

`results/sharp_lid` holds every run summary, with the convergence history, and the GCI table; `results/smooth_lid`
the smooth-lid summaries and GCI table. `validation.py --data results/sharp_lid --smooth results/smooth_lid` redraws
the first-comment figure from them. The velocity and streamfunction fields (`cavity_N*.npz`, used by `render.py`) are
not stored; the run commands above regenerate them.

## Limits

- One quantity (the strength of the main vortex), one steady 2D flow, one solver. Other quantities, such as wall shear
  near the corners, converge differently.
- The measured order is still falling at 384 cells, so these meshes are not yet in the asymptotic range; the GCI
  assumes they are.
- At the two lid corners the links into the corner take the lid speed; other corner treatments were not tested.

## References

- I. B. Celik, U. Ghia, P. J. Roache, C. J. Freitas, H. Coleman, P. E. Raad (2008). Procedure for estimation and
  reporting of uncertainty due to discretization in CFD applications. *J. Fluids Eng.* 130, 078001.
  [doi:10.1115/1.2960953](https://doi.org/10.1115/1.2960953)
- O. Botella, R. Peyret (1998). Benchmark spectral results on the lid-driven cavity flow. *Comput. Fluids* 27,
  421–433. [doi:10.1016/S0045-7930(98)00002-4](https://doi.org/10.1016/S0045-7930(98)00002-4)
- E. Erturk, T. C. Corke, C. Gökçöl. Numerical solutions of 2-D steady incompressible driven cavity flow at high
  Reynolds numbers. [arXiv:cs/0411047](https://arxiv.org/abs/cs/0411047) (Table 1 tabulates the values above).
- A. J. C. Ladd (1994). Numerical simulations of particulate suspensions via a discretized Boltzmann equation.
  Part 1. Theoretical foundation. *J. Fluid Mech.* 271, 285–309.
- T. Krüger et al. (2017). *The Lattice Boltzmann Method: Principles and Practice*. Springer.
