# Nº 11 · Nanofluids: anomalous or arranged?

<p align="center">
  <img src="media/cover.png" width="560" alt="Three periodic cells with the same particles, 60 times more conductive than the fluid, at 10 % of the area: dispersed, clustered and in chains. Colour shows where more heat flows than through the plain fluid (red) or less (blue); dark lines are heat paths. Below, the gain in conductivity against the share of particles for the three arrangements, with Maxwell's prediction as a dashed line">
</p>

<p align="center"><a href="media/video.mp4"><b>▶ Watch the video (MP4, 12 s)</b></a></p>

Early nanofluid papers reported conductivity gains far beyond what Maxwell's classical theory allows. The International
Nanofluid Property Benchmark Exercise (Buongiorno et al. 2009) sent identical samples to 34 organizations and found the
data in good agreement with classical effective-medium theory: no anomalous enhancement in the samples tested.

This episode shows what classical conduction alone does with the same particles in different arrangements. Steady heat
conduction is solved in a periodic 2D cell with 30 circular particles, 60 times more conductive than the fluid, dispersed,
clustered or lined up in chains, and the effective conductivity is compared with Maxwell's formula and the
Hashin–Shtrikman bounds.

## What the video shows

- **Cells:** a periodic square cell, hot side on the left (red bar), cold side on the right (blue bar); the top and
  bottom are periodic. The same amount of particles in each cell; only where they sit changes.
- **Colour:** the heat flux, relative to the flux through the plain fluid, on a log scale: red where more heat flows,
  blue where less, white where it is the same.
- **Lines:** contours of the heat function H (∂H/∂y = q_x, ∂H/∂x = −q_y), so they follow the heat flux, with equal heat
  between neighbouring lines.
- **Motion:** the dispersed and clustered cells stay fixed; in the third cell the particles of the dispersed arrangement
  drift into the chain arrangement. Each of the 61 steps is its own steady solution (`conduct.py morph`); the video
  blends the rendered images between steps. As the chain series appears, the chart reaches the cover.
- **Chart:** gain in conductivity over the fluid against the share of the area, mean and spread of five arrangements;
  dashed: the 2D Maxwell formula.
- **Type:** labels in Jost, notes in Fraunces Text italic, equations and numbers in Computer Modern.

### Results

Particles 60 times more conductive than the fluid, 30 per cell, five arrangements per point, 24 cells per particle
diameter. Conductivity of the mixture over that of the fluid, mean ± standard deviation:

| share of the area | Maxwell 2D (lower bound) | dispersed | clustered (mean of x, y) | chains, along the heat flow | chains, across | upper bound |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2 % | 1.0395 | 1.0400 ± 0.0005 | 1.0608 | 1.150 ± 0.021 | 1.032 ± 0.003 | 1.606 |
| 5 % | 1.1016 | 1.1028 ± 0.0014 | 1.1607 | 1.434 ± 0.139 | 1.084 ± 0.011 | 2.537 |
| 10 % | 1.2142 | 1.2206 ± 0.0022 | 1.3528 | 1.937 ± 0.144 | 1.189 ± 0.019 | 4.154 |

- Dispersed particles follow Maxwell's formula (within 0.6 % of the conductivity at 10 %).
- Clustered, the same particles give about 1.6 times Maxwell's gain; in chains along the heat flow about 4.4 times; the
  same chains across the flow give less than Maxwell.
- Every case lies between the 2D Hashin–Shtrikman bounds, which hold for any arrangement.
- **Contact matters.** For the chain arrangement of the video (seed 0, 10 %), touching neighbours give 1.893; keeping a
  fluid gap of 1 % of a diameter between them gives 1.764 (1.733 on a grid twice as fine), and 2 % gives 1.672. The thin
  fluid gaps carry most of the resistance.

**Why.** A conductive particle helps only if heat can get into it and out again. Wrapped in fluid, each particle is in
series with the fluid around it, and that fluid sets the limit. Along a chain, heat passes from particle to particle and
the fluid barely enters its path. Across the flow, a chain is a short bridge that leads nowhere, and the heat still has
to cross wide bands of plain fluid.

### The 2009 benchmark against Maxwell

Measured conductivity over the base fluid (Buongiorno et al. 2009, Table VI, sample average ± standard error), against
the 3D Maxwell formula computed here from the inputs of Table VII (`results/inpbe_maxwell.json`):

| sample | measured | Maxwell 3D (here) | Maxwell, Table VI |
|---|:--:|:--:|:--:|
| alumina, 1 vol % in PAO | 1.039 ± 0.003 | 1.0299 | 1.030 |
| alumina, 3 vol % in PAO | 1.121 ± 0.004 | 1.0915 | 1.092 |
| gold, 0.001 vol % in water | 1.007 ± 0.003 | 1.0000 | 1.000 |
| silica, 31 vol % in water | 1.204 ± 0.010 | 1.3141 | 1.312 |
| Mn–Zn ferrite, 0.17 vol % in water | 1.003 ± 0.008 | 1.0037 | 1.004 |

The recomputed values reproduce the paper's column (silica: 32 vol % in Table VII against 31 % nominal). The 2D
simulations are not compared with these numbers directly: cylinders and area fractions are not spheres and volume
fractions.

## Model and method

| | |
|---|---|
| Problem | div(k grad T) = 0 in a periodic unit cell, T = −x + θ with θ periodic; k = k_p in the particles, k_f elsewhere; k_p/k_f = 60 |
| Output | k_eff/k_f = mean heat flux along x (and along y, by solving with the axes swapped) |
| Scheme | finite volumes, N × N cells, sparse direct solve (SuperLU); face conductivities from a fine image of the particles (8 × 8 pixels per cell): series (harmonic) mean along the line between two cell centres, parallel (arithmetic) mean across |
| Grid | 24 cells per particle diameter (N = 368 at 10 %) |
| Arrangements | 30 particles per cell. Dispersed: random sequential placement, centres at least 2.5 radii apart. Clustered: three aggregates, each particle added touching a random member of its aggregate. Chains: the same growth, with the new particle placed along ±x (angle spread 0.35 rad). Seeds 0–4 |
| Bounds | lower: 2D Maxwell (Maxwell Garnett), (1 + βf)/(1 − βf), β = (R − 1)/(R + 1); upper: the same formula with the roles of particle and fluid exchanged (Hashin–Shtrikman, 2D) |
| Video steps | each particle is paired with one in the chain arrangement (minimum total travel, periodic), moves along the shortest path with an ease-in-out, and overlaps are pushed apart; the gap kept between neighbours closes as the motion ends |

## Validation

<p align="center">
  <img src="media/checks.png" width="680" alt="Top left: error of the solver against the exact multipole solution for a square array, falling below 1 % at 64 cells per diameter for six cases. Top right: every suspension run between the lower and upper bounds. Bottom left: the 2009 benchmark measurements against Maxwell's formula. Bottom right: other checks">
</p>

1. **Square array against the exact solution:** Rayleigh's multipole method, computed here with the square-lattice sums
   (S₄ = 3.151211, S₈ = 4.255773, as in Godin 2012). Error at 8 / 16 / 32 / 64 cells per diameter:

   | particles / fluid, share | 8 | 16 | 32 | 64 |
   |---|:--:|:--:|:--:|:--:|
   | 10, 5 % | +0.11 % | +0.06 % | +0.04 % | +0.02 % |
   | 60, 5 % | +0.40 % | +0.20 % | +0.13 % | +0.06 % |
   | 10, 20 % | +0.41 % | +0.19 % | +0.13 % | +0.07 % |
   | 60, 20 % | +1.53 % | +0.60 % | +0.41 % | +0.22 % |
   | 10, 50 % | +0.34 % | +0.40 % | +0.24 % | +0.14 % |
   | 60, 50 % | +2.99 % | +1.85 % | +1.25 % | +0.60 % |

2. **Single particle** (1 % of the area, 64 cells per diameter) against Maxwell: +0.004 % (ratio 10), +0.012 % (60).
3. **Energy balance:** imbalance of the discrete equations ≤ 5.4e-11 of the mean flux; the flux through every column is
   the same to 1e-11.
4. **Keller reciprocity** for the square array, k(R) · k(1/R) = 1: 0.9996 to 0.9923 (worst at 50 %, ratio 60).
5. **Grid:** seed 0 at 5 %, 24 against 48 cells per diameter: change 0.07 % (dispersed), 0.12 % (clustered), 0.22 %
   (chains).
6. **Benchmark inputs:** the 3D Maxwell formula from Table VII reproduces the Maxwell column of Table VI (above).

## Run it

```bash
python conduct.py check --out run                       # checks 1-4, under a minute
python conduct.py suspensions --workers 12 --out run    # 45 cases, about 3 min on 12 processes (largest 95 s)
python conduct.py fields --out run                      # fields for the cover
python conduct.py morph --workers 12 --out run          # 61 video steps, about 20 s on 12 processes
python conduct.py contact --out run                     # touching chains and small gaps, two grids, about 1 min
python render.py --data run --layout A --out media/cover.png
python video.py --data run --out media/video.mp4
python validation.py --data run --out media/checks.png  # first-comment figure
```

`results/` holds the summaries: `checks.json`, `suspensions.json` (every case with its particle centres),
`inpbe_maxwell.json`, `morph_summary.json` and `contact_gap.json`. `validation.py --data results` redraws the
first-comment figure from them. The fields (`field_*.npz`, `morph/morph_*.npz`, used by `render.py` and `video.py`)
are not stored; the run commands above regenerate them.

## Limits

- 2D: cylinders and area fractions, not spheres and volume fractions. The trends carry over; the numbers do not.
- Perfect contact and no interfacial (Kapitza) resistance between particle and fluid; both would lower the gains.
- The arrangements are built by hand, not grown from colloid physics; the chains are aligned by construction.
- One conductivity ratio (60, with 10 for the square-array check), and 30 particles per cell.
- The benchmark itself covered a limited set of fluids: one metallic sample at very low loading, and no temperature
  effect (Buongiorno et al. 2009, Sec. V).

## References

- J. Buongiorno et al. (2009). A benchmark study on the thermal conductivity of nanofluids. *J. Appl. Phys.* 106,
  094312. [doi:10.1063/1.3245330](https://doi.org/10.1063/1.3245330)
- E. Tuncer, Y. V. Serdyuk, S. M. Gubanski. Dielectric mixtures: electrical properties and modeling. 2D
  Hashin–Shtrikman bounds, eq. 39. [arXiv:cond-mat/0111254](https://arxiv.org/abs/cond-mat/0111254)
- Y. A. Godin (2012). The effective conductivity of a periodic lattice of circular inclusions.
  [arXiv:1201.1419](https://arxiv.org/abs/1201.1419) (square-lattice sums).
- W. T. Perrins, D. R. McKenzie, R. C. McPhedran (1979). Transport properties of regular arrays of cylinders.
  *Proc. R. Soc. A* 369, 207–225. [doi:10.1098/rspa.1979.0160](https://doi.org/10.1098/rspa.1979.0160)
- P. Keblinski, S. R. Phillpot, S. U. S. Choi, J. A. Eastman (2002). Mechanisms of heat flow in suspensions of
  nano-sized particles (nanofluids). *Int. J. Heat Mass Transfer* 45, 855–863.
  [doi:10.1016/S0017-9310(01)00175-2](https://doi.org/10.1016/S0017-9310(01)00175-2)
