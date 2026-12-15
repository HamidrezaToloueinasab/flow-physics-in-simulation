# Nº 09 · What happens behind a narrowing?

<p align="center">
  <img src="media/cover.png" width="560" alt="Pulsing flow through a channel narrowed by half: blood as a simple fluid (top) and as a shear-thinning fluid (middle), with recirculation loops behind the narrowing and the wall coloured by the direction of the wall shear; below, a chart of the share of each beat with backward wall shear along the wall">
</p>

<p align="center"><a href="media/narrowed_artery.mp4"><b>▶ Watch the video (MP4, 12 s)</b></a></p>

Plaque in arteries does not grow evenly: it favours spots where the wall shear stress, the drag of the flowing blood on
the vessel wall, is low and changes direction during the beat (Ku et al. 1985; Malek et al. 1999). One such spot is
just behind a narrowing. This episode simulates pulsing flow through a vessel narrowed by half and compares two models
of blood: a simple (Newtonian) fluid, and blood that thins under shear (Carreau model).

## What the video shows

Three heartbeats in slow motion (the last of five computed beats, repeated). The vessel is a 2D channel of width D;
both walls carry a smooth cosine bump, one width long, that closes half the width at the throat. Physical scale:
D = 5 mm, mean speed 0.1 m/s, 72 beats per minute.

- **Top, simple fluid:** constant viscosity μ∞ = 3.5 mPa s.
- **Middle, shear-thinning blood:** Carreau model with the Cho & Kensey (1991) parameters. The local viscosity ranges
  from 1.05 to 16 times μ∞: thick where the blood moves slowly, thin in the jet.
- **Flow:** colour is the speed, from still (dark violet) to 3.6 times the mean speed (pale gold), with soft relief
  shading and a glow on the jet. Lines are streamfunction contours at a fixed spacing of 0.06 U D (closer lines mean
  faster flow), plus five fixed levels inside each recirculation zone, drawn brighter with a soft glow; arrowheads point along the
  local velocity, on both legs of each loop. The streamfunction is smoothed over about one cell and upsampled 3×
  (cubic) before contouring.
- **Vessel wall:** fixed texture; its edge is coloured by the local wall shear stress, blue forwards, pink backwards.
- **Clock:** the inflow over one beat, U (1 + 0.6 cos ωt), with the current moment.
- **Chart:** for each point on the lower wall, the share of the beat during which the wall shear points backwards
  (wall shear taken linear between the 96 frames of the beat), with the points where it drops below a quarter of
  the beat. Crisp lines over a soft gradient fill.
- **Type:** labels in Jost, notes in Fraunces Text italic, equations and numbers in Computer Modern.

Why the flow turns back: through the throat the blood speeds up into a jet. Behind it the vessel widens, the flow slows
and the pressure rises again; the slow blood next to the wall cannot move against that rising pressure, so it stalls
and turns back. While the inflow is slowing down (the first half of each beat here) the pressure rises faster still and
the recirculation zones grow.

### Results (128 cells across, last beat, lower wall)

| | simple fluid | shear-thinning |
|---|:--:|:--:|
| backward wall shear during ≥ ¼ of the beat | 0.38 – 4.89 D | 0.41 – 2.63 D |
| largest share of the beat with backward shear | 81 % (at 0.7 D) | 73 % (at 0.7 D) |
| share of the beat with backward shear, 10 D and 20 D downstream | 13.3 %, 11.9 % | 0, 0 |
| last point with any backward shear | end of the domain (25 D) | 3.59 D |
| beat-averaged wall shear at the throat | 3.01 Pa | 3.30 Pa |
| beat-averaged wall shear far upstream | 0.42 Pa | 0.58 Pa |

The shear-thinning model gives higher beat-averaged wall shear at every point of the wall (by 7.5 % or more), and the
zone of frequent backward shear is about half as long. With the simple fluid the flow far downstream has not recovered
its normal profile: the thin layer next to the wall still reverses whenever the inflow slows (at 12 D the transverse
velocity is below 0.003 U, so these are not passing vortices). In a straight channel the exact Womersley solution never
reverses at the wall at this amplitude (minimum 0.63 μU/D).

### How much depends on the zero-shear viscosity μ0

Added after a reader's question. Three Carreau runs on 96 cells with μ0 halved, as above, and doubled; λ, n and μ∞ are
unchanged.

| | backward wall shear during ≥ ¼ of the beat | last point with any backward shear | median viscosity in the backflow |
|---|:--:|:--:|:--:|
| simple fluid | 0.37 – 4.90 D | end of the domain | μ∞ |
| μ0 = 0.028 Pa s (halved) | 0.39 – 3.45 D | 6.95 D | 1.5 μ∞ |
| μ0 = 0.056 Pa s (Cho & Kensey) | 0.41 – 2.63 D | 3.59 D | 2.3 μ∞ |
| μ0 = 0.112 Pa s (doubled) | 0.45 – 1.86 D | 2.00 D | 4.5 μ∞ |

A factor of 2 in μ0 moves the end of the zone by about 30 %. The shear-thinning model shortens the zone in every case,
but by how much depends on μ0: the simple fluid's zone reaches 1.4, 1.9 and 2.6 times as far. The plateau itself is
rarely reached: at the Cho & Kensey value only 0.6 % of the backward-flowing region (by area and time, 128 cells) is
above 15 μ∞. At any given shear rate the extra viscosity μ − μ∞ is proportional to μ0 − μ∞, so μ0 matters well before
the plateau.

## Why it matters

- Where a model predicts low, back-and-forth wall shear is where it predicts disease risk. In this case the
  constant-viscosity model stretches that zone nearly twice as far downstream (1.4 to 2.6 times for μ0 halved or
  doubled).
- The choice of blood model has a visible effect at artery scale, not only in small vessels. Cho & Kensey (1991) also
  found higher wall shear with non-Newtonian blood in regions of recirculation.

## Model and method

| | |
|---|---|
| Geometry | 2D channel, width D; cosine bump on both walls over \|x − xc\| ≤ D, closing half the width at the throat (s = 0.5); 8 D upstream, 25 D downstream |
| Flow | Re = ρUD/μ∞ = 150 on the mean speed; Womersley number (D/2)√(ω/ν∞) = 3.76; inflow U (1 + 0.6 cos ωt), exact planar Womersley profile |
| Blood | Carreau: μ/μ∞ = 1 + (μ0/μ∞ − 1)[1 + (λγ̇)²]^((n−1)/2), μ0 = 0.056 Pa s, μ∞ = 0.0035 Pa s, λ = 3.313 s, n = 0.3568 (Cho & Kensey 1991); Carreau number λU/D = 66 |
| Scheme | D2Q9 lattice Boltzmann, TRT collision (Λ = 1/4); local viscosity from the non-equilibrium stress |
| Walls | interpolated bounce-back (Bouzidi et al. 2001, linear) with exact distances to the curved wall |
| Inlet / outlet | moving-wall bounce-back with the Womersley profile; density 1 by anti-bounce-back behind an absorbing layer (last 3 D) |
| Wall shear | traction 2μ S·n along the wall, at the first two fluid nodes, extrapolated to the wall |
| Runs | 64, 96, 128 cells across; lattice speed 0.025; 5 beats from rest (inflow ramped over the first quarter beat); the last beat is recorded (96 frames) |

## Validation

<p align="center">
  <img src="media/artery_check.png" width="680" alt="Top left: velocity profiles of pulsing flow in a straight channel at eight moments, simulation points on the exact Womersley lines. Top right: error of the steady channel profile falling at second order for the simple fluid and two Carreau cases. Bottom: share of the beat with backward wall shear on 64, 96 and 128 cells, which overlap, and for shear-thinning blood">
</p>

1. **Steady straight channel** (`sten_lbm.py channel`, body-force driven, periodic): L2 error of the velocity profile
   against the exact solution on 16 / 32 / 64 cells: Newtonian (Re 10) 1.3e-3 / 3.3e-4 / 8.1e-5, order 2.00;
   Carreau Cu = 1 (Re 50) 3.1e-3 / 7.8e-4 / 2.0e-4, order 2.00; Carreau Cu = 138: 7.9e-4 / 1.7e-4 / 4.4e-5.
2. **Pulsing straight channel against Womersley** (`sten_lbm.py womersley`, α = 3.76, amplitude 0.6, 10 periods):
   largest error over the last period, as a share of the peak speed, 8.6e-4 (32 cells) and 2.4e-4 (64 cells).
3. **Wall shear stress**: steady channel, both walls, 6μU/D to 0.008 %.
4. **Separated flow, backward-facing step at Re = 800** (`sten_lbm.py step`, 128 cells across the outlet channel)
   against Gartling (1990), values as tabulated in arXiv:2511.18820, Table 3: lower-wall reattachment x1 = 6.03 H
   (6.10, −1.1 %), upper-wall separation x2 = 4.77 H (4.85, −1.7 %), upper-wall reattachment x3 = 11.29 H (10.48,
   +7.7 %). x3 is unchanged with a 30 H domain (11.29) and with half the lattice speed (11.27). **The x3 discrepancy is
   not resolved**; it lies outside the published spread (about 10.15–10.49). The stenosis runs are at Re = 150.
5. **Grid study of the narrowed vessel**, simple fluid, 64 / 96 / 128 cells:

   | quantity (lower wall, last beat) | 64 | 96 | 128 | GCI (128) |
   |---|:--:|:--:|:--:|:--:|
   | beat-averaged wall shear at the throat, Pa | 2.967 | 3.002 | 3.011 | 0.3 % |
   | peak of the beat-averaged wall shear, Pa | 3.894 | 3.782 | 3.734 | 3.2 % |
   | backward shear ≥ ¼ beat, from – to, D | 0.38 – 4.91 | 0.38 – 4.90 | 0.38 – 4.89 | |
   | beat-averaged wall shear far upstream, Pa | 0.421 | 0.420 | 0.419 | |

   The far-upstream value matches the steady Poiseuille wall shear 6μU/D = 0.420 Pa. The peak *instantaneous* wall
   shear is not grid converged (7.55, 7.30, 7.14 Pa) and is not quoted.
6. **Mass**: beat-averaged flux after the throat equals the inlet flux to within 0.06 % (64 cells) and 0.03 %
   (128 cells). Beat-to-beat change in the peak wall shear between beats 4 and 5: below 0.01 %.

## Run it

```bash
python sten_lbm.py channel --grids 16 32 64 --Re 10 --out run                            # check 1, Newtonian (seconds)
python sten_lbm.py channel --grids 16 32 64 --Re 50 --Cu 1 --out run                     # check 1, Carreau
python sten_lbm.py womersley --grids 32 64 --cycles 10 --out run                         # check 2 (several minutes)
python sten_lbm.py step --grids 128 --out run                                            # check 4 (about 25 min)
for N in 64 96 128; do python sten_lbm.py pulse --N $N --out run; done                   # 3, 9, 23 min
python sten_lbm.py pulse --N 128 --carreau --out run                                     # 25 min
for c in "0.028 half" "0.056 ref" "0.112 double"; do set -- $c                           # effect of mu_0, 9 min each
  python sten_lbm.py pulse --N 96 --carreau --mu0 $1 --tag _mu0$2 --out run; done
python mu0_test.py --run run --out run/mu0_summary.json                                  # needs the 96-cell runs above
python render.py --data run --media media --style ember                                  # video and cover
python validation.py --run run --media media                                             # first-comment figure
```

`results/` holds the summaries of all runs, including `wall_summary.json` (share of the beat with backward wall shear
and beat-averaged wall shear along the lower wall, every run of the grid study) and `mu0_summary.json` (the μ0 table);
`validation.py --run results` redraws the figure from `wall_summary.json`. The frame files (`pulse_*.npz`, 18–73 MB
each) are not stored; regenerate them with the commands above.

## Limits

- 2D: a channel, not a tube. In a real artery the jet and the recirculation zone are three-dimensional, and at these
  speeds a 3D jet behind a severe narrowing can become unstable.
- A smooth sine-shaped inflow, not a measured heartbeat; rigid walls; one narrowing (50 %) at one Reynolds number.
- The Carreau model describes the steady shear-thinning of blood; it leaves out the time it takes red-cell aggregates
  to form and break up, and the yield stress. The length of the backward-shear zone is sensitive to μ0 (table above);
  λ and n were not varied.
- The separated-flow benchmark (check 4) is matched on two of three points; see above.

## References

- D. N. Ku, D. P. Giddens, C. K. Zarins, S. Glagov (1985). Pulsatile flow and atherosclerosis in the human carotid
  bifurcation. *Arteriosclerosis* 5, 293–302. [doi:10.1161/01.atv.5.3.293](https://doi.org/10.1161/01.atv.5.3.293)
- A. M. Malek, S. L. Alper, S. Izumo (1999). Hemodynamic shear stress and its role in atherosclerosis. *JAMA* 282,
  2035–2042. [doi:10.1001/jama.282.21.2035](https://doi.org/10.1001/jama.282.21.2035)
- Y. I. Cho, K. R. Kensey (1991). Effects of the non-Newtonian viscosity of blood on flows in a diseased arterial
  vessel. Part 1: Steady flows. *Biorheology* 28, 241–262. [doi:10.3233/bir-1991-283-415](https://doi.org/10.3233/bir-1991-283-415)
- O. K. Baskurt, H. J. Meiselman (2003). Blood rheology and hemodynamics. *Semin. Thromb. Hemost.* 29, 435–450.
  [doi:10.1055/s-2003-44551](https://doi.org/10.1055/s-2003-44551)
- J. R. Womersley (1955). Method for the calculation of velocity, rate of flow and viscous drag in arteries when the
  pressure gradient is known. *J. Physiol.* 127, 553–563. [doi:10.1113/jphysiol.1955.sp005276](https://doi.org/10.1113/jphysiol.1955.sp005276)
- M. Bouzidi, M. Firdaouss, P. Lallemand (2001). Momentum transfer of a Boltzmann-lattice fluid with boundaries.
  *Phys. Fluids* 13, 3452–3459.
- D. K. Gartling (1990). A test problem for outflow boundary conditions: flow over a backward-facing step.
  *Int. J. Numer. Methods Fluids* 11, 953–967.
- T. Krüger et al. (2017). *The Lattice Boltzmann Method: Principles and Practice*. Springer.
