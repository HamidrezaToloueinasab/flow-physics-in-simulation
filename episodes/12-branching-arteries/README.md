# Nº 12 · Why arteries branch the way they do

<p align="center">
  <img src="media/cover.png" width="560" alt="Three opened arteries that split into two branches, with branches that are too narrow (red walls: high wall shear stress), of Murray's size (cream: the same as in the parent) and too wide (blue: low). Red cells flow inside. Below, the energy cost against branch size, split into pumping the blood and maintaining the blood, lowest at 0.794 of the parent radius">
</p>

<p align="center"><a href="media/video.mp4"><b>▶ Watch the video (MP4, 14 s)</b></a></p>

A narrow vessel is hard to pump through; a wide one holds more blood, which the body has to maintain. Murray (1926)
minimised the sum of the two costs and found that flow should grow with the cube of the radius. At a junction this gives
r₀³ = r₁³ + r₂³, so two equal branches should have 2^(−1/3) = 0.794 times the radius of the parent.

Murray's argument uses straight pipes. This episode simulates the whole junction in 3D, with its bend and its split, for
seven branch sizes at the same flow, and asks where the lowest cost falls.

## What the video shows

- **Vessels:** three of the seven simulated junctions, cut open along the middle plane. Branch radius 0.6, 0.794 and 1.0
  of the parent's. Flow runs upwards.
- **Colour of the inner wall:** wall shear stress over that of the parent, log scale from 1/3 to 3.
- **Red cells:** they move along the simulated flow lines at the simulated speed, on one clock for all three vessels.
- **Chart:** energy cost against branch size, with the lowest total set to 100 %, split into pumping the blood and
  maintaining the blood.
- **Drawn, not simulated:** the thickness and layers of the wall, the tissue texture, and the size, tilt and tumbling of
  the cells. They are not to scale.
- **Type:** labels in Jost, notes in Fraunces Text italic, equations and numbers in Computer Modern.

### Results

Re = 30 in the parent. Extra cost is measured from the lowest point of a spline through the seven runs.

| branch / parent radius | extra cost | pumping power, 0.794 = 1 | blood volume, 0.794 = 1 | wall shear, branch / parent |
|:--:|:--:|:--:|:--:|:--:|
| 0.60 | +28.2 % | 2.43 | 0.70 | 2.314 |
| 0.70 | +5.0 % | 1.46 | 0.84 | 1.458 |
| 0.75 | +1.0 % | 1.18 | 0.93 | 1.184 |
| **0.794** | **0.0 %** | **1** | **1** | **1.000** |
| 0.85 | +1.1 % | 0.83 | 1.10 | 0.814 |
| 0.90 | +3.9 % | 0.72 | 1.20 | 0.686 |
| 1.00 | +12.8 % | 0.58 | 1.41 | 0.500 |

- **The junction hardly moves the optimum.** The lowest cost of the whole junction falls at 0.796 (0.795 to 0.797 when any
  one inner size is left out). For the straight parts alone it is 0.794, as Murray's formula requires once the solver is
  right.
- **Equal shear.** At Murray's size, parent and branches have the same wall shear stress. Narrow branches have more, wide
  ones less, as 1/(2r³).
- **The minimum is flat.** Between 0.75 and 0.85 the extra cost stays near 1 %.

The percentages belong to this geometry: 4 parent radii of parent and about 11 of each branch between the measuring planes.

### Do real arteries follow the rule?

Not exactly. A meta-analysis of 18 coronary studies (Taylor et al. 2024) gives a pooled flow–diameter exponent of 2.39
(95 % confidence interval 2.24–2.54) instead of 3, with large differences between studies (I² = 99 %). For two equal
branches this means a radius ratio of 2^(−1/2.39) = 0.748 (own conversion; 0.734 to 0.761 over the interval). In this
simulation that costs about 1.1 % more than the lowest point (1.9 % to 0.6 %).

## Model and method

| | |
|---|---|
| Geometry | symmetric Y-junction of round vessels, lengths in parent radii: parent 5, bend 6, straight branches 6, branch axes 2.6 from the middle plane; the radius changes over the first 2.5; the edge where the branches part is rounded |
| Flow | steady, laminar, Newtonian, rigid walls; Re = 30 (parent mean speed × diameter / viscosity); half the flow in each branch |
| Scheme | lattice Boltzmann, D3Q19, two relaxation times (Λ = 3/16), incompressible equilibrium, linearly interpolated bounce-back on the curved wall; a quarter of the junction with two symmetry planes; only fluid nodes are stored |
| Ends | inlet: Poiseuille profile; outlet: given pressure |
| Grid | 24 cells per parent radius; 32 for ratios 0.60, 0.70 and 0.794 (526,023 nodes at 0.794) |
| Pumping power | flow × pressure drop between planes 1 radius inside the ends, plus the small change in kinetic power |
| Cost | pumping power + b × vessel volume, with b from Murray's eq. 4 for the parent (pumping is half the upkeep of a straight vessel at its best size); b is a choice, not a measurement |

## Validation

<p align="center">
  <img src="media/checks.png" width="680" alt="Top left: error of pressure drop and wall shear in a straight pipe, falling to 0.02 % at 24 cells per radius. Top right: pumping power of the junction on five grids, within 0.4 % of the finest. Bottom left: wall shear ratio of the seven runs on the theoretical curve. Bottom right: other checks">
</p>

1. **Straight pipe against Poiseuille,** 8 / 12 / 16 / 24 cells per radius: pressure drop −0.73 / +0.12 / −0.13 /
   +0.02 %, wall shear −0.79 / −0.07 / −0.17 / −0.02 %.
2. **Grid,** ratio 0.794 on 8 to 32 cells per radius: pumping power 18.344 / 18.401 / 18.384 / 18.402 / 18.406 (last
   change 0.02 %). The coarse grids do not converge monotonically, so no grid convergence index is given.
3. **Flow in = flow out** within 0.1 % on the grids used. Interpolated walls do not conserve mass exactly; the loss falls
   quickly with the grid (`flow_balance.py`). At 24 cells the ratios 0.60 and 0.70 missed the 0.1 % limit (0.21 % and
   0.11 %), so both were repeated at 32.
4. **Pumping power = viscous dissipation** inside the vessel within 0.5 %.
5. **Wall shear,** branch over parent, against 1/(2r³): within 0.1 % for all seven sizes.

## Run it

```bash
python branch.py pipe --R 8 12 16 24                          # straight pipe, under a minute
python branch.py junction --R 8 12 16 24 32                   # ratio 0.794, grid study
python branch.py junction --ratio 0.6 0.7 --R 24 32
python branch.py junction --ratio 0.75 0.85 0.9 1.0 --R 24
python checks.py --data run                                   # summary, as in results/check_log.txt
python flow_balance.py run                                    # flow loss at the walls (needs the fields)
python video.py --data run --out media                        # video and cover, about 6 min on 18 processes
python validation.py --data results --out media/checks.png    # first-comment figure
```

One junction at 24 cells per radius took 2 to 10 minutes and at 32 cells 5 to 11 minutes on a 24-core desktop, with up to
three runs sharing it. `results/` holds the summaries of every run; `checks.py` and `validation.py` work from them. The
fields (`j_*.npz`, used by `video.py` and `flow_balance.py`) are not stored; the commands above regenerate them.

## Limits

- Steady flow. Real arterial flow pulses, and in large arteries the Reynolds number is far above 30.
- Rigid walls and Newtonian blood.
- One symmetric junction with one bend shape; unequal branches and other angles are not covered.
- The upkeep cost of blood is set by assuming the parent is at its own best size. A different value moves the best size of
  parent and branches together.

## References

- C. D. Murray (1926). The physiological principle of minimum work. I. *PNAS* 12, 207–214.
  [doi:10.1073/pnas.12.3.207](https://doi.org/10.1073/pnas.12.3.207)
- D. J. Taylor et al. (2024). Systematic review and meta-analysis of Murray's law in the coronary arterial circulation.
  *Am. J. Physiol. Heart Circ. Physiol.* 327, H182–H190.
  [doi:10.1152/ajpheart.00142.2024](https://doi.org/10.1152/ajpheart.00142.2024)
- K. Zografos et al. (2015). A design rule for constant depth microfluidic networks for power-law fluids. *Microfluid.
  Nanofluid.* 19, 737–749. [doi:10.1007/s10404-015-1598-9](https://doi.org/10.1007/s10404-015-1598-9) (cube rule and equal
  wall shear in round ducts).
