# Nº 13 · When heavy sits on light

<p align="center">
  <img src="media/cover.png" width="560" alt="A box with cream-coloured heavy fluid on top, sinking into clear light fluid in fingers with mushroom heads. Below, the growth rate of a ripple against its width: narrow ripples are smeared out, wide ones are slow, the middle sizes grow fastest; dots from the simulation lie on the theoretical line">
</p>

<p align="center"><a href="media/video.mp4"><b>▶ Watch the video (MP4, 22 s, with music)</b></a></p>

A heavy layer on a light one is in balance as long as the boundary is perfectly flat. Any ripple that is wide enough
grows: heavy fluid sinks where the boundary dips, light fluid rises where it bulges, and the ripple gets larger. This is
the Rayleigh–Taylor instability. The ripples do not all grow equally fast. Narrow ones are smeared out by viscosity and
diffusion, wide ones are slow, and a middle size wins. That size sets the first fingers, which then roll up into
mushroom heads, merge and mix.

## What the video shows

- **Cream-coloured body:** fluid that is at least half heavy, from a 3D simulation that starts with tiny random ripples of
  many widths. A drop that disappears has been diluted below one half.
- **Cut faces:** the sides of the shown box; their colour is the share of heavy fluid. The light fluid is drawn clear.
- **Frame:** the shown part of the box grows with the fingers. The simulated box is 160 wide and 320 tall.
- **Chart:** growth rate against ripple width, both relative to the fastest ripple (width 36). Line: linear theory. Dots:
  measured on the boundary of the same simulation between t = 11 and 17, before the fingers form.
- **Chosen, not simulated:** the colours, the light and the music. Milk in coffee is a comparison, not the case simulated.
- **Type:** labels in Jost, notes in Fraunces Text italic, equations and numbers in Computer Modern.

### Results

Units: length (ν²/Ag)^(1/3) and time (ν/(Ag)²)^(1/3), with viscosity ν, gravity g and density contrast
A = (ρ₁ − ρ₂)/(ρ₁ + ρ₂). For the viscosity of water and densities that differ by 1 % they are 0.27 mm and 0.075 s, so the
fastest ripple is about 1 cm wide and the video covers about 4 s.

| ripple width / fastest | theory | simulation | difference |
|:--:|:--:|:--:|:--:|
| 0.34 | 0.23 | 0.29 | +29 % |
| 0.44 | 0.64 | 0.68 | +7.1 % |
| 0.63 | 0.91 | 0.94 | +3.7 % |
| 0.88 | 0.99 | 1.02 | +2.7 % |
| 1.10 | 1.00 | 1.02 | +2.3 % |
| 1.47 | 0.97 | 0.99 | +2.6 % |
| 2.21 | 0.89 | 0.92 | +3.3 % |
| 4.42 | 0.71 | 0.81 | +14 % |

Growth rates are divided by the largest theoretical one (0.244).

- **The middle sizes win.** Theory gives 19 % of the largest growth rate at one third of the fastest width and 74 % at four
  times the fastest width.
- **The theory holds near the maximum,** within 4 % for widths from 0.6 to 2.2 times the fastest. The gap is larger for
  the widest ripple (few of them fit in the box) and for the narrowest (the relative error of a small rate).
- **The boundary thickens by diffusion,** and the fastest width grows with it: 27 at the starting thickness of 2, 36 at
  t = 11. The first fingers are 27 wide at t = 20 and 32 at t = 27 to 34.

## Model and method

| | |
|---|---|
| Equations | incompressible flow with small density difference (Boussinesq), equal viscosities, diffusivity = viscosity |
| Scheme | pseudo-spectral: Fourier series sideways, cosine and sine series in height (free-slip walls, no flux), 2/3 dealiasing, three-stage Runge–Kutta with friction and diffusion treated exactly |
| Case | box 160 × 160 × 320, starting thickness 2, random ripples of 0.1 rms with up to 24 waves across the box |
| Grid | 192 × 192 × 384 (video), 128 × 128 × 256 (check), the same ripples on both |
| End | t = 58, when the first fingers come close to the top and bottom |
| Theory | eigenvalue problem on a Chebyshev grid, separate from the solver, with the profile held fixed |

## Validation

<p align="center">
  <img src="media/checks.png" width="680" alt="Top left: growth rates of eight tiny ripples on the theoretical curve. Top right: depth of the mixing layer on two grids, lines on top of each other. Bottom left: the energy released split into motion, friction and diffusion. Bottom right: other checks">
</p>

1. **Theory solver against the exact formula** for a sharp boundary without diffusion, n² = Agk (1 − k/q) with
   q² = k² + n/ν (own derivation): within 0.22 %.
2. **3D solver against the theory,** eight tiny ripples at once, profile held fixed: within 0.03 %.
3. **Energy released = motion + friction + diffusion:** within 0.001 % (test) and 0.03 % (video run). The amount of heavy
   fluid stays constant to 1e-8 in the video run (single precision) and to rounding in the test.
4. **Grid,** 128 against 192 cells across: depth of the mixing layer and energy of motion within 0.01 % after t = 10.
5. **One large finger** against Goncharov's speed for a fluid without friction (0.326 in 2D, 0.564 in 3D, in units of
   √(Agλ)). No pass line, one grid each. The finger first moves close to that speed (0.32–0.33 in 2D, 0.57–0.60 in 3D)
   and, when friction is small, speeds up again, more easily in 3D, as Bian et al. describe. With strong friction it slows
   down, and in 2D it stays below (0.29).

## Run it

```bash
python theory.py                                              # check 1
python checks.py growth                                       # check 2
python checks.py budget                                       # check 3
python checks.py finger 3 400 48                              # check 5: dimension, Reynolds number, cells per wave
python film.py 128 --fields 0                                 # check 4, about 15 min
python film.py 192                                            # the video case, about 70 min, writes 11 GB of fields
python compare.py results/film_128_stats.json results/film_192_stats.json
python growth_curve.py                                        # chart data, needs the fields
python video.py                                               # picture and cover, about 25 min on 20 processes
python music.py media/video.mp4 media/video_music.mp4         # adds the strings
python validation.py --data results --out media/checks.png    # first-comment figure
```

Times are for a 24-core desktop. The runs write to `run/`; `results/` holds their summaries, and `compare.py` and
`validation.py` work from them. The fields are not stored; `film.py 192` regenerates them. `video.py` also reads
`run/growth_curve.json`: run `growth_curve.py` first, or copy the file from `results/`.

## Limits

- Small density difference and equal viscosities; no surface tension, so not oil on water.
- Diffusivity = viscosity. Salt in water diffuses far more slowly, which allows finer fingers.
- One random start. A periodic box four to five fastest ripples wide, so few wide ripples.
- No turbulent growth constant is taken from this run.

## References

- G. I. Taylor (1950). The instability of liquid surfaces when accelerated in a direction perpendicular to their planes. I.
  *Proc. R. Soc. Lond. A* 201, 192–196. [doi:10.1098/rspa.1950.0052](https://doi.org/10.1098/rspa.1950.0052)
- G. Boffetta, A. Mazzino, S. Musacchio, L. Vozella (2010). Statistics of mixing in three-dimensional Rayleigh–Taylor
  turbulence at low Atwood number and Prandtl number one. *Phys. Fluids* 22, 035109.
  [arXiv:1006.4239](https://arxiv.org/abs/1006.4239)
- X. Bian, H. Aluie, D. Zhao, H. Zhang, D. Livescu (2020). Revisiting the late-time growth of single-mode Rayleigh–Taylor
  instability and the role of vorticity. *Physica D* 403, 132250.
  [doi:10.1016/j.physd.2019.132250](https://doi.org/10.1016/j.physd.2019.132250) (quotes Goncharov's finger speeds)
