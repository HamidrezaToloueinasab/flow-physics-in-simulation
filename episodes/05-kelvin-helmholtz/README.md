# Nº 05 · Why do clouds roll into waves?

<p align="center">
  <img src="media/cover.png" width="560" alt="Kelvin-Helmholtz billows in a shear layer at starting Richardson numbers 0, 0.15 and 0.30, with billow strength against time">
</p>

<p align="center"><a href="media/kelvin_helmholtz.mp4"><b>▶ Watch the video (MP4, 23 s)</b></a></p>

When one stream of air slides over another, the shear tries to roll up the boundary between them. If the air is
layered, light over heavy, the layering resists, because rolling up means lifting heavy air. The gradient Richardson
number compares the two:

$$\mathrm{Ri} = \frac{N^2}{(\mathrm{d}U/\mathrm{d}z)^2}, \qquad N^2 = -\frac{g}{\rho_0}\frac{\mathrm{d}\rho}{\mathrm{d}z}$$

Miles (1961) and Howard (1961) showed that in an ideal (inviscid, non-diffusive) fluid, small waves cannot grow if
Ri ≥ 1/4 everywhere. Ri < 1/4 somewhere is necessary for growth, not sufficient. The rule is about small waves only:
billows of finite size can exist above 1/4 (Parker et al., 2019), and viscosity can make a layer unstable even with
Ri > 1/4 everywhere (Parker et al., 2020).

The video starts three layers with the same wind, the same small disturbance and three strengths of layering:

$$U = U_0 \tanh(z/h), \qquad N^2 = J\,\frac{U_0^2}{h^2}\,\mathrm{sech}^2(z/h) \quad\Rightarrow\quad \mathrm{Ri}(z) = J\cosh^2(z/h) \ge J$$

so J is the smallest Ri, at the centre of the layer. Re = U₀h/ν = 1000, Pr = 1.

| | Ri = 0 | Ri = 0.15 | Ri = 0.30 |
|---|---|---|---|
| Linear growth rate of the billow wave (k h = 0.5), U₀/h | 0.1855 | 0.0849 | 0.000014 (slow viscous mode) |
| Billows overturn from about | t = 21–23 h/U₀ | t = 44–48 h/U₀ | never |
| The two billows merge | t ≈ 45–60 | t ≈ 95–100 | – |
| Afterwards | one vortex keeps winding | breaks into small eddies, still mixing at t = 160 | the disturbance rises 1.8 times, then fades to 7 % of its start |
| Interface fluid reaches at most | z = −8.6 h to 9.1 h | z = −4.2 h to 4.3 h | z = ±1.7 h (the diffusing interface) |

At Ri = 0 the colour is a passive dye: it shows the mixing but has no weight. Both base profiles slowly diffuse, so
the Richardson number at the centre drifts up (0.15 becomes 0.171 by t = 80 and 0.189 by t = 160, from diffusion
alone); the values above are the starting ones.

The video shows t = 0–160 h/U₀, one saved frame (0.25 h/U₀) per video frame at 30 fps, with a 2 s hold at the end.
The chart is the rms velocity of the two-billow wave (wavenumber 0.5/h) on a log scale. The dashed lines are the
growth rate from linear theory for the slowly widening profile (see Validation), with their level fitted to the
simulation at t = 10 (Ri = 0) and t = 20 (Ri = 0.15).

## Why it matters

- **Aviation:** Kelvin–Helmholtz instability is most likely the primary source of clear-air turbulence (Shao et al.,
  2023). In their radiosonde and reanalysis data, the practical threshold is nearer Ri = 1 than 1/4.
- **Simulation:** a growth rate that matches linear theory is a sharper test than a billow that looks right. And a 2D
  run shows where mixing starts, not how it ends: in 3D simulations of a similar layer (Re = 1200, Ri = 0.15), the
  billow itself becomes unstable to three-dimensional motions and turns turbulent (Olsthoorn et al., 2022).

## Model and method

| | |
|---|---|
| Flow | 2D, Boussinesq, vorticity–streamfunction form; the base profiles diffuse with time |
| Fluid | Re = U₀h/ν = 1000, Pr = ν/κ = 1 |
| Box | two billow wavelengths long (wavenumber 0.5/h, length 8πh), free-slip walls at z = ±12h with fixed buoyancy |
| Method | Fourier pseudo-spectral in both directions (walls by odd extension), 2/3 dealiasing, fourth-order Runge–Kutta with exact (integrating-factor) diffusion; Numba kernels and threaded FFTs |
| Grids | 512 × 576 (standard) and 768 × 864 (fine, used in the video) Fourier modes |
| Start | base state plus a streamfunction disturbance of eight harmonics with fixed random phases, scaled by 0.01 and confined near the centre (sech² z), the same for every Ri |
| Theory | eigenvalues of the linearised equations on a Chebyshev grid (no time stepping): a separate discretisation |

## Validation

<p align="center">
  <img src="media/validation.png" width="860" alt="Growth rate against wavenumber, simulation against theory, and grid comparison of billow strength over time">
</p>

**Eigenvalue solver against published values** (`theory_checks.py`, `theory_checks_parker.py`):

| Check | Ours | Published |
|---|---|---|
| Growth rate, Ri = 0, Re = 100, k = 0.45, zero velocity at walls z = ±5 | 0.16757 | 0.1676 (Boujo et al., 2015) |
| Same with free-slip walls | 0.16894 | – (the wall condition accounts for the 0.8 % gap) |
| Onset of the billow mode, k = 1/2, Re = 4000, Pr = 1, walls ±10 | Ri = 0.24944 | about 0.2494 (Parker et al., 2019) |
| Slow travelling mode, Ri = 0.25, same set-up: frequency | 0.52292 | 0.5229 |
| Same mode: growth rate | 3.651 × 10⁻⁶ | 3.548 × 10⁻⁶ (2.9 % apart, not explained; unchanged at 240, 480 and 640 points) |

**Time-dependent solver against eigenvalues** (`kh_spectral.py linear`, base profile held fixed, walls ±8,
32 × 384 modes): 0.185514 vs 0.185514 (Ri = 0) and 0.084886 vs 0.084887 (Ri = 0.15), differences of 2 and 4 parts per
million. Ri = 0.30 decays overall; its slow mode (growth 0.000014) is far too slow to measure in this run.

**During the movie** the base profile diffuses. Linear theory for the profile frozen at each time
(`frozen_theory.py`) agrees with the simulated growth while the waves are still small: Ri = 0 within 1.2 % at
t = 15; Ri = 0.15 within 1.0 % at t = 25 and 4.7 % at t = 35. Later the waves are no longer small and the two part.

**Grid check** (`compare_grids.py`, 512 × 576 vs 768 × 864 up to t = 160): billow strength agrees to 1 × 10⁻⁷ (Ri = 0),
1.6 × 10⁻⁴ (Ri = 0.15, during the small-eddy phase after t = 120; below 2 × 10⁻⁸ before) and 4 × 10⁻¹⁰ (Ri = 0.30).
At the points both grids share, the buoyancy differs by at most 0.018 on its −1 to 1 range (Ri = 0.15, t = 160).
On the fine grid, the vorticity amplitude near the dealiasing cut-off stays below 5 × 10⁻⁷ (Ri = 0) and 1.3 × 10⁻⁴
(Ri = 0.15) of the largest one.

## Reproduce

```bash
pip install -r ../../requirements.txt
python kh_spectral.py theory --out run                         # eigenvalue growth rates -> run/theory.json
python theory_checks.py && python theory_checks_parker.py       # published benchmarks -> run/theory_checks.json, run/theory_parker.json
python kh_spectral.py linear --out run                          # time-dependent vs eigenvalues -> run/linear.json
python kh_spectral.py movie --out run_fine160 --eps 1e-2 --half 12 --Nx 768 --Nz 864 --t_end 160
python kh_spectral.py movie --out run_b160    --eps 1e-2 --half 12 --Nx 512 --Nz 576 --t_end 160
python frozen_theory.py run_fine160                             # dashed lines -> run_fine160/theory_curve.json
python analyse_movie.py run_fine160                             # growth against frozen theory, reach, overturning
python compare_grids.py run_b160 run_fine160                    # grid check -> run_fine160/grid_check.json
python validation.py --theory run/theory_checks.json --parker run/theory_parker.json --linear run/linear.json \
                     --grid run_fine160/grid_check.json --media media
python render.py --data run_fine160 --media media --layout side # video and cover
```

The three theory steps take about a minute together, and `linear` about a minute. On a 24-core desktop the
fine-grid movie took 72 minutes and the standard grid 33 minutes, with all six cases run side
by side (`--Js 0`, `--Js 0.15` and `--Js 0.3` in separate processes, `NUMBA_NUM_THREADS=4` each). The saved fields
(about 0.55 GB) are not in the repository; `results/` holds the small JSON outputs.

## Limits

- Two-dimensional. Real billows become three-dimensional and turbulent; the small eddies after t ≈ 110 h/U₀ are a 2D
  picture.
- Re = 1000 and Pr = 1; air has Pr ≈ 0.7 and far higher Re.
- Room for only two billows, so at most one merger; walls at ±12h (the furthest the dye reaches is 2.9h from a wall).
- J is the starting Richardson number: diffusion raises it during the run.

## References

1. J. W. Miles, *On the stability of heterogeneous shear flows*, J. Fluid Mech. **10** (1961) 496–508. [doi:10.1017/S0022112061000305](https://doi.org/10.1017/S0022112061000305)
2. L. N. Howard, *Note on a paper of John W. Miles*, J. Fluid Mech. **10** (1961) 509–512. [doi:10.1017/S0022112061000317](https://doi.org/10.1017/S0022112061000317)
3. J. P. Parker, C. P. Caulfield, R. R. Kerswell, *Kelvin–Helmholtz billows above Richardson number 1/4*, J. Fluid Mech. **879** (2019). [doi:10.1017/jfm.2019.725](https://doi.org/10.1017/jfm.2019.725), [arXiv:1905.04009](https://arxiv.org/abs/1905.04009)
4. J. P. Parker, C. P. Caulfield, R. R. Kerswell, *The viscous Holmboe instability for smooth shear and density profiles*, J. Fluid Mech. (2020). [doi:10.1017/jfm.2020.340](https://doi.org/10.1017/jfm.2020.340), [arXiv:1911.09961](https://arxiv.org/abs/1911.09961)
5. E. Boujo, A. Fani, F. Gallaire, *Second-order sensitivity of parallel shear flows and optimal spanwise-periodic flow modifications*, J. Fluid Mech. **782** (2015). [doi:10.1017/jfm.2015.543](https://doi.org/10.1017/jfm.2015.543), [arXiv:1410.0522](https://arxiv.org/abs/1410.0522)
6. J. Shao et al., *Occurrence frequency of subcritical Richardson numbers assessed by global high-resolution radiosonde and ERA5 reanalysis*, Atmos. Chem. Phys. **23** (2023) 12589–12607. [doi:10.5194/acp-23-12589-2023](https://doi.org/10.5194/acp-23-12589-2023)
7. J. Olsthoorn, A. K. Kaminski, D. M. Robb, *The dynamics of asymmetric stratified shear instabilities*, [arXiv:2208.01821](https://arxiv.org/abs/2208.01821) (2022).
8. Met Office, *Kelvin-Helmholtz cloud*. [weather.metoffice.gov.uk](https://weather.metoffice.gov.uk/learn-about/weather/types-of-weather/clouds/unusual-cloud-formations/kelvin-helmholtz)
