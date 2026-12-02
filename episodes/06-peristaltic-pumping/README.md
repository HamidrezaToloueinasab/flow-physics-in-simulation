# Nº 06 · How does a squeeze pump a fluid?

<p align="center">
  <img src="media/cover.png" width="560" alt="Peristaltic pumping in a 2D channel at squeeze depths 0.3, 0.7 and 0.95, with tracer trails and the flow through a fixed gate">
</p>

<p align="center"><a href="media/peristalsis.mp4"><b>▶ Watch the video (MP4, 14 s)</b></a></p>

A wave of contraction travels along a channel and pushes the fluid ahead of it, with no piston and no valve. This is
peristaltic pumping, studied as a model for the ureter and the gut (Shapiro, Jaffrin and Weinberg, 1969).

The walls of a 2D channel of mean half-width a move only up and down:

$$h(x, t) = a\left[1 + \varphi \sin\frac{2\pi(x - ct)}{\lambda}\right]$$

φ is the squeeze depth (wave amplitude ÷ mean half-width; at φ = 1 the walls touch), c the wave speed and λ the
wavelength. Flow rates are given as shares of 2ac, the average channel width × wave speed. That is the average flow
when the squeeze closes the channel (Θ → 1 as φ → 1), so

$$\Theta = \frac{\bar Q}{2ac}$$

is the net flow "as a % of a full squeeze". All cases pump freely: no pressure difference between the ends.

## What the video shows

Three squeeze depths, the same wave (λ = 10a) and the same wave speed. Each tracer is coloured by its average speed
over the four waves shown, in wave speeds: blue falls behind, gold rides with the wave. The dashed white line is the
edge of the trapped pocket (the ψ = 0 streamline that leaves the centreline, in the frame of the wave).

A white gate stands at a fixed place in each channel. By mass conservation, the flow through it is exactly

$$\frac{Q_{\text{gate}}(t)}{2ac} = \Theta + \varphi \sin\frac{2\pi(x_g - ct)}{\lambda},$$

so it runs backward for part of every wave whenever φ > Θ. The meter beside each channel draws it as it happens:

| | φ = 0.3 | φ = 0.7 | φ = 0.95 |
|---|---|---|---|
| Net flow Θ (λ = 10a) | 13.4 % | 59.1 % | 93.2 % |
| Long-wave theory 3φ²/(2 + φ²) | 12.9 % | 59.0 % | 93.3 % |
| Forward through the gate, per wave | 17.2 % | 60.4 % | 93.3 % |
| Backward through the gate, per wave | 3.8 % | 1.3 % | 0.07 % |
| Share of each wave the gate flow is backward | 35 % | 18 % | 6 % |
| Trapped pocket | no | yes | yes |

### Backward flow at the gate is not reflux

Shapiro et al. describe reflux as a backward time-mean flow of the fluid near the walls: fluid that, on average,
drifts against the pumping. That is a property of particle paths (Lagrangian), not of the flow through one section
(Eulerian). In the three free-pumping runs, no fluid drifts back: over four waves, every one of the 85,030, 65,037
and 56,721 video tracers ends up ahead of where it started.

Reflux appears once the pump works against a pressure rise (`reflux_check.py`, φ = 0.7, 20,000 tracers, four waves):

| Net flow, share of free pumping | 100 % | 75 % | 50 % | 25 % | 0 (blocked) |
|---|---|---|---|---|---|
| Tracers drifting backward | 0 % | 3 % | 14 % | 29 % | 53 % |

### Trapping

Above a squeeze depth near 0.6, a pocket of fluid circulates inside each wave and is carried along at the wave speed
(Shapiro et al. call this trapping). In the long-wave theory the onset at free pumping is φ = √13 − 3 ≈ 0.606, where
stagnation points first appear on the centreline in the wave frame. Tracers started on the axis under the crest move
at 0.997–1.010 c over 20 waves at φ = 0.7 (0.994–1.020 c at φ = 0.95) and stay within 2.1a (4.1a) of their place on
the wave; at φ = 0.3 they average 0.23 c and fall 153a behind.

## Why it matters

- **Physiology:** Shapiro et al. called reflux "probably of physiologic significance" for the ureter and the gut, and
  saw physiological implications in trapping too. This is a 2D channel with a fixed sinusoidal wave, not an organ.
- **Simulation:** a flow monitor at one section showed backward flow in all three runs; the particle paths showed no
  reflux. Check the paths before naming it.
- **Simulation:** in a frame moving with the wave, a periodic peristaltic flow is steady. The moving-wall problem
  becomes one linear solve per case, and the lab-frame motion is the same field shifted by ct.

## Model and method

| | |
|---|---|
| Flow | 2D, incompressible, Stokes (no inertia); symmetric about the centreline |
| Frame | wave frame: walls fixed in shape, wall material sliding at −c, steady flow |
| Unknowns | streamfunction ψ and vorticity ω, two coupled second-order equations (upper half channel) |
| Boundary conditions | centreline ψ = 0, ω = 0; wall ψ = q/2, ∂ψ/∂y = −c |
| Method | mapped coordinate η = y/h(ξ); Fourier in ξ, Chebyshev in η, derivatives by the chain rule; one dense linear solve. Everything is linear in q, so two solves give the whole pumping line (pressure rise against flow) |
| Grid | 128 × 40 (video cases), 96 × 32 (long-wave checks and the 38-point sweep) |
| Tracers | lab-frame velocity = wave-frame field shifted by ct, spectrally interpolated to 512 × 121 then cubic interpolation; RK4, 3 steps per frame, 90 frames per wave |
| Theory | lubrication (long-wave) solution: Θ₀ = 3φ²/(2 + φ²) at free pumping; blocked-pump pressure rise 3(I₃ − I₂)λ μc/a² with I₂ = (1 − φ²)^(−3/2), I₃ = (1 + φ²/2)(1 − φ²)^(−5/2) |

A first version solved the biharmonic equation directly (Laplacian squared). Its grid check failed: results wandered
by 1e-5 (φ = 0.6) to 1e-3 (φ = 0.9) as the grid was refined, from round-off amplified by poor conditioning. The coupled
ψ–ω form fixed it. Unit test, flat channel: pressure drop −30.000000000007 against exactly −30.

## Validation

<p align="center">
  <img src="media/net_flow.png" width="760" alt="Net flow against squeeze depth: long-wave theory curve, 38 simulated points at wavelength 10a and the three video cases">
</p>

**Long-wave limit** (`stokes.py longwave`, φ = 0.3, 0.6, 0.9, λ = 6.25a to 200a): the gap to lubrication theory falls
by a factor 3.99–4.00 per doubling of λ at the longest waves, for both the free-pumping flow and the blocked-pump
pressure, as expected for an error of order (a/λ)². At λ = 200a, Θ agrees within 9e-5, 2e-5 and 3e-6 (relative).

**Finite wavelength** (same runs): at λ = 12.5a, Θ is 2.3 %, 0.4 % and −0.07 % off the long-wave formula
(φ = 0.3, 0.6, 0.9) and the blocked-pump pressure 3.6 %, 3.4 % and 1.6 % higher. At λ = 6.25a: Θ +9.9 %, +1.8 %,
−0.25 %; pressure +15 %, +13 %, +6 %.

**Trapping onset** (`trapping.py`, bisection on the largest wave-frame centreline velocity): φ = 0.60552 at λ = 200a
against √13 − 3 = 0.60555; 0.6050 (50a), 0.6032 (25a), 0.5963 (12.5a), 0.5912 (10a, same on 128 × 40), 0.5840 (8a),
0.5730 (6.25a). Shorter waves trap slightly earlier.

**Grid** (`stokes.py grid`, 32 × 16 to 256 × 40): Θ settles to about 1e-9 (φ = 0.6, λ = 10a) and 1e-7 (φ = 0.9);
blocked-pump pressure to about 1e-8 and 1e-6 relative. φ = 0.95, λ = 10a (throat 0.05a): Θ = 0.932391 from 64 × 24
to 256 × 40, steady to about 1e-6.

**Fields and tracers** (`fields.py`, `gate_flow.py`, `tracers.py`):

- flux through a fixed section over one period from the interpolated field: Θ within 1e-6, 4e-6, 5e-6 of the solver;
- gate flow from the field against the exact formula, 12 times per wave: within 1e-6;
- mean drift of the video tracers: 0.5 % above Θ (+0.52 %, +0.50 %, +0.46 %), because they start 0.5 % away from the
  wall, where the fluid is slowest; 20,000 tracers placed at random, uniformly in area, give 0.53 %, 0.55 % and 0.08 % below (`fields.json`).

## Reproduce

```bash
pip install -r ../../requirements.txt
python lubrication.py                                  # closed forms against numerical integration
python stokes.py longwave --out run                    # long-wave limit -> run/longwave.json
python stokes.py grid --out run                        # grid check      -> run/grid.json
python trapping.py --out run                           # trapping onset  -> run/trapping.json
python fields.py --out run_video --phis 0.3 0.7 0.95 --lam 10
for p in 0.3 0.7 0.95; do python tracers.py --run run_video --phi $p --periods 4 --fpp 90 --n 70000; done
python gate_flow.py --data run_video                   # -> run_video/gate_flow.json
python reflux_check.py                                 # -> run_video/reflux_check.json
python validation.py --data run_video --run run --media media
python render.py --data run_video --media media        # video and cover (the first run also writes sweep.json)
```

Each Stokes solve takes 1–2 s, `fields.py` about 50 s per case, and the three tracer runs about 10 minutes side by
side. The tracer and field files (about 0.5 GB) are not in the repository; `results/` holds the small JSON outputs.

## Limits

- A 2D channel, not a tube: axisymmetric numbers differ (Shapiro et al. treat both).
- No inertia (Stokes flow). Finite wavelength and inertia change trapping (Josipovic et al.).
- A fixed sinusoidal wave on rigid-shape walls; real peristalsis has finite trains of contraction and elastic walls.
- The reflux check covers φ = 0.7 only; the free-pumping runs cover φ = 0.3, 0.7, 0.95.

## References

1. A. H. Shapiro, M. Y. Jaffrin, S. L. Weinberg, *Peristaltic pumping with long wavelengths at low Reynolds number*, J. Fluid Mech. **37** (1969) 799–825. [doi:10.1017/S0022112069000899](https://doi.org/10.1017/S0022112069000899)
2. J. K. Shang, J. B. Carr, C. D. Cardinale, D. Zeng, *Peristaltic pumping in sub-wavelength channels*, [arXiv:2012.13458](https://arxiv.org/abs/2012.13458) (2020). Lubrication solution in a planar channel; small-amplitude mean flow 1.5φ² for whole wavelengths.
3. L. Josipovic, M. R. Munoz, F. M. Estrada, H. Wan, F. Shu, Y. Wang, *From classical trapping to curvature-induced bolus formation in peristaltic wave-driven flows*, [arXiv:2610.24219](https://arxiv.org/abs/2610.24219) (2026).
