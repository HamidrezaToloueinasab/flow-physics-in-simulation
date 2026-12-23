<p align="center">
  <img src="episodes/01-vortex-street/media/vortex_street_re100.gif" width="100%" alt="Von Kármán vortex street behind a circular cylinder at Re = 100 (vorticity field)">
</p>

<h1 align="center">Flow Physics in Simulation</h1>

<p align="center">
  Short, validated simulations that explain one idea in fluid mechanics or heat transfer at a time,<br>
  from textbook fundamentals to research-level topics.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/code-MIT-0b1f3a"></a>
  <a href="#license"><img alt="Media: CC BY 4.0" src="https://img.shields.io/badge/media-CC%20BY%204.0-b87333"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-0b1f3a">
  <a href="https://orcid.org/0000-0002-3152-6000"><img alt="ORCID" src="https://img.shields.io/badge/ORCID-0000--0002--3152--6000-a6ce39"></a>
</p>

---

Every episode is a self-contained folder with the solver, the post-processing script, the raw results
and a write-up that compares the numbers with published experiments and benchmarks. The aim is to make each figure
**reproducible**, so you can check every number yourself and build on the code.

## Episodes

| Nº | Topic | Method | Key result | Folder |
|:--:|---|---|---|---|
| 01 | **When does a wake start to oscillate?** Flow past a circular cylinder at Re = 40 and Re = 100 | Lattice Boltzmann (D2Q9, BGK), Python + Numba | St = 0.166 (exp. 0.164); L/D = 2.31 (reference 2.24) | [`episodes/01-vortex-street`](episodes/01-vortex-street) |
| 02 | **Why isn't blood flow parabolic?** Pulsatile (Womersley) flow in a tube at α = 1, 5 and 15 | Unsteady Navier–Stokes, finite volumes + Crank–Nicolson, Python | Max. error vs exact solution 0.003 %; flow lags pressure by 84° at α = 15 | [`episodes/02-womersley`](episodes/02-womersley) |
| 03 | **When does heated air start to move?** Rayleigh–Bénard convection at Ra = 1,500, 10⁴ and 10⁶ | Thermal lattice Boltzmann (D2Q9 + D2Q5, TRT), Python + Numba | Ra_c = 1707.7 (theory 1707.76); Nu within 0.3 % of Clever & Busse | [`episodes/03-rayleigh-benard`](episodes/03-rayleigh-benard) |
| 04 | **Heated from the side, air never rests.** Natural convection in a square cavity at Ra = 10³–10⁶ | Thermal lattice Boltzmann (D2Q9 + D2Q5, TRT), Python + Numba | Mean Nu and peak velocities within 0.6 % of de Vahl Davis, and within 0.06 % of Le Quéré at Ra = 10⁶ | [`episodes/04-cavity`](episodes/04-cavity) |
| 05 | **Why do clouds roll into waves?** Kelvin–Helmholtz billows in a stratified shear layer at Ri = 0, 0.15 and 0.30 | Fourier pseudo-spectral (2D Boussinesq), Python + Numba | Growth rates within 4 parts per million of linear theory; billow strength within 0.02 % on a 1.5× finer grid | [`episodes/05-kelvin-helmholtz`](episodes/05-kelvin-helmholtz) |
| 06 | **How does a squeeze pump a fluid?** Peristaltic pumping in a 2D channel at squeeze depths 0.3, 0.7 and 0.95: forward and backward flow, reflux and trapping | Stokes flow in the wave frame, Fourier–Chebyshev spectral, Python | Gap to long-wave theory falls 4× per doubling of wavelength; trapping onset 0.60552 (theory 0.60555) | [`episodes/06-peristaltic-pumping`](episodes/06-peristaltic-pumping) |
| 07 | **Why does your simulation smear sharp fronts?** Numerical diffusion: a slotted disk carried once around by upwind, Lax–Wendroff, flux-limited (van Leer, superbee) and WENO5 schemes | Finite-volume advection (TVD limiters, WENO5 + SSP-RK3), Python | Upwind spreads a Gaussian exactly as D = uΔx(1 − C)/2 (to 4e-13); measured orders 0.99, 2.00, ≈ 2 and 5.00 | [`episodes/07-numerical-diffusion`](episodes/07-numerical-diffusion) |
| 08 | **Why does flow speed up melting?** A block of wax-like material heated from the side: conduction only vs buoyant flow in the melt (Ra = 10⁶, Pr = 50, Ste = 0.1) | Total-enthalpy thermal lattice Boltzmann (D2Q9 + D2Q5, TRT) with phase change, Python + Numba | 1D front against Neumann at first order (error 3e-5 at 400 cells); half melted 2.8× sooner with flow; 192² vs 256² within 1 % | [`episodes/08-melting-wax`](episodes/08-melting-wax) |
| 09 | **What happens behind a narrowing?** Pulsing flow through a 2D vessel narrowed by half: recirculation and backward wall shear, blood as a simple fluid vs shear-thinning (Carreau) blood | Lattice Boltzmann (D2Q9, TRT) with curved walls and local viscosity, Python + Numba | Womersley flow to 2.4e-4 of peak speed; second order in steady channels; throat wall shear GCI 0.3 % | [`episodes/09-narrowed-artery`](episodes/09-narrowed-artery) |
| 10 | **Is your mesh fine enough?** Lid-driven square cavity at Re = 1000 on six meshes (64 to 384 cells), with the grid convergence index for every set of three, against the spectral answer of Botella & Peyret | Lattice Boltzmann (D2Q9, TRT), Python + Numba | GCI band holds the exact answer in 3 of 4 sets; measured order 1.2–1.5 from the lid corners (2.4–2.6 with a smooth lid); 384 cells 1.16 % short, extrapolation 0.13 % | [`episodes/10-grid-convergence`](episodes/10-grid-convergence) |
| 11 | **Nanofluids: anomalous or arranged?** The same particles, 60 times more conductive than the fluid, dispersed, clustered and in chains, against Maxwell's formula, the Hashin–Shtrikman bounds and the 2009 benchmark exercise | Steady conduction, finite volumes with sub-cell face conductivities, Python | Square array within 0.6 % of the exact multipole solution; at 10 % particles +22 % dispersed (Maxwell +21 %), +35 % clustered, +94 % in chains, all inside the bounds | [`episodes/11-nanofluid-conductivity`](episodes/11-nanofluid-conductivity) |
| 12 | **Why do arteries branch the way they do?** Flow through a 3D Y-junction with seven branch sizes, from too narrow to too wide, and the energy cost of each against Murray's law | 3D lattice Boltzmann (D3Q19, TRT) with curved walls, Python + Numba | Lowest cost at a branch/parent radius of 0.796 (Murray 0.794); wall shear within 0.1 % of theory; straight pipe within 0.03 % of Poiseuille | [`episodes/12-branching-arteries`](episodes/12-branching-arteries) |
| 13 | **What happens when heavy fluid sits on light?** Rayleigh–Taylor instability in 3D, from tiny random ripples to fingers, mushroom heads and mixing, and why the middle sizes win | Fourier pseudo-spectral (3D Boussinesq), Python + Numba | Growth rates of tiny ripples within 0.03 % of linear theory; energy balance within 0.03 %; mixing depth within 0.01 % on two grids | [`episodes/13-heavy-on-light`](episodes/13-heavy-on-light) |

New episodes are added as the series continues. Topics in preparation include microchannel heat sinks with nanofluids.

## Quick start

```bash
git clone https://github.com/HamidrezaToloueinasab/flow-physics-in-simulation.git
cd flow-physics-in-simulation
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip install -r requirements.txt

cd episodes/01-vortex-street
python cylinder_lbm.py --out run                 # simulation  -> run/results.json, frames, probe signal
python render.py --data run --media media        # 1080×1080 video, cover frame and validation plot
```

## Repository layout

```
flow-physics-in-simulation/
├── episodes/
│   ├── 01-vortex-street/      solver, renderer, results and write-up for one episode
│   ├── 02-womersley/
│   ├── 03-rayleigh-benard/
│   ├── 04-cavity/
│   ├── 05-kelvin-helmholtz/
│   ├── 06-peristaltic-pumping/
│   ├── 07-numerical-diffusion/
│   ├── 08-melting-wax/
│   ├── 09-narrowed-artery/
│   ├── 10-grid-convergence/
│   ├── 11-nanofluid-conductivity/
│   ├── 12-branching-arteries/
│   └── 13-heavy-on-light/
├── style/                     shared figure style: colours, typography (bundled OFL fonts) and the HT logo
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## About the author

**Hamidreza Toloueinasab**: CFD engineer and researcher, University of Tabriz.
Research areas: fluid–structure interaction in biofluid mechanics, conjugate heat transfer, nanofluids and thermal management.

[Google Scholar](https://scholar.google.com/citations?user=7PVHHZoAAAAJ&hl=en) ·
[ORCID](https://orcid.org/0000-0002-3152-6000) ·
[LinkedIn](https://www.linkedin.com/in/hamidreza-toloueinasab/)

## Citing

If this material helps your teaching or research, please cite it using the metadata in [`CITATION.cff`](CITATION.cff)
(GitHub shows a **Cite this repository** button in the sidebar).

## License

- **Code:** [MIT](LICENSE).
- **Figures and videos** in `episodes/*/media`: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reuse them freely with attribution to Hamidreza Toloueinasab.
- **Fonts** in `style/fonts`: Fraunces, Inter and Jost, all [SIL Open Font License 1.1](style/fonts). Equations and numbers use Computer Modern, which ships with matplotlib.
- **Logo:** the HT monogram (`style/logo.py`) is the author's personal mark and is not licensed for reuse.
