# Limitations and scope

## Scope

`floquet_soc` implements Wannier-based Floquet engineering in the
single-particle picture:

- periodic drives treated through the Peierls substitution (uniform vector
  potential, no light-matter gauge beyond dipole/Peierls);
- first-order high-frequency (van Vleck) expansion with commutator correction
  `[H_q, H_{-q}] / (q hbar omega)`, Sambe diagonalization and time evolution;
- static and light-dressed band structures, direct and indirect gaps, spin
  band character and spin expectations, SOC decomposition, and nonlinear
  optical response within the independent-particle approximation;
- export of the light-dressed effective Hamiltonian as a standard Wannier90
  `wannier90_hr.dat` file with independent read-back validation.

It does not include electron-electron interactions, phonons, multi-photon
ionization, non-perturbative light-matter coupling beyond the Peierls phase,
or a second-order high-frequency expansion (Schrieffer-Wolff / higher
commutators) as a production feature.  Such extensions are natural
follow-ups but are intentionally not presented as validated capabilities.

## High-frequency expansion domain

The van Vleck expansion requires `||H_eff - H_0|| < hbar omega`.  The code
classifies the ratio `||corr|| / (hbar omega)` and warns when it exceeds 0.1;
above 0.5 with `check_validity="raise"` it raises
`HighFrequencyNotValid`.  In the intermediate regime results are not
quantitative; use the Sambe or evolution solver and check convergence.

## Truncation

`pmax` truncates the Bessel/Fourier expansion of `exp(i A(t).d)`.  A
Parseval tail weight above `1e-3` triggers `TruncationWarning`.  Use
`convergence.json` rather than a fixed rule of thumb to choose `pmax`.

## Wannier input data

The package contains no DFT or Wannier90 datasets of real materials.  The
public example is an analytic two-band model written in Wannier90 format.

Tests marked `external_data` in the test suite exercise external datasets
that are not distributed with the package (for example the public spinor
dataset in `thirdparty/`).  They are skipped with an explicit reason when
those datasets are absent, and are never part of the core acceptance suite.

## Exported Hamiltonian vs. Floquet quasi-spectrum

`export_dressed` writes the static light-dressed effective Hamiltonian
`H_eff(k)` as `wannier90_hr.dat`.  The full Floquet quasi-energy spectrum is
saved separately as `bands_quasi.dat` (data only) and is deliberately not
converted to a static `_hr.dat`.  Do not use the exported file as if it
reproduced the full quasi-spectrum; the two agree only in the
high-frequency regime where the first-order expansion is valid.

## Numerical performance

The streaming FHS implementation reduces memory to the occupied subspace
(`n_occ` bands) and keeps only three mesh rows in memory.  The effective
real-space export uses pairwise FFTs and estimates peak memory before
allocating; the estimate is available in the error message when the
configured limit is exceeded.  For very large models (hundreds of Wannier
functions) the cost is dominated by dense diagonalizations at each k point;
set BLAS threads appropriately on HPC nodes.

## Plotting

Figures are written as PNG only (600 dpi) with a fixed publication-style
baseline (white background, black axes, inward ticks).  There is no PDF/SVG
output path by design.  A missing preferred font falls back to available
sans-serif fonts; only appearance changes, not numbers.

## Known limitations

- The first-order van Vleck expansion is not valid when the drive is
  strong relative to the band gaps or when multi-photon resonances occur.
- Floquet quasienergies are defined modulo `hbar omega`; band ordering beyond
  one Floquet zone requires care.
- When no `centres` file is given, Wannier centres are approximated from the
  `begin projections` block of the win file; this affects Peierls phases and
  is flagged in `model_info.json`.
- External datasets and third-party tight-binding codes are not shipped; the
  package does not run external codes, and downstream results of those codes
  are outside the scope of its validation report.
