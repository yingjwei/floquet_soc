# Limitations and scope

## Scope

`floquet_soc` implements Wannier-based Floquet engineering in the
single-particle picture:

- periodic drives treated through the Peierls substitution (uniform vector
  potential, no light-matter gauge beyond dipole/Peierls);
- first-order high-frequency (van Vleck) expansion with commutator correction
  `[H_q, H_{-q}] / (q hbar omega)`, Sambe diagonalization and time evolution;
- Chern number, Berry curvature, anomalous and spin Hall conductivity, edge
  spectra, SOC decomposition, spin textures and nonlinear optical response
  within the independent-particle approximation;
- export of the light-dressed effective Hamiltonian and creation of
  WannierTools input files.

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

Tests marked `external_data` in the test suite exercise external/private
datasets that are not distributed with the package.  They are skipped with an
explicit reason when those datasets are absent, and are never part of the
core acceptance suite.  Their expected presence is detected by a local
configuration file (`configs/spinor_test.json`); if that file is absent the
corresponding tests are skipped.

## WannierTools

`floquet_soc` generates `wt.in` and can record a WannierTools run, but it
cannot validate WannierTools output on its own.  `validation_status` stays
`NOT_VALIDATED` until the external bands/WCC are compared with the independent
solver.  The generated `wt.in` reflects the current model of the effective
Hamiltonian; changes in model conventions require regenerating the file
through the single generator in `io/wanniertools.py`.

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
- The spin Hall conductivity output is a finite-frequency response on the
  sampled mesh; claims of quantized spin Chern numbers require a finite spin
  gap in the occupied subspace, which is reported as `WARN` when absent.
- Floquet quasienergies are defined modulo `hbar omega`; band ordering beyond
  one Floquet zone requires care.
- Topology admission distinguishes a gapped Chern insulator from a semimetal
  with a well-defined subspace Chern number; do not report the latter as a
  Chern insulator.
- External datasets and third-party WannierTools inputs are not shipped, and
  results from external tools are not automatically validated.
