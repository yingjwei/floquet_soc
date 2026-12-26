# Changelog

## Unreleased — physics-reliability remediation

- **Wannier input audit** (`core/input_validation.py`, `input_validation.json`):
  spinors detection from the `.win` text (undeclared keyword warned), SOC
  occupancy without the erroneous factor 1/2, lattice/centre checks (centres
  never wrapped), Gamma-on-mesh check, automatic wsvec interpolation mode
  (no forced `use_ws_distance` off), Wannier90 `.wout` convergence audit and
  `compare_wsvec_modes` static/dressed comparison.
- **Physics validity criteria** (`solvers/validity.py`,
  `physics_validity.json`): five independent components (Bessel truncation,
  k-mesh, high-frequency expansion size, photon resonance in the time-averaged
  `H_0(k)` eigenbasis, Wannier interpolation) with configurable
  `ValidityThresholds`; harmonic convergence is never equated with van Vleck
  validity.  Configurable `validity` block.
- **Floquet state tracking** (`solvers/continuity.py`): global Hungarian
  overlap matching with duplicate-repair diagnostics and degenerate-subspace
  singular-value confidence; `track_field_continuation` from zero-field
  static eigenstates; `classify_floquet_modes` parent-referenced
  physical/photon-replica labels; explicit `BAND_TRACKING_AMBIGUOUS`;
  `quasi_tracking.npz` exported.  No re-sorting of folded quasienergies.
- **Tiered field gap scan** (`workflows/field_gaps.py`, `field_scan` CLI and
  `calc`): grids 21/31/41 with local refinement, disk-cached real-space
  effective Hamiltonians, exact evolution/Sambe cross-checks at key k points,
  polarization comparison at fixed amplitude, separate technical/physics
  validation, static gap convergence, PNG-free JSON/CSV diagnostics.
- **Performance**: vectorised Bessel ladder and LRU caching of real-space
  `H_p(R)` components shared across k points and solvers.
- **Outputs**: `effective_hr.npz`, `physics_validity.json`,
  `input_validation.json`, `quasi_tracking.npz`, `field_scan` product set;
  format correctness and physics reliability marked separately; no `wt.in`
  or topology modules added.
- **Tests**: `tests/test_remediation.py` covers input audit, validity
  criteria, state tracking, tiered scan, cache, and §9 acceptance criteria.

## 0.3.0 — final public release (light-field control of Wannier models)

This release narrows the package to a lightweight, standalone tool for
light-field control of Wannier tight-binding models.  The physical core
(Peierls drive, Fourier/Hamiltonian kernels, van Vleck, Sambe, time evolution,
effective real-space export) is unchanged relative to 0.2.0; the changes are
a strict reduction of the public feature boundary and a strengthened export
contract.

### Removal of the WannierTools interface

- Deleted `floquet_soc/io/wanniertools.py` and the `floquet_soc/io/`
  subpackage: no `wt.in` generation, no projector/surface/k-path templates,
  no executable detection, no subprocess runner, no run-status record.
- `workflows/dressed_export.py`: removed the `wt.in` block, the `wt_options`
  argument and the `wt_in` validation record.
- `workflows/run_input.py`, `cli.py`, `configs/mos2_1tp.json`,
  `thirdparty/MoS2-1Tp/` (removed `wt.in`), `tests/` and `docs/`: all
  WannierTools-specific interfaces removed.
- The package has no dependency on any external code and no longer generates
  input files for one.  `wannier90_hr.dat` remains a standard Wannier90 file
  that third-party codes can read.

### Removal of topology calculations

- Deleted `observables/topology.py`, `observables/topology_admission.py`,
  `observables/edge.py`, `observables/scan_topology.py` and
  `workflows/tiered.py`, together with their CLI commands, plot helpers,
  status rows, configuration blocks (`topology`, `edge`, `scan_topology`,
  `num_occupied`) and tests (`test_topology*.py`, `test_edge.py`,
  `test_tiered.py`, `test_fhs_and_admission.py`).
- `mnosp/layer.py` keeps only `layer_projectors`; layer-resolved Wilson loop
  and layer polarization were removed.
- `solvers/dispatch.py` now hosts the shared `hamiltonian_fn` dispatcher
  (previously in `observables/topology.py`).
- `observables` keeps the band/gap/spin helper functions used by `bands` and
  `export_dressed`.
- `calc` accepts `validate`, `bands`, `export_dressed` and `mnosp`.

### Strengthened light-dressed Wannier export

- `export_dressed` now writes `wannier90_hr.dat` (renamed from
  `effective_hr.dat`) in standard Wannier90 `_hr.dat` format: same number and
  order of orbitals as the input, all degeneracy weights one, 15 decimals, LF
  line endings.
- New `model_info.json` (schema `floquet_soc.model_info/1`) records the
  lattice, Wannier centres and their source, orbital order, SOC/spinor
  information, energy reference, drive parameters with units, solver,
  expansion order, harmonic truncation and export validation summary.
- New `bands_comparison.png` overlays static and light-dressed bands.
- New `tests/test_export_scenarios.py` covers zero field, linear, left/right
  circular and elliptical polarization, multi-orbital centre displacement,
  non-trivial `ndegen`, `wsvec` expansion and a real spinor dataset
  (`external_data`), comparing full `H(k)` matrices and eigenvalues read back
  by an independent parser.
- The exported file is the static effective Hamiltonian `H_eff(k)`; the
  Floquet quasi-spectrum remains data-only (`bands_quasi.dat`).

### Packaging

- Version 0.3.0 (`VERSION`, `floquet_soc/version.py`, `CITATION.cff`).
- `pyproject.toml` description/keywords, `README.md`, `docs/` and CI updated
  to the reduced feature set; CI asserts `wannier90_hr.dat`, `model_info.json`
  and `bands_comparison.png` and forbids removed modules in the wheel.

## 0.2.0 — first public release (superseded by 0.3.0)

This release turns the research codebase into a portable public package for
Linux workstations and HPC clusters.  Physical results and historical data
were preserved; the changes below are software engineering and documentation
improvements plus bug fixes found during the public release audit.

### Packaging and portability

- `pyproject.toml` targets Python >= 3.10 with `setuptools` build backend,
  `floquet-soc` and `wannier-tr-audit` console scripts.
- Removed personal paths, private dataset references, AI work logs and
  material-specific hard-coded fallbacks from the package.
- Removed the hard-coded element/orbital fallback table in
  `core/wannier.py::atoms_as_tau`; Wannier centres are now derived only from
  projection blocks or an explicit centres file.
- MIT license, `CITATION.cff`, `CONTRIBUTING.md`, English `README.md` and
  `docs/` (installation, quickstart, input reference, theory, validation,
  limitations).
- `floquet-soc init`, `examples.py` (self-contained Haldane/Qi-Wu-Zhang
  example), `--version`, `--overwrite`, and output-directory overwrite
  protection.
- Single input-file workflow: `floquet-soc run floquet.in --outdir runs`
  supports `validate`, `bands`, `export_dressed`, `topology`, `edge`,
  `scan_topology`, `mnosp`.
- `floquet-soc plot` renders exported band `.dat` files as 600 dpi PNG.

### Physics core

- `drives/peierls.py`: validated `Drive` parameters, single source of truth
  for `gamma`, `q0`, `a_ref` and `E_peak`; inconsistent `gamma`/`kA` inputs
  are rejected.
- Unified Fourier convention `H(t) = sum_p H_p exp(i p omega t)` and a shared
  high-frequency kernel `solvers/vv.py` with
  `H_eff = H_0 + sum_{q>0} [H_q, H_{-q}] / (q hbar omega)`.
- Modern `vv_order=0/1` interface; the legacy `order` argument is mapped
  explicitly and higher orders raise an error instead of silently changing
  meaning.
- High-frequency validity check (`high_frequency_check`) classifies
  `||corr||/(hbar omega)` into `ok/weak/marginal/invalid` and is a graded
  warning by default (`check_validity="warn"`), with optional `"raise"` and
  `"off"` modes.
- Bessel truncation guard replaced the fixed probe by the exact Parseval tail
  weight, reported as RMS for the maximum and actual bond couplings.
- `effective_hr.py` uses pairwise FFTs with explicit release of temporary
  arrays and a peak-memory estimate independent of `pmax`; the output remains
  an exact complex LF `_hr.dat` with `ndegen = 1`.

### Topology and WannierTools (removed in 0.3.0)

- Streaming Fukui-Hatsugai-Suzuki Chern number (`fhs_from_rows`) using the
  first, previous and current mesh rows, SVD link conditioning and plaquette
  phase diagnostics.
- `topology_admission.py` separates four categories: subspace topology,
  insulator gap (direct and indirect), numerical convergence and Floquet
  approximation status.  A positive direct gap with a negative indirect gap
  reports a subspace Chern number but not a Chern insulator.
- New `io/wanniertools.py` single `wt.in` generator: per-atom projector
  counts, SOC handling (`sum(projectors) = num_wann / 2`), lattice, occupancy,
  Fermi level, surface/slab options, `NEEDS_INPUT` reporting with
  `! MISSING:` comments, and a runner that records WannierTools version and
  exit code while keeping `validation_status = NOT_VALIDATED`.
- `dressed_export` now calls the generator and records its status in
  `validation.json`.
- Convergence report: `photon_sectors` now sweeps harmonic order
  `M = 1..4` at fixed `pmax`, isolating harmonic truncation from Bessel
  truncation; `bessel_tail`, `pmax`, `time_step` and `kpath_gap` checks
  reported separately.

### Tiered workflow (removed in 0.3.0)

- `workflows/tiered.py`: gap-only eigensolver subset, streaming FHS states,
  m0 photon-weight selection with modulo-`hbar omega` de-duplication, and
  `NOT_VALIDATED` status when the Sambe spectrum cannot be projected onto
  physical bands.

### Validation and tests

- New `tests/test_physics_core.py` covering drive validation, Parseval tail,
  Fourier convention, Hermiticity, van Vleck kernel, high-frequency
  classification, gauge covariance and `ndegen` handling.
- New `tests/test_fhs_and_admission.py` covering Haldane/Qi-Wu-Zhang,
  Kane-Mele, random U(N) gauge invariance, brute-force cross-check, streaming
  row iteration, topology-admission semimetal separation and the WannierTools
  run record (version/exit code, always `NOT_VALIDATED`).
- New public example end-to-end test path; `tests/test_effective_hr_export.py`
  checks the WannierTools generator with per-atom projectors.
- `tests/conftest.py` marks external-data tests and skips them with an
  explicit reason when datasets are absent; core tests are never skipped.
- CI runs Linux (Python 3.10/3.12) and Windows (3.12), checks that the core
  suite has zero skips, builds wheel/sdist, runs the public example from an
  installed wheel outside the source tree, runs all public benchmarks with
  failures blocking, and performs a release-hygiene scan.

### Performance and plotting

- BLAS/OpenMP thread control via `FLOQUET_SOC_THREADS` (applied before numpy
  is imported); standard vendor variables take precedence.
- `floquet_soc.benchmarks.performance` for 26/104/156/488-orbital synthetic
  models (timings, export memory estimate, process peak working set);
  measured results in `docs/performance.md`.
- `plot_style.py` is now a thin compatibility layer over
  `floquet_soc.plotting` (single publication-style baseline, `rc_context`,
  Agg backend, PNG-only at 600 dpi); `save_figure` rejects non-PNG suffixes.
