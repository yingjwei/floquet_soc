# Changelog

## 0.2.0 — public release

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

### Topology and WannierTools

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

### Tiered workflow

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
