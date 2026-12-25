# Public release audit — floquet_soc 0.2.0

> **Historical document.** This audit describes the 0.2.0 state of the
> package. In 0.3.0 all topology calculations and the WannierTools
> interface were removed from the public software; see `CHANGELOG.md`
> and `FINAL_EXPORT_VALIDATION.md` for the current feature boundary and
> validation results.

Date: 2026-12-25
Baseline tag: `public-release-baseline` → commit `142f2a9`
(an earlier worktree snapshot is `pre-public-release-2026-12-25`; a full
worktree archive and the removed private files are kept outside the
repository in an external archive directory: `worktree_backup_2026-12-25.tar.gz`
and `private/`).

## 1. Rollback

All changes are ordinary git changes on top of `public-release-baseline`.
To roll back the complete remediation:

```bash
git reset --hard public-release-baseline
```

To recover removed private/material files and historical reports for local
use (they are intentionally not part of the public repository):

```bash
# from the external archive directory (not part of the repository)
ls private/
tar -xzf worktree_backup_2026-12-25.tar.gz
```

No external service, database or data file was modified.

### Commit series

Changes are committed in six phase-scoped commits on top of `public-release-baseline`:

```
4af6936 P0-1: public packaging, Linux portability and repository cleanup
9f5757b P0-2: physics core validation and single-source drive parameters
c61ccd8 P0-3: streaming FHS, topology admission split and WannierTools generator
6e88f3f P1-1: performance guards, BLAS thread control and benchmark suite
5a8ee6a P1-2: unified CLI, public example and in-package plotting style
1ab693e P1-3: public documentation, CI matrix and release audit
```

Post-commit total vs. baseline: 186 files changed (21 added, 62 modified,
103 deleted), +6074 / −15770 lines. The full test suite and hygiene scan were
re-run on the committed tree with the same results as section 3.

## 2. Item-by-item source audit

Status values: **done** = implemented and covered by tests; **partial** =
implemented with the stated residual limitation; **n/a** = not applicable to
this release.

### P0-1 Public packaging, portability, Linux readiness

| Item | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| P0-1.1 | Remove personal paths, private material descriptions, AI work notes, material-specific hard-coded tables | Package and tracked docs scanned clean (0 hits): no user paths, no private material names, no private review/report files. Hard-coded `{N,V,Pb}` fallback removed from `core/wannier.py:488` (`atoms_as_tau` now raises if projections are absent; centres file required). Removed root analysis scripts and `tools/`/`floquet.py` personal entry points; archived outside repo. | done |
| P0-1.2 | Portable configuration / environment | `pyproject.toml` (setuptools, `requires-python >= 3.10`, MIT license expression, console scripts `floquet-soc`, `wannier-tr-audit`); no runtime dependency on repository files; examples generated in code (`examples.py:84`, `examples.py:171`). | done |
| P0-1.3 | English README, CITATION.cff, CONTRIBUTING.md, docs | `README.md`, `CITATION.cff`, `CONTRIBUTING.md`, `CHANGELOG.md`, `docs/README.md`, `docs/installation.md`, `docs/quickstart.md`, `docs/input_reference.md`, `docs/theory.md`, `docs/validation.md`, `docs/limitations.md`, `docs/performance.md`, `docs/acceptance-log.md`. | done |
| P0-1.4 | pip install and wheel/sdist run outside repository | `python -m build` succeeds; wheel installed into a fresh prefix outside the repo and `floquet-soc example/run/plot` executed from an empty temp dir (see `docs/acceptance-log.md` §3); sdist installs and validates outside the repo (§4). | done (Linux pending CI) |
| P0-1.5 | Remove private/historical data from repository | 103 files deleted: private configs, historical reports/release notes, personal scripts, `tools/`, a private thirdparty material directory, test debt/fetch tools. Public benchmark data (`benchmarks_data/Pt` with README/provenance, thirdparty MoS2-1Tp with README) retained, licenses reviewed in their README files. | done |

### P0-2 Physics core

| Item | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| P0-2.1 | `drives/peierls.py` parameter validation and single source for `q0/gamma/E_peak` | `Drive.__init__` (`drives/peierls.py:82`) validates finite/positive `hw`, non-negative `gamma`, positive `a_ref`, consistent `gamma = amplitude*a_ref`, polarization/ellipticity/sign/e1/e2; `A0`, `q0`, `e_peak` are derived properties; `pmax < 0` rejected. Tested in `tests/test_physics_core.py::TestDriveSingleSource` (11 invalid-parameter cases). | done |
| P0-2.2 | Unified Fourier convention `H(t)=ΣH_p exp(ipωt)`, new `vv_order=0/1`, legacy `order` meaning frozen | `solvers/vv.py:47` (`resolve_vv_order`: legacy `1->0`, `2->1`, simultaneous conflicting arguments rejected, higher order raises); `drives/peierls.py` uses `exp(+i p ωt)`; `solvers/effective.py`, `mnosp/van_vleck.py` both call `vv_correction`. Tested in `TestFourierConventionAndHermiticity` and `TestVanVleckKernel`. | done |
| P0-2.3 | Graded high-frequency validity check (not forced by default) | `solvers/vv.py:106` `high_frequency_check` returns `ok/weak/marginal/invalid` and `PASS/WARN/FAIL`; `handle_high_frequency` defaults to `"warn"` (`HighFrequencyWarning`), `"raise"` throws `HighFrequencyNotValid` above ratio 0.5, `"off"` disables. Used by `solvers/effective.py` and `mnosp/van_vleck.py`. Tested in `TestVanVleckKernel`. | done |
| P0-2.4 | Bessel truncation guard by Parseval tail instead of fixed 8-order probe | `drives/peierls.py:309` `_bessel_tail_weight` computes `1 - J0^2 - 2Σ_{n=1..pmax} Jn^2`; `peierls_hr_components` reports RMS tail for `g_max` and actual bonds, warns above `1e-3`; duplicate validation removed. Tested in `tests/test_physics_core.py::TestBesselParseval`. | done |
| P0-2.5 | ndegen applied once, wsvec, `d = R + τ_j − τ_i`, missing-centre approximation level, symmetry/gauge tests | `core/wannier.py` fallback centres flagged in `tau_source`; `_hr_arrays` uses wsvec expanded arrays when present; tests cover orbital reordering covariance, R-translation gauge phase, zero-field limit, Hermiticity, k periodicity, ndegen applied once (`tests/test_physics_core.py::TestSymmetriesAndGauge`, `TestFourierConventionAndHermiticity`). | done |
| P0-2.6 | `workflows/tiered.py`: analytic model not misused as van Vleck reference; no duplicate m0 state selection; one-to-one modulo-hw matching; `NOT_VALIDATED` when unidentifiable | `tiered.py:303` `_select_sambe_physical` sorts by m0 photon weight and deduplicates modulo `hbar omega`; `run_exact` (`:358`) uses `hasattr(model, "HR")` to choose Wannier van Vleck vs analytic `effective`, sets `status = NOT_VALIDATED` when physical states cannot be identified; `_gap_mesh` (`:155`) gap-only subset. Covered by `tests/test_tiered.py`. | done |
| P0-2.7 | Export `effective_hr.py` exact, complex, ndegen=1, LF 7-column hr | `solvers/effective_hr.py:87` pairwise FFT convolution (pair temporaries released); output written by `write_hr` with LF endings and `ndegen=1`; read-back test verifies matrix/spectrum/Hermiticity/zero-field (`tests/test_effective_hr_export.py`). | done |

### P0-3 Topology and WannierTools

| Item | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| P0-3.1 | Unified streaming FHS (first + previous + current row, slogdet/SVD, min singular value, plaquette phase, periodic boundaries) | `observables/topology.py:262` `link_phase_sv` uses `slogdet` + SVD; `:291` `fhs_from_rows` streams rows; `chern_plaq`, `fhs_from_mesh`, `chern_states` all route through it. Tests: `tests/test_fhs_and_admission.py` (QWZ ±1, Kane-Mele C=0, random U(N) gauge, brute-force cross-check, streaming consumption, row-width error). | done |
| P0-3.2 | `topology_admission.py` separates subspace topology / insulator gap / convergence / Floquet approximation; direct gap positive + indirect gap negative reports subspace Chern only | `observables/topology_admission.py:42` `mesh_metrics` (direct/indirect gap, VBM/CBM, min link SV, max plaquette phase, C); `:100` `admission_check` returns `checks`, four `categories`, `classification`, `is_chern_insulator`, `subspace_chern_valid`, `subspace_chern`; status rules keep old top-level semantics. Tests incl. 3-band semimetal with C=-1 subspace (`test_direct_gap_open_indirect_gap_closed_is_not_chern_insulator`). | done |
| P0-3.3 | New `io/wanniertools.py` single generator: per-atom PROJECTORS, SOC count, lattice, occupancy, energy zero, bulk/slab paths and surface, `NEEDS_INPUT`, `NOT_VALIDATED`, WT version/exit code record | `io/wanniertools.py:94` `projector_counts` (projection block first, Wannier-centre matching second; validates `sum*nspin == num_wann`), `:216` `build_wt_input` (bulk/slab k paths, surface, slab options, `! MISSING:` comments), `:413` `detect_wt_version`, `:429` `run_wanniertools` (records version, exit code, stdout/stderr tail; keeps `validation_status = NOT_VALIDATED`). Integrated in `workflows/dressed_export.py` (writes LF `wt.in`, records `wt_in` block in `validation.json`). Tests: rewritten `test_wt_in_projectors_are_per_atom` (156-orbital model: 4×6+9×6 projectors, SOC=1, NumOccupied=78, READY; missing atoms → NEEDS_INPUT) and `test_run_wanniertools_records_version_and_exit_code` (mocked subprocess). | done |
| P0-3.4 | `effective_hr.py` pairwise FFT release and peak memory estimate | `estimate_bytes` (`:60`) reports pmax-independent peak (`4` output matrices + input grid); `effective_real_space` (`:87`) releases pair temporaries; clears old arrays. Tests in `test_effective_hr_export.py`; benchmark in `docs/performance.md`. | done |

### P1-1 Performance

| Item | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| P1-1.1 | Gap-only eigvalsh/eigh subset; streaming FHS memory O(nk·nw·nocc); FFT release/memory; BLAS threads; 26/104/156/488 synthetic benchmark with real hardware data | `tiered.py:66` `mesh_eigensystem` uses `eigh(..., subset_by_index=[0,n_occ])`; `tiered.py:155` `_gap_mesh` uses `eigvalsh(subset_by_index=[n_occ-1,n_occ])`; FHS streams rows; `floquet_soc/__init__.py` handles `FLOQUET_SOC_THREADS` before numpy import; `floquet_soc/benchmarks/performance.py`; measured numbers in `docs/performance.md` (26: 5/4/6 ms, 1.1 MB; 104: 88/115/86 ms, 18.0 MB; 156: 190/258/201 ms, 40.5 MB; 488: 2.06/4.44/2.10 s, 396.1 MB estimate, 811.7 MB peak RSS). | done |

### P1-2 CLI and plotting

| Item | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| P1-2.1 | Unified input file/CLI supports `bands`, `export_dressed`, `topology`, etc.; `num_occupied` vs `num_electrons` distinct | `core/input_file.py` KEYWORDS incl. `num_occupied`, `fermi_ev`; `workflows/run_input.py` `CALC_NAMES = validate, bands, export_dressed, topology, edge, scan_topology, mnosp`; `_n_occ` precedence documented; `run_calc_bands` (`bands_static/effective.dat/npz/png`), `run_calc_export_dressed`; `docs/input_reference.md`. Tests `tests/test_run_input.py`, `tests/test_input_file.py`. | done |
| P1-2.2 | `--version/--help`, `validate`, `plot`, `init`, `example`; no overwrite of non-empty output | `cli.py:173` validate, `:2131` run with `--overwrite`, `:2170` init, `:2184` example, `:2202` plot; `run_all` pre-checks each target dir and refuses non-empty unless `--overwrite`; verified outside repo (second run exit 1). | done |
| P1-2.3 | Integrate plot style into in-package plotting, rc_context, white background/black axes, 600 dpi PNG, save dat/npz | `floquet_soc/plotting.py` single baseline (`BASE_RC`, `PRESETS`, `apply` using `plt.rc_context`, `save_png` PNG-only 600 dpi, `save_data` `.npz`); `plot_style.py` is now a thin compatibility adapter over `plotting` (no second style); a second-generation standalone plotting script archived/removed; `tests/test_effective_hr_export.py` plot-status schema check expects `PASS` with `module/preset/backend/rule` or `BLOCKED`. | done |

### P1-3 Documentation, validation, CI, release

| Item | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| P1-3.1 | README/quickstart/installation/input_reference/theory/limitations/validation | All under `docs/` and linked from `README.md`; `docs/README.md` index. | done |
| P1-3.2 | Remove unverified historical quantitative claims (behaviour of previous-material reports), keep only validated current model results | Historical reports under old `docs/` removed from repository (archived); new docs describe only software behaviour and current analytic example/tests; README no longer cites unverified material Chern values. | done |
| P1-3.3 | CI Linux-first, minimum version, wheel/sdist, outside-repo CLI, public example, external marker/skip, core no-skip, benchmarks blocking | `.github/workflows/ci.yml`: tests on ubuntu 3.10/3.12 + windows 3.12; core test step fails on any SKIPPED; build job verifies wheel/sdist contents and runs example from wheel/sdist in fresh venv outside repo, checks C=-1, validation PASS, convergence PASS, wt.in READY/NOT_VALIDATED, overwrite refusal; benchmarks job fails on any benchmark error; hygiene job scans tracked files. | done (workflow not executed locally) |
| P1-3.4 | Release scan: no personal paths/private data/residual material names/AI logs/caches | Hygiene script passes locally with 0 issues over tracked files; `.gitignore` excludes local tool directories, outputs, build/dist, caches; `MANIFEST.in` prunes benchmark data/thirdparty/outputs/.github. | done |
| P1-3.5 | PyPI publication only with user confirmation; do not publish automatically | No publish job or upload command included in CI; only build/install artifacts. | n/a (intentionally not done) |
| P1-3.6 | Deliverables: audit, changelog, Linux acceptance log, performance report, README/tutorial, risks, modified-file list, rollback | `PUBLIC_RELEASE_AUDIT.md` (this file), `CHANGELOG.md`, `docs/acceptance-log.md`, `docs/performance.md`, `README.md` + `docs/`, risk list below, file list below, rollback above. | done |

## 3. Verification results (actual local run)

Environment: Windows 11, Python 3.13.14, numpy 2.5.4, scipy 1.18.1,
matplotlib 3.11.2; threads pinned to 1; `MPLBACKEND=Agg`.

- `pytest -o addopts="" -q`: **464 passed, 36 skipped, 107 subtests passed**
  (all skips are `external_data`; see `docs/acceptance-log.md`).
- `pytest -o addopts="" -q -m "not external_data"`: **464 passed, 36 deselected,
  0 skipped**.
- `python -m build`: wheel 97 files, sdist 177 entries; no tests/benchmark
  data/outputs/PDF in wheel.
- Wheel installed to a fresh prefix outside repo: `--version`, `example`,
  `run`, `plot` all succeed; topology C = -1.000000; read-back validation PASS
  (max matrix diff 2.00e-15 eV, spectral 2.33e-15 eV, Hermiticity 2.48e-16 eV,
  zero-field 0.0); convergence overall PASS (pmax 1.59e-10 eV, Bessel tail
  2.82e-5, time-step 2.09e-5 eV, photon sectors M=4 mismatch 2.39e-5 eV,
  M3→M4 increment 2.13e-14 eV); `wt.in` READY / NOT_VALIDATED; second `run`
  refused with exit code 1.
- sdist installed outside repo: `--version`, `example`, `validate` exit 0
  (PASS 8, SKIP 1 for no spin source).
- All 7 public benchmarks pass (`rashba`, `rashba_dresselhaus`,
  `floquet_rashba`, `pt`, `spin_degenerate`, `magnetic_soc`, `kane_mele`).
- 26/104/156/488-orbital synthetic benchmark numbers recorded in
  `docs/performance.md`.

## 4. Modified file list

`git diff --stat public-release-baseline` (before commit): 165 files changed,
+3099/−15770, plus 20 new files. Grouped list:

**New files**
- `CITATION.cff`, `CONTRIBUTING.md`, `CHANGELOG.md`, `PUBLIC_RELEASE_AUDIT.md`
- `docs/README.md`, `docs/installation.md`, `docs/quickstart.md`,
  `docs/input_reference.md`, `docs/theory.md`, `docs/validation.md`,
  `docs/limitations.md`, `docs/performance.md`, `docs/acceptance-log.md`
- `floquet_soc/examples.py`, `floquet_soc/plotting.py`,
  `floquet_soc/io/__init__.py`, `floquet_soc/io/wanniertools.py`,
  `floquet_soc/solvers/vv.py`,
  `floquet_soc/benchmarks/performance.py`
- `tests/conftest.py`, `tests/test_physics_core.py`,
  `tests/test_fhs_and_admission.py`

**Modified files (core/package)**
- `.github/workflows/ci.yml`, `.gitignore`, `MANIFEST.in`, `pyproject.toml`,
  `VERSION`, `README.md`
- `floquet_soc/__init__.py`, `version.py`, `cli.py`, `cli_plotting.py`,
  `plot_style.py`
- `floquet_soc/core/{wannier,config_schema,input_file,model_factory,chk,symmetry,u_mat,spin_operator,spin_wannier}.py`
- `floquet_soc/drives/peierls.py`
- `floquet_soc/mnosp/{van_vleck,fermi,self_energy,self_energy_fixed}.py`
- `floquet_soc/solvers/{effective,effective_hr,evolution}.py`
- `floquet_soc/observables/{topology,topology_admission,edge,rashba_fit,spin_plot,spin_texture_map,_semantic_report,_semantic_scan}.py`
- `floquet_soc/workflows/{dressed_export,run_input,tiered,legacy_gap_tools}.py`
- `floquet_soc/validation/{tolerances,wannier_audit}.py`
- `floquet_soc/benchmarks/{__init__,floquet_rashba,pt}.py` (material names
  generalised; the material-specific benchmark module removed)
- `tests/{conftest,test_commercial_p0,test_config_schema,test_effective_hr_export,test_fallback_centres,test_floquet_reference,test_input_file,test_mnosp_port,test_soc_decomposition,test_spin_wannier,test_stage_a/b/c/d,test_u_mat,test_validation_protocol,test_wsvec,test_ws_grid}.py`
  (external-data tests marked via `conftest.py`, material names generalised,
  WT generator test rewritten)

**Deleted from repository** (archived outside):
- root historical analysis scripts (material-specific scripts and local
  install helpers), personal documents (review briefs, directory/coding notes,
  old changelog)
- old `docs/**` historical reports/release notes, private `configs/*.json`
  and input files, `tools/**`, a private thirdparty material POSCAR,
  retired tests (`test_debt_monitor.py`, `test_fetch_data.py`)

## 5. Unresolved risks and limitations

1. **Linux not executed locally.** The development host is Windows; WSL and
   Docker are unavailable/blocked.  All file outputs are LF, paths are
   `os.path`-based, and Linux CI is added (`.github/workflows/ci.yml`), but
   the Linux job has not been run in this environment.  First action after
   pushing to GitHub: confirm the `tests`, `build-and-install`, `benchmarks`
   and `hygiene` jobs are green on `ubuntu-latest`.
2. **Python 3.10/3.12 not executed locally.** Local interpreter is 3.13.14;
   the CI matrix covers 3.10 and 3.12.
3. **WannierTools is not installed.** The generator and run-record logic are
   tested with a mocked subprocess; `wt.in` is generated and statically
   checked, and `validation_status` intentionally remains `NOT_VALIDATED`
   until an external WannierTools run is compared with the independent
   solver.
4. **External-data tests (36) are skipped** in the public package because the
   underlying Wannier90 datasets are not distributed.  They are explicitly
   marked `external_data` and no core test is skipped; three of them
   (previously tied to a private material) are documented as dormant
   validation helpers rather than executable public tests.
5. **WannierTools export physical scope.** The exported `effective_hr.dat`
   is the first-order high-frequency effective model; validity depends on the
   high-frequency ratio and convergence settings reported in
   `convergence.json`.  Second-order van Vleck, full dipole-gauge light-matter
   coupling and anomalous-winding terms remain roadmap items and are not
   claimed.
6. **Performance numbers** come from one Windows workstation; Linux/HPC
   timings will differ with BLAS/CPU.  Peak RSS reporting on POSIX uses
   `ru_maxrss * 1024` (KiB units on Linux) and on Windows
   `GetProcessMemoryInfo`; this was verified on Windows only.
7. **Local `outputs/` directory** from test/CLI runs exists in the working
   tree but is git-ignored and excluded from sdist/wheel; it is not part of
   the release artifact.
