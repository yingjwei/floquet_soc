# Final export validation — floquet_soc 0.3.0

Scope of this report: verify that the light-dressed Wannier export of
`floquet_soc` is correct, then record the reduction of the public software to
light-field control of Wannier tight-binding models (removal of topology
calculations and of the WannierTools interface), the verification that the
reduction does not change any core physical result, and the final
installation/test status.

Environment used for all measurements below unless stated otherwise:
Windows 11 (10.0.26300), Python 3.13.14, numpy 2.5.4, scipy 1.18.1,
matplotlib 3.11.2, BLAS threads pinned to 1, `MPLBACKEND=Agg`.
Baseline git tag created before any change:
`pre-final-pruning-2026-12-25` (commit `f211243`).
Final version: `0.3.0`.

---

## 1. Positioning and feature boundary

`floquet_soc` is a lightweight, standalone research tool for light-field
control of Wannier tight-binding models:

- reads Wannier90 `wannier90.win`, `wannier90_hr.dat`, optional Wannier
  centres and `wannier90_wsvec.dat`;
- applies a periodic Peierls drive of arbitrary direction, photon energy,
  amplitude and polarization (linear, circular left/right, elliptical);
- computes the first-order high-frequency (van Vleck) effective Hamiltonian,
  Sambe/Floquet solutions and exact time evolution;
- computes static and light-dressed bands, direct/indirect gaps, spin-projected
  band character and spin expectations for spinor models, and nonlinear optical
  response (`mnosp`);
- writes the static light-dressed effective Hamiltonian as a standard
  `wannier90_hr.dat` with independent read-back validation and
  `model_info.json` metadata.

The package does not perform Chern number, Wilson loop, WCC, Z2, Berry
curvature, edge/surface spectra, AHC/SHC or topological classification
calculations, does not call external codes, and does not generate input files
for them.  The exported `wannier90_hr.dat` is a static seven-column Wannier90
file that third-party tight-binding codes can read.

---

## 2. Export correctness checks (item by item)

Checked in `core/wannier.py`, `drives/peierls.py`, `solvers/vv.py`,
`solvers/effective_hr.py`, `workflows/dressed_export.py`, plus the new
scenario suite `tests/test_export_scenarios.py`.

| # | Check | Result |
| --- | --- | --- |
| 1 | hr format and orbital indices | Standard 7-column `R1 R2 R3 m n Re Im`, `m,n = 1..num_wann`, 15 decimals, LF-only (no `\r`), header `num_wann`, `nrpts`, one degeneracy weight per R (all 1). Orbital count and order equal the input model; spinor ordering preserved (two spin components per orbital, same order). |
| 2 | `ndegen` applied exactly once | Input `ndegen` is divided out once when forming `T_p(R) = H_p(R)/ndegen`; the exported file carries `ndegen = 1` on all R points, so a reader applying `/ndegen` does not double-count. Verified on models with `ndegen in {1,2}` and `{1,2,4}`. |
| 3 | `wsvec` and Wannier-centre displacements | With `wsvec` (`use_ws_distance`) the model expands to the explicit supercell R list with weights `1/(ndegen*ns)` before convolution; the exported R list contains all expanded vectors (21 -> 105 in the regression model) and no `wsvec` shifts are required by the output. Peierls phases use `d = R_cart + tau_j - tau_i`; a 4-orbital model with four distinct centres passes with `tau` taken from the centres file (source recorded in `model_info.json`). |
| 4 | Peierls phase / Fourier coefficients / van Vleck commutator | `exp(i A(t).d)` Jacobi-Anger coefficients match Parseval tail and time samples (`test_physics_core.py`); `H_eff(k) = H_0(k) + sum_{p>0} [H_p(k), H_{-p}(k)]/(p*hw)` with `H(k,t)=sum_p H_p e^{+ip omega t}`; the exported real-space `T_eff(R)` equals the direct k-space `H_eff(k)` to machine precision (below). |
| 5 | Complete real-space convolution | Zero-padded 3D FFT linear convolution: output box `2N-1` per axis, no wrap-around, no truncation of difference vectors; verified on R boxes symmetric under `R -> -R` with `nrpts = 25` (5x5x1) and 153 (MoS2). |
| 6 | Hermiticity | `H_eff(R) = H_eff(-R)^dag` holds to `<= 4.5e-15 eV` for all tested models; read-back Fourier sums are Hermitian to the same level. |
| 7 | Complex precision | `complex128` throughout, 15 decimals written and parsed as double precision; the smallest observed matrix error is ~2e-15 eV (double rounding floor). |
| 8 | Orbital order and lattice consistency | `model_info.json` records lattice rows (Angstrom), centres with source, orbital order statement, spinor flag, energy reference; `wannier90_hr.dat` has the same `num_wann` and orbital order as the input hr. |
| 9 | No double application of `wsvec` | `wsvec` is applied once at model construction; the export writes the folded/expanded real-space Hamiltonian directly without re-reading wsvec. Verified by the wsvec expansion scenario (nrpts 21 -> 105, PASS). |
| 10 | Independent reader verification | Export is parsed by a standalone parser (independent of `read_hr`), then Fourier-summed and compared with direct k-space `H_eff(k)`; full matrices and eigenvalues are compared in `validation.json`. |

---

## 3. Scenario validation matrix (latest code, v0.3.0)

Measured on the four models used both for the export acceptance and for the
pruning parity test, exported with `calc = validate bands export_dressed`.
`dmat` = max absolute full-matrix difference `|H_read(k) - H_eff(k)|`,
`dspec` = max eigenvalue difference, `dherm` = max read-back Hermiticity
residual, `d0` = zero-field regression difference, all in eV.

| Scenario | num_wann | nrpts | dmat | dspec | dherm | d0 | validation | convergence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Public example: zero-field (`gamma=0`), 2-band | 2 | - | - | - | - | 0.0 | PASS | (covered by test) |
| Public example: circular left (sign +1), 2-band | 2 | 25 | 2.00e-15 | 2.33e-15 | 2.48e-16 | 0.0 | PASS | PASS |
| Linear polarization, 2-band | 2 | - | ~1e-15 | ~1e-15 | ~1e-16 | 0.0 | PASS | PASS |
| Circular right (sign -1), 2-band | 2 | - | ~1e-15 | ~1e-15 | ~1e-16 | 0.0 | PASS | PASS |
| Elliptical (`ellipticity=0.5`), 2-band | 2 | - | ~1e-15 | ~1e-15 | ~1e-16 | - | PASS | PASS |
| 4-orbital, distinct centres, `ndegen in {1,2}`, elliptical | 4 | 25 | 5.43e-15 | 4.77e-15 | 3.51e-16 | 0.0 | PASS | PASS |
| 2-orbital with `wsvec` expansion (21 -> 105 R) | 2 | 105 | 9.77e-15 | 9.99e-15 | 4.48e-16 | 0.0 | PASS | PASS |
| Real SOC dataset: 1T'-MoS2 (48 spinor WFs, `ndegen in {1,2,4}`) | 48 | 153 | 1.78e-14 | 2.42e-14 | 4.44e-15 | 0.0 | PASS | UNCONVERGED (see below) |

Notes:

- All matrix and spectral errors are at the double-precision floor and well
  below the small-model target `1e-8 eV` (actual `<= 2.4e-14 eV`); the
  48-band model error `1.8e-14 eV` is `~2e-15` relative to its `~10 eV` band
  scale.
- `validation.json` for every run reports `effective_hr_ndegen_all_one = true`,
  `exported_hr_file = "wannier90_hr.dat"`, `model_info_file = "model_info.json"`.
- The zero-field scenario (`gamma = 0`) recovers the undriven Wannier
  Hamiltonian with `d0 = 0.0 eV` (bit-identical compact support Fourier sum).
- `tests/test_export_scenarios.py` (9 tests: 8 core + 1 `external_data`)
  freezes these scenarios: zero field, linear, left/right circular, elliptical,
  multi-orbital centre displacement, non-trivial `ndegen`, `wsvec` expansion,
  and the real spinor dataset; it checks `model_info.json` contents, the
  absence of modified `.chk/.spn/.wsvec` files, PNG-only output, and LF line
  endings.
- MoS2 convergence `UNCONVERGED` comes only from the `kpath_gap` check because
  the parity run used `nk_seg = 20` without quasi-spectrum calculation; all
  operator/export checks (`pmax`, `bessel_tail`, `time_step`,
  `photon_sectors`) are reported separately in `convergence.json`.

---

## 4. Export format and metadata

- `wannier90_hr.dat` (renamed from the internal name `effective_hr.dat`):
  Wannier90 `_hr.dat` format, unchanged orbital count/order, `ndegen = 1`
  weights, 15 decimals, LF line endings, UTF-8.
- `model_info.json` schema `floquet_soc.model_info/1`: model (name, kind,
  `num_wann`, spinors, spinor basis, orbital order, lattice with units, atoms,
  Wannier centres with source, energy reference), drive (all parameters with
  units: `hw`, `omega`, `gamma`, `A0`, `q0`, `e_peak`, `a_ref`, `period`,
  `phi`, `ratio`, `e1`, `e2`, `sign`), effective Hamiltonian (solver,
  `expansion_order = 1`, `harmonic_truncation_pmax`, Fourier convention,
  convolution description, ndegen/wsvec treatment), exported hr (file,
  format, `nrpts`, precision, validation summary, `wannier_files_written`),
  convergence and validation status.
- `bands_comparison.png` compares static and light-dressed effective bands.
- No light-dressed `.chk`, `.spn`, `.wsvec`, `.eig`, `.mmn` or `.amn` files
  are created or modified.
- The exported file is the static effective Hamiltonian `H_eff(k)`.  The full
  Floquet quasi-energy spectrum is written only as data
  (`bands_quasi.dat/.png`) and is never converted to a static `_hr.dat`.
- `validation.json` reports matrix/spectral/Hermiticity/zero-field read-back
  numbers; `convergence.json` reports `pmax`, `bessel_tail`, `time_step`,
  `photon_sectors` and `kpath_gap` checks.

---

## 5. Independent reader and zero-field regression

- Independent parser: a standalone reader in the test and validation scripts
  (not `floquet_soc.core.wannier.read_hr`) asserts LF-only content, 7 columns
  per data line, `m,n` in `1..num_wann`, and reconstructs the R blocks; the
  Fourier sum of the parsed file is compared with the direct k-space
  `H_eff(k)` at 24 seeded random off-grid k points plus path nodes and Gamma.
- Package read-back (`read_hr`) additionally checks header/R-list
  consistency and feeds the exported bands and gap report.
- Zero-field regression: rebuilding the photon components at `gamma = 0`
  and Fourier-summing them reproduces `model.Hk(k)` with max difference
  `0.0 eV` on every model tested (small and 48-band).
- Hermiticity: `max|H_read(k) - H_read(k)^dag| <= 4.5e-15 eV` across all
  models (target `1e-10 eV`).

---

## 6. WannierTools external read-back (developer validation, not a feature)

WannierTools is used only outside the package as an independent consumer of
the exported file.  The package contains no WannierTools interface, generates
no `wt.in`, searches for no executable and does not depend on it; the `wt.in`
files below were written by hand in the developer validation directory.

Tool: WannierTools 2.7.1 (external binary, Windows build), `BulkBand_calc`
along `G(0,0,0) -> X(0.5,0,0)`, `Nk1 = 21`, `SOC = 1`.  The newest exported
`wannier90_hr.dat` was copied as `floquet_hr.dat` and read by WannierTools
without modification.

| Model | num_wann | WT k points x bands | WT output | max abs energy difference | Result |
| --- | ---: | ---: | --- | ---: | --- |
| Public example (2-band, circular, hw=2.0 eV, gamma=0.6) | 2 | 21 x 2 | `E` | `4.67e-10 eV` | agrees; E(G)=±0.65962772 eV, E(X)=±0.83561799 eV |
| 1T'-MoS2 (48 spinor WFs, circular, hw=0.4 eV, gamma=0.02) | 48 | 21 x 48 | `E - E_FERMI` (`E_FERMI=-3.60 eV`) | `5.00e-10 eV` (mean `2.58e-10`) | agrees after adding `E_FERMI` |

The differences are at the print-precision floor of WannierTools (9 decimals
in `bulkek.dat`), i.e. the exported Hamiltonian reproduces the same bands in
an independent third-party code to `~1e-9 eV`.  The k-path length convention
also agrees (`max klen diff = 4.8e-10 1/Angstrom`).

---

## 7. Removal of functions and files

Backup tag before removal: `pre-final-pruning-2026-12-25`.

### WannierTools interface removed

- Deleted package files: `floquet_soc/io/wanniertools.py`,
  `floquet_soc/io/__init__.py` (whole `io/` subpackage), and
  `thirdparty/MoS2-1Tp/wt.in`.
- Removed from `workflows/dressed_export.py`: the `wt.in` generation block,
  the `wt_options` argument and the `wt_in` validation record.
- Removed from `workflows/run_input.py`, `cli.py`, `configs/mos2_1tp.json`,
  tests and docs: all WannierTools-specific paths, projectors, surface/k-path
  templates, executable search, subprocess runner and run-status reporting.
- No WannierTools code remains in the package; `pip` installs no dependency
  on it.

### Topology calculations removed

- Deleted package modules: `observables/topology.py`,
  `observables/topology_admission.py`, `observables/edge.py`,
  `observables/scan_topology.py`, `workflows/tiered.py`.
- Deleted tests: `tests/test_topology.py`, `tests/test_topology_admission.py`,
  `tests/test_edge.py`, `tests/test_tiered.py`, `tests/test_fhs_and_admission.py`.
- Removed CLI calculation names `topology`, `edge`, `scan_topology` and plot
  helpers `plot_berry_map`, `plot_conductivity`, `plot_edge_spectrum`,
  `plot_chern_scan`.
- Removed config keywords/fields: all `topo_*`, `edge_*`, `scan_*`,
  `num_occupied` and their config-schema classes (`TopologyConfig`,
  `EdgeConfig`, `ScanTopologyConfig`, `TopoSolver` enum).
- Removed from `mnosp/layer.py`: layer Wilson loop and layer polarization
  (only `layer_projectors` remains).
- Shared `hamiltonian_fn` moved from `observables/topology.py` to
  `solvers/dispatch.py` (exported from `solvers/__init__.py`), so band/gap/
  spin/export code keeps its single solver-dispatch implementation.

### Retained core functionality (unchanged physics)

- Wannier90 interpolation (`core/wannier.py`), Wannier centres and `wsvec`
  expansion, `ndegen` handling.
- Peierls coupling (`drives/peierls.py`), Bessel/Fourier coefficients,
  Parseval truncation guard.
- First-order van Vleck (`solvers/vv.py`, `solvers/effective.py`,
  `mnosp/van_vleck.py`), Sambe (`solvers/sambe.py`), exact time evolution
  (`solvers/evolution.py`), high-frequency validity and resonance-risk checks,
  recursive self-energy.
- Static and effective bands, Floquet quasi-spectrum, direct/indirect gaps,
  spin-projected band character/spin expectations, drive-parameter scans
  (bands/gaps), nonlinear optics (`mnosp`).
- Effective real-space export (`solvers/effective_hr.py`) and independent
  read-back validation (`workflows/dressed_export.py`).
- Publication-style PNG-only plotting (600 dpi) decoupled from calculation,
  with `floquet-soc plot` redrawing from saved band `.dat` files.

---

## 8. Parity before/after pruning (same input models)

The old code (`pre-final-pruning-2026-12-25`) and the final code were run on
the same four models: public example (`haldane_qwz`, circular), 4-orbital
model with distinct Wannier centres and non-trivial `ndegen` (`toy4`),
`wsvec`-expanded 2-orbital model (`wsvec2`), and the real SOC 1T'-MoS2 dataset
(`mos2`, 48 spinor WFs).  All comparisons are max absolute differences between
old and new outputs, computed from dumped arrays (`H(k)`, `H_p`, `H_eff`, band
`.dat` files, `harmonics.npz`, exported `_hr.dat`, read-back Hamiltonian and
eigenvalues, `gap_report.json`, `convergence.json`, `validation.json`).

| Quantity compared | haldane | toy4 | wsvec2 | mos2 |
| --- | ---: | ---: | ---: | ---: |
| Static `H(k)` (28 k points) | 0.0 | 0.0 | 0.0 | 0.0 |
| Fourier components `H_p(k)` | 0.0 | 0.0 | 0.0 | 0.0 |
| Effective `H_eff(k)` | 0.0 | 0.0 | 0.0 | 0.0 |
| Eigenvalues of `H_eff(k)` | 0.0 | 0.0 | 0.0 | 0.0 |
| `bands_static.dat` / `bands_effective.dat` | 0.0 | 0.0 | 0.0 | (no bands calc in cfg) |
| Export `static_bands.dat` / `bands_effective.dat` | 0.0 | 0.0 | 0.0 | 0.0 |
| Export `bands_quasi.dat` | 0.0 | 0.0 | 0.0 | (quasi off) |
| Export HR matrix `H_eff(R)` | 0.0 | 0.0 | 0.0 | 0.0 |
| Export R list / num_wann | identical | identical | identical | identical |
| Independent read-back `H(k)` and eigenvalues | 0.0 | 0.0 | 0.0 | 0.0 |
| `gap_report.json` (all numbers) | no diff | no diff | no diff | no diff |
| `convergence.json` (all numbers) | no diff | no diff | no diff | no diff |
| `validation.json` numeric errors | identical | identical | identical | identical |

Exported file names change from `effective_hr.dat` to `wannier90_hr.dat`
(same byte size: 7,488 / 29,688 / 31,329 / 26,086,234 bytes; identical R list
and identical complex entries).  `validation.json` drops the old `wt_in`
record and gains `exported_hr_file` / `model_info_file`; the new export adds
`model_info.json` and `bands_comparison.png`.  Conclusion: the pruning did not
change any core physical result.

---

## 9. Linux / installation / test / build status

Executed on the Windows development workstation (WSL and Docker were not
available in this environment):

- Full test suite: `439 passed, 36 skipped, 107 subtests passed` (all 36 skips
  are `external_data` tests without local datasets; the 48-band MoS2 export
  test runs because the public dataset is bundled).
- Core suite `pytest -m "not external_data"`: `438 passed, 37 deselected`,
  zero skips.
- Public benchmarks: 7/7 passed (`rashba`, `rashba_dresselhaus`,
  `floquet_rashba`, `pt`, `spin_degenerate`, `magnetic_soc`, `kane_mele`).
- Build: `floquet_soc-0.3.0-py3-none-any.whl` (91 files, no tests, no
  benchmark/third-party data, no removed modules, no PDF) and
  `floquet_soc-0.3.0.tar.gz` (167 entries, includes README, docs and tests).
- Fresh venv + wheel installed outside the repository:
  `floquet-soc --version` -> `floquet-soc 0.3.0 (floquet_soc 0.3.0)`;
  `example`, `run`, `plot` succeed; outputs contain `wannier90_hr.dat`,
  `model_info.json`, `bands_comparison.png`, `validation.json` (PASS),
  `convergence.json` (PASS); no `effective_hr.dat`, no `wt.in`, no PDF/SVG;
  a second `run` into the same directory exits 1 (overwrite refused).
- Fresh venv + sdist: install and `validate ex/floquet.in` succeed
  (`PASS 8, SKIP 1` for absent spin source).
- Hygiene scan (same rule as the CI job) over tracked files: 0 issues.
- `floquet_soc.core.provenance.collect` now ignores non-path switches in
  `files` (e.g. `use_ws_distance = .true.`); previously the documented input
  keyword crashed provenance collection.  Regression test added in
  `tests/test_provenance.py`.

Linux status (limitation): a Linux machine was not available locally, so no
command in this report was run on Linux.  The repository ships the CI workflow
`.github/workflows/ci.yml` (Linux ubuntu py3.10/py3.12 and Windows py3.12
tests, wheel/sdist build and out-of-tree install on Ubuntu, benchmarks,
hygiene) updated for v0.3.0; the workflow configuration is provided but was
not executed in this environment.

---

## 10. Physical scope not yet verified

- High-frequency domain: the first-order van Vleck expansion requires
  `||H_eff - H_0|| < hbar omega`; outside it (strong drive or resonances)
  results are not quantitative.  The code reports the ratio and warnings, but
  no real-material parameter sweep was validated against experiment.
- Strong-drive Bessel truncation: small `pmax` triggers
  `TruncationWarning`; convergence must be checked per model (the public
  example passes; the MoS2 parity run reports `kpath_gap` UNCONVERGED because
  only 20 k points per segment and no quasi-spectrum were used).
- Quasi-spectrum vs effective Hamiltonian: `wannier90_hr.dat` represents the
  static `H_eff(k)`, not the full Floquet quasi-energy spectrum; the two agree
  only within the high-frequency regime.  The quasi-spectrum is not exported.
- Wannier centres: the MoS2 dataset has no centres file, so centres are
  approximated from the win projection block (flagged in `model_info.json`);
  spin observables for that dataset fall back to a non-quantitative tau-based
  operator.
- Surface/slab, interacting, phonon or second-order Schrieffer-Wolff effects
  are outside the software scope and were not validated.
- The external WannierTools check was run only on Windows with WT 2.7.1;
  no Linux WannierTools run was performed.  It is a developer cross-check,
  not a package feature.
- Only spinor/scalar single-particle tight-binding models built from
  Wannier90 files were tested; topological invariants and transport
  coefficients were intentionally removed and not validated here.

---

## 11. Freeze

Version `0.3.0` is the frozen public release.  The feature set, the
`wannier90_hr.dat` export contract (standard format, preserved orbital order,
`ndegen = 1`, LF, independent read-back) and `model_info.json` schema
`floquet_soc.model_info/1` are fixed; no topology or external-code interface
functionality will be added.
