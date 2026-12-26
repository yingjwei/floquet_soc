# Acceptance log — 0.3.0 public release

All commands below were executed on the development workstation.  The
workstation runs Windows 11; WSL and Docker were not available, so **Linux
execution is covered only by the CI workflow definition
(`.github/workflows/ci.yml`) and was not run locally**.  See
`FINAL_EXPORT_VALIDATION.md` for the full validation report.

## Environment

- OS: Windows 11 (10.0.26300)
- CPU: AMD64 Family 25 Model 117 Stepping 2 (16 logical CPUs)
- Python 3.13.14
- numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2
- BLAS threads pinned to 1 (`OMP/OPENBLAS/MKL_NUM_THREADS=1`,
  `MPLBACKEND=Agg`)

## 1. Test suite

```bash
pytest -o addopts="" -q
# 439 passed, 36 skipped, 5 warnings, 107 subtests passed in 141.75s

pytest -o addopts="" -q -m "not external_data"
# 438 passed, 37 deselected, 5 warnings, 107 subtests passed in 66.56s
```

- All 36 skips are `external_data` tests (external Wannier90 datasets not
  distributed with the package); the core suite has zero skips.
- New export scenario tests: `tests/test_export_scenarios.py` (9 tests:
  polarization variants, Wannier-centre displacements, non-trivial `ndegen`,
  `wsvec` expansion, real 48-band spinor dataset, `model_info.json` fields,
  LF format, no auxiliary Wannier files, PNG-only figures).
- Provenance regression: `tests/test_provenance.py` covers non-path switches
  in `files` (`use_ws_distance = .true.`).

## 2. Build

```bash
python -m build
# Successfully built floquet_soc-0.3.0.tar.gz and floquet_soc-0.3.0-py3-none-any.whl
```

- Wheel: package only (no tests, benchmark data, third-party data, outputs,
  PDF, or removed topology/WannierTools modules).
- sdist: package, docs, tests, README, CHANGELOG, CITATION, CONTRIBUTING,
  LICENSE, FINAL_EXPORT_VALIDATION.md.

## 3. Wheel installed outside the repository

```bash
floquet-soc --version
# floquet-soc 0.3.0 (floquet_soc 0.3.0)

floquet-soc example --outdir ex
floquet-soc run ex/floquet.in --outdir runs
floquet-soc plot runs/haldane_qwz/bands/bands_effective.dat
floquet-soc run ex/floquet.in --outdir runs   # must refuse overwrite
```

Observed results:

| Step | Result |
| --- | --- |
| `validate` | PASS 3 / FAIL 0 / WARN 0 / BLOCKED 0 / SKIP 0 |
| `bands` | 46 k points, 2 bands, static + effective `.dat`/`.png`/`.npz` |
| `export_dressed` read-back | PASS; matrix diff `2.00e-15 eV`, spectral diff `2.33e-15 eV`, Hermiticity `2.48e-16 eV`, zero-field regression `0.0 eV`; `ndegen = 1`; 25 R points |
| convergence | overall PASS |
| export products | `wannier90_hr.dat`, `model_info.json`, `bands_comparison.png`, `harmonics.npz`, `gap_report.json`, `convergence.json`, `validation.json`, `provenance.json`, `input.json`; no `effective_hr.dat`, no `wt.in`, no PDF/SVG |
| `plot` | PNG written for `bands_effective.dat` |
| second `run` into same outdir | exited with code 1 (refused to overwrite) |

## 4. sdist installed outside the repository

```bash
pip install --no-deps --prefix <tmp> dist/floquet_soc-0.3.0.tar.gz
floquet-soc --version      # floquet-soc 0.3.0 (floquet_soc 0.3.0)
floquet-soc example --outdir ex
floquet-soc validate ex/floquet.in
# PASS 8 / FAIL 0 / WARN 0 / BLOCKED 0 / SKIP 1 (no spin source configured)
```

## 5. Public benchmarks

All 7 benchmarks in `floquet_soc.benchmarks.BENCHMARKS` pass with public data:
`rashba`, `rashba_dresselhaus`, `floquet_rashba`, `pt`, `spin_degenerate`,
`magnetic_soc`, `kane_mele` (`total 7 failed 0`).

## 6. Hygiene scan

The release hygiene scan over all git-tracked text files reports 0 issues: no
personal paths, no private material identifiers, no tracked
PDF/bytecode/cache/output files.

## 7. Parity and external cross-check

- Before/after pruning comparison on four models (public example, 4-orbital
  with centres and `ndegen`, `wsvec`-expanded model, 48-band MoS2): every
  compared quantity (Fourier `H_p(k)`, static and effective `H(k)`, band
  files, exported `_hr.dat` matrix, read-back eigenvalues, gaps, convergence)
  differs by exactly `0.0`.
- External WannierTools 2.7.1 (developer-run, not a package feature) reads the
  latest exported `wannier90_hr.dat`: bulk-band eigenvalues agree to
  `4.7e-10 eV` (2-band example) and `5.0e-10 eV` (48-band MoS2), the
  9-decimal print precision of WannierTools.

## 8. Performance benchmark

See [performance.md](performance.md) for the measured 26/104/156/488-orbital
timings and memory numbers.


---

# Physics-reliability remediation (2026-12-26)

Changes reviewed: Wannier input audit, five-component physics validity,
tracked Floquet state identity, tiered gap scan with exact cross-checks,
vectorised Bessel ladder + LRU caching.

## Test suite

```bash
pytest -q tests/test_remediation.py
# 25 passed (core acceptance tests: zero-field equivalence, Fourier
# quadrature vs analytic Bessel, tracking ambiguity/failure categories)
pytest -q
# full core suite passed (external_data tests skipped when dataset absent)
```

## VW2N3 benchmark dataset (156 spinor bands, 112 occupied)

Config: `hw = 1.5 eV`, `amplitude = 0.20 1/Angstrom` (`gamma = 1.0562`,
`E_peak = 3.0 V/nm`), `pmax = 8`, grids 21/31/41, local refinement,
`n_step = 80`, `n_fields = 3`, `sambe_n_harm = 3`.

Output directory: `D:/VIIN/VW2N3/floquent/analysis/remediation_20261226/`.

| Quantity | Result |
| --- | --- |
| static 41x41 global direct/indirect gap | 87.35 meV at (0, 0.5122, 0) (metallic/semimetallic check: no negative direct gaps) |
| static gap at Y=(0, 0.5, 0) | 88.42 meV |
| static refined minimum | 87.27 meV at (0, 0.5097, 0) |
| circular+ effective minimum direct gap (41x41) | 7.14 meV at (0.8537, 0.6098, 0); refined 5.65 meV at (-0.1463, -0.3829, 0) |
| circular+ effective indirect gap | -357.4 meV (metallic) |
| exact checks (G, X, S, Y, min-gap, VBM, CBM, 2 candidates) | every point `BAND_TRACKING_AMBIGUOUS` + `STRONG_RESONANCE`; van Vleck vs exact folded gap differs by 0.18-1.34 eV |
| physics status (main) | `NOT_VALIDATED` (technical `validation.json.status = PASS`) |
| polarization comparison (circular-, linear, elliptical 0.25/0.5/0.75/1.0, no exact) | direct gaps 8.0 / 60.0 / 43.6 / 55.4 / 27.2 / 7.1 meV; indirect gaps -355.7 / +59.9 / +43.6 / -278.1 / -365.0 / -357.4 meV; `elliptical_1` equals `circular+` |
| truncation warning | pmax=8 tail weight 2.7e-2 at g_max=5.88 (not converged) |

No topological quantity is computed by the package (`topology_status =
NOT_EVALUATED`); the VW2N3 strong-field results are reported as
`NOT_VALIDATED`, and no topological phase is claimed from them.
