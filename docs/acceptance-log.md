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
