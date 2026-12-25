# Acceptance log — 0.2.0 public release

All commands below were executed on the development workstation.  The
development workstation runs Windows; WSL and Docker were not available, so
**Linux execution is covered by the GitHub Actions workflow
(`.github/workflows/ci.yml`) and has not been re-run locally**.  That
limitation is recorded in `PUBLIC_RELEASE_AUDIT.md`.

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
# 464 passed, 36 skipped, 5 warnings, 107 subtests passed in 45.39s

pytest -o addopts="" -q -m "not external_data"
# 464 passed, 36 deselected, 5 warnings, 107 subtests passed in 44.55s
```

- All 36 skips are `external_data` tests (external Wannier90 datasets not
  distributed with the package); the core suite has zero skips.
- Warnings are deliberate diagnostic warnings: four `TruncationWarning`
  examples where a test intentionally uses a low Bessel order, and one
  `OptimizeWarning` from a degenerate-parabola rejection test.
- New tests added for this release: `tests/test_physics_core.py` (28 tests)
  and `tests/test_fhs_and_admission.py` (8 tests).

## 2. Build

```bash
python -m build
# Successfully built floquet_soc-0.2.0.tar.gz and floquet_soc-0.2.0-py3-none-any.whl
```

- Wheel: `floquet_soc-0.2.0-py3-none-any.whl` (package only, no benchmark
  data/tests/outputs/PDF).
- sdist: `floquet_soc-0.2.0.tar.gz` (package, docs, tests, README,
  CHANGELOG, CITATION, CONTRIBUTING, LICENSE).

## 3. Wheel installed outside the repository

The wheel was installed into a fresh prefix outside the source tree and the
CLI was run from an empty temporary directory.

```bash
floquet-soc --version
# floquet-soc 0.2.0 (floquet_soc 0.2.0)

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
| `export_dressed` read-back | PASS; `max_matrix_abs_diff = 2.00e-15 eV`, spectral `2.33e-15 eV`, Hermiticity `2.48e-16 eV`, zero-field regression `0.0 eV`; `ndegen = 1`; 25 R points |
| convergence | overall PASS: `pmax` 1.59e-10 eV (4 vs 6), Bessel tail 2.82e-5, `time_step` 2.09e-5 eV (180 vs 360), `photon_sectors` M=4 mismatch 2.39e-5 eV with last increment 2.13e-14 eV |
| `wt.in` | `file_status = READY`, `validation_status = NOT_VALIDATED`; 1 atom, 1 projector, SOC=1, NumOccupied=1, E_FERMI=0 |
| `topology` | `C = -1.000000` (31x31); Berry sum rule `-2.46e-14`; AHC plateau `-1.0000 e^2/h`; spin Chern WARN (no spin gap, expected for spin-degenerate QWZ) |
| `plot` | PNG written for `bands_effective.dat` |
| second `run` into same outdir | exited with code 1 (refused to overwrite) |

## 4. sdist installed outside the repository

```bash
pip install --no-deps --prefix <tmp> dist/floquet_soc-0.2.0.tar.gz
floquet-soc --version      # floquet-soc 0.2.0 (floquet_soc 0.2.0)
floquet-soc example --outdir ex
floquet-soc validate ex/floquet.in
# PASS 8 / FAIL 0 / WARN 0 / BLOCKED 0 / SKIP 1 (no spin source configured)
```

## 5. Public benchmarks

All benchmarks in `floquet_soc.benchmarks.BENCHMARKS` were run with public
data only:

```text
ok rashba 0.3s
ok rashba_dresselhaus 0.3s
ok floquet_rashba 2.8s
ok pt 1.0s
ok spin_degenerate 0.0s
ok magnetic_soc 0.0s
ok kane_mele 0.4s
total 7 failed 0
```

## 6. Hygiene scan

The release hygiene scan (same logic as the CI `hygiene` job) over all
git-tracked text files found 0 issues: no personal paths, no private
material identifiers, no tracked PDF/bytecode/cache/output files.

## 7. Performance benchmark

See [performance.md](performance.md) for the measured 26/104/156/488-orbital
timings and memory numbers.
