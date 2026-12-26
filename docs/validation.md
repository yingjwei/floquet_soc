# Validation

## Report structure

Every calculation writes `validation.json` and `validation.md` containing a
list of checks with a status token:

| Token | Meaning |
| --- | --- |
| `PASS` | criterion satisfied |
| `WARN` | completed, outside the recommended range |
| `FAIL` | criterion violated |
| `UNCONVERGED` | convergence not reached |
| `BLOCKED` | required input or solver step failed |
| `NEEDS_INPUT` | mandatory data absent |
| `NOT_VALIDATED` | produced without independent verification |
| `NOT_APPLICABLE` | check does not apply |
| `SKIP` | optional step skipped |

## Validation layers

1. **Input and model** (`calc = validate`): Wannier file parsing, lattice and
   `num_wann`, Hermiticity `max|H(k) - H(k)^dag| < 1e-10 eV` on random k
   points, drive consistency (`gamma = kA * a_ref`, positive `hw`, valid
   polarization).
2. **Physics regression tests** (`tests/test_physics_core.py`): drive single
   source, Bessel Parseval tail, Fourier convention and Hermiticity, zero-field
   limit, k periodicity, orbital-reordering gauge covariance, ndegen applied
   exactly once, R-translation gauge phase, van Vleck kernel equivalence.
3. **Solver references** (`tests/test_floquet_reference.py`): evolution vs
   Sambe vs van Vleck on analytic 2-band drives, convergence order, high
   frequency limit.
4. **Export read-back** (`tests/test_effective_hr_export.py`,
   `tests/test_export_scenarios.py`): `wannier90_hr.dat` parsed by an
   independent reader; full-matrix agreement and eigenvalue agreement on the
   exported grid; Hermiticity `< 1e-10 eV`; zero-field regression
   `< 1e-10 eV`; off-grid points.  Scenarios cover zero field, linear, left
   and right circular and elliptical polarization, multi-orbital models with
   Wannier-centre displacements, non-trivial `ndegen`, `wsvec` expansion and
   a real spin-orbit material dataset (marked `external_data`).
   `model_info.json` fields are checked against the input configuration.
5. **Convergence report** (`convergence.json` in `export_dressed`):
   - `pmax`: compare `pmax` vs `pmax + 2` (PASS if eigenvalue difference
     `<= 1e-4 eV`);
   - `bessel_tail`: Parseval tail and time-sample reconstruction residual
     (`<= 1e-3`);
   - `time_step`: `n_step` vs `2*n_step` quasienergy difference (`<= 1e-4 eV`);
   - `photon_sectors`: Sambe harmonic order `M = 1,2,3,4` at fixed `pmax`,
     compared against the evolution solver; PASS if the last increment
     `<= 1e-4 eV` and the last mismatch `<= 1e-3 eV`;
   - `kpath_gap`: direct gap stability under doubling `nk_seg`;
   - `overall`: PASS only if all applicable checks PASS (warnings list
     non-converged items).

6. **Wannier input audit** (`input_validation.json`, `core/input_validation.py`):
   parses the `.win`/`.hr` files, detects `spinors` from the `.win` text (an
   absent keyword is reported as `SPINORS_UNDECLARED`, never assumed),
   records that the occupied-band count equals `num_electrons` without a
   spinor factor of two, checks lattice vectors and Wannier centres (read-only;
   centres are never wrapped), verifies Gamma on the original k mesh,
   inspects `wannier90_wsvec.dat` and auto-detects the interpolation mode,
   and audits the `.wout` disentanglement/localisation convergence records.
7. **Physics validity** (`physics_validity.json`, `solvers/validity.py`):
   five separate error sources are graded independently — Bessel/Fourier
   truncation (Parseval tail + `pmax -> pmax+2` eigenvalue change), k-mesh
   discretization, high-frequency expansion size (`||H_eff-H_0||` versus
   `hbar*omega` and the local gap), photon resonance (detuning and matrix
   elements in the eigenbasis of the time-averaged `H_0(k)`), and Wannier
   interpolation/read-back.  The overall status is `VALIDATED_NONRESONANT`
   only when every component passes and no strong resonance exists;
   otherwise it is `NOT_VALIDATED`.  Harmonic convergence of the Fourier
   series is never taken as evidence that the `1/omega` expansion is valid.
8. **Floquet state identity** (`quasi_tracking.npz`, `solvers/continuity.py`):
   global Hungarian eigenvector-overlap assignment with duplicate-match
   detection, subspace matching for degenerate multiplets, per-state overlap
   and margin diagnostics, and zero-field-to-target-field continuation
   (`track_field_continuation`).  Unreliable matches are reported as
   `BAND_TRACKING_AMBIGUOUS`; folded quasienergies are never re-sorted to
   decide occupancy or gaps.  Dominant-harmonic labelling distinguishes
   physical branches from photon replicas relative to the parent static band.
9. **Tiered field scan** (`field_scan`, `workflows/field_gaps.py`):
   uniform grids 21/31/41 (configurable), local adaptive refinement around
   the lowest direct-gap candidates, cached real-space `H_eff(R)`, and exact
   evolution/Sambe cross-checks only at key k points (`Y`, path labels,
   refined minimum, effective VBM/CBM, candidates).  Technical status and
   physics reliability are written as separate fields in `validation.json`.

## Interpreting statuses

- `PASS` on a convergence check only covers the tested observable and model.
- `validation.status = PASS` for `wannier90_hr.dat` means the read-back
  matches the in-memory effective Hamiltonian (technical format correctness);
  it does not by itself certify physical validity of the high-frequency
  expansion.  Check `physics_validity.json` (`physics_status`) and
  `convergence.json`; `validation.json` carries `format_correctness` and
  `physics_reliability` as separate records.
- `convergence.json` also records that harmonic/time-step convergence is not
  equivalent to high-frequency-expansion validity.
- In `field_scan`, `validation.status = PASS` means all files were written
  and no solver failed; `physics_status` is `NOT_VALIDATED` when exact checks
  were skipped, tracking was ambiguous, strong resonances exist, van Vleck
  and exact gaps disagree, or a gap is comparable to the 1 meV numerical
  resolution.  `NOT_VALIDATED` never blocks diagnostic export.
- `validation.json` also reports `exported_hr_file`, `model_info_file`, the
  maximum matrix and spectral read-back differences, and the zero-field
  regression difference; the same numbers are summarized in
  `model_info.json` under `exported_hr`.

## Tests

```bash
pytest                       # full suite
pytest -m "not external_data"  # explicit core-only run
pytest -m external_data      # list tests needing external datasets
```

The core suite must pass without skips.  Tests in `external_data` are skipped
with an explicit reason when their datasets are not present (see
[limitations.md](limitations.md)).
