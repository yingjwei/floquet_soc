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
4. **Topology** (`tests/test_topology.py`, `tests/test_topology_admission.py`):
   FHS Chern numbers for Haldane/Qi-Wu-Zhang, Kane-Mele, random U(N) link
   variables, coarse/fine mesh behavior; admission separation of subspace
   topology, direct/indirect gap, convergence and Floquet approximation.
5. **Export read-back** (`tests/test_effective_hr_export.py`): `effective_hr.dat`
   parsed by an independent reader; matrix agreement `< 1e-10 eV` on small
   models (production target `1e-6 eV`), Hermiticity `< 1e-10 eV`, zero-field
   regression `< 1e-10 eV`, off-grid points; `wt.in` projector counts per atom.
6. **Convergence report** (`convergence.json` in `export_dressed`):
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

## Interpreting statuses

- `PASS` on a convergence check only covers the tested observable and model.
- `validation.status = PASS` for `effective_hr.dat` means the read-back
  matches the in-memory effective Hamiltonian; it does not by itself certify
  physical validity of the high-frequency expansion.  Check
  `convergence.json` and the high-frequency warning.
- `wt.in` has two independent fields:
  `file_status` (`READY` or `NEEDS_INPUT`) and `validation_status`
  (`NOT_VALIDATED` until an external WannierTools run is compared).
- Topology results report `categories` separately
  (`subspace_topology`, `insulator_gap`, `convergence`,
  `floquet_approximation`) and a `classification` string; a nonzero Chern
  number with a negative indirect gap is not a Chern insulator.

## Tests

```bash
pytest                       # full suite
pytest -m "not external_data"  # explicit core-only run
pytest -m external_data      # list tests needing private/external datasets
```

The core suite must pass without skips.  Tests in `external_data` are skipped
with an explicit reason when their datasets are not present (see
[limitations.md](limitations.md)).
