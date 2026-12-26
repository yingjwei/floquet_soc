# Quick start

This walkthrough uses only the package itself and needs no external data.

## 1. Generate the public example

```bash
floquet-soc example --outdir my_example
```

The generated directory contains:

- `wannier90.win`, `wannier90_hr.dat`, `wannier90_centres.xyz` — a two-band
  square-lattice Qi-Wu-Zhang model in Wannier90 format;
- `floquet.in` — the input file for a circularly polarized drive
  (`hw = 2.0 eV`, `gamma = 0.6`).

## 2. Run the workflow

```bash
floquet-soc run my_example/floquet.in --outdir runs
```

The input requests `calc = validate bands export_dressed`.

Outputs are written under `runs/haldane_qwz/`:

```
validate/            validation.json, validation.md
bands/               bands_static.dat, bands_effective.dat, bands.npz, PNGs
export_dressed/      resolved_config.json
  export/            wannier90_hr.dat, model_info.json, harmonics.npz,
                     effective_hr.npz, input_validation.json,
                     physics_validity.json, quasi_tracking.npz,
                     static_bands.dat/.png, bands_effective.dat/.png,
                     bands_quasi.dat/.png, bands_comparison.png,
                     gap_report.json, convergence.json, validation.json,
                     provenance.json, input.json
run.json             summary of the run
```

Expected results:

- `bands/bands_effective.png`: light-dressed band structure;
- `export_dressed/export/wannier90_hr.dat`: the static light-dressed effective
  Wannier Hamiltonian (first-order van Vleck) in standard Wannier90 `_hr.dat`
  format, ready for third-party tight-binding codes;
- `export_dressed/export/model_info.json`: lattice, Wannier centres, orbital
  order, drive parameters with units, solver, expansion order and harmonic
  truncation;
- `export_dressed/export/bands_comparison.png`: static versus light-dressed
  bands on the same path;
- `export_dressed/export/gap_report.json`: direct and indirect gaps of the
  static, effective and (when requested) quasi-spectrum bands;
- `export_dressed/export/validation.json`: read-back `status = PASS`
  (max matrix error ~1e-14 eV, zero-field regression ~0, Hermiticity ~1e-16);
- `export_dressed/export/convergence.json`: `overall.status = PASS`
  (`pmax`, `bessel_tail`, `time_step`, `photon_sectors` all converged);
- `export_dressed/export/input_validation.json`: spinors, occupancy
  (`num_electrons` not divided by two), lattice, Wannier centres, k mesh,
  wsvec interpolation mode and Wannier90 `.wout` convergence records;
- `export_dressed/export/physics_validity.json`: five-component physics
  reliability (`VALIDATED_NONRESONANT` or `NOT_VALIDATED`), separated from
  the format read-back status;
- `export_dressed/export/quasi_tracking.npz`: tracked band identity from zero
  field, unfolded quasienergies, per-state overlap/confidence and photon
  labels (`physical` vs `photon_replica`).

The exported `wannier90_hr.dat` is the *static effective* Hamiltonian
`H_eff(k)`.  It is distinct from the full Floquet quasi-energy spectrum
(`bands_quasi.dat`, kept as data only); the quasi-spectrum is never written
as a static `_hr.dat`.

Re-running into the same output directory fails unless `--overwrite` is given.

## 3. Plot exported bands

```bash
floquet-soc plot runs/haldane_qwz/bands/bands_effective.dat
```

The command reads `.dat` files whose columns are
`x kx ky kz E_1 ... E_n` and writes a 600 dpi PNG next to the data.  Pass
several files to compare them; `--outdir` redirects the figures.  Plotting is
decoupled from the calculation: any previously written band file can be
redrawn without re-running the solver.

## 4. Use your own Wannier90 data

```bash
floquet-soc init --outdir my_calculation
$EDITOR my_calculation/floquet.in
floquet-soc run my_calculation/floquet.in --outdir runs
```

Set at least `name`, `root`, `win`, `hr`, `num_electrons`, the drive
parameters and the calculation block.  See
[input_reference.md](input_reference.md) for every keyword.

A typical workflow for a new material is:

1. `calc = validate` — parse files, check Hermiticity and drive consistency.
2. `calc = bands` — compare static and light-dressed bands.
3. `calc = export_dressed` — export `wannier90_hr.dat` and `model_info.json`;
   inspect `convergence.json` and `validation.json` before using the results
   quantitatively.

## 4b. Tiered field gap scan

```bash
floquet-soc field_scan --config my_calculation.json --outdir runs/scan \
    --grids 21 31 41 --hw 1.5 --amplitude 0.20
```

The scan evaluates the cached effective `H_eff(R)` on coarse-to-fine grids,
refines the lowest direct-gap candidates locally, compares polarization
variants at fixed single-axis amplitude, and runs exact evolution/Sambe
cross-checks only at key k points.  Outputs: `gap_report.json`,
`field_scan.csv`, `candidate_points.csv`, `convergence.json`, `validation.json`.
`validation.json` separates technical execution (`status`) from physics
reliability (`physics_status`); `NOT_VALIDATED` results are still exported
with explicit flags.

## 5. Using the exported Hamiltonian elsewhere

The `export_dressed` directory contains a complete, self-describing
`wannier90_hr.dat` (same number and order of orbitals as the input model,
degeneracy weights all one, 15 decimals, LF line endings).  Copy it into any
third-party tight-binding workflow that reads Wannier90 `_hr.dat` files, for
example under the file name expected by that code.  The package does not
generate input files for external codes and does not claim that any external
result has been validated; `validation.json` only certifies the internal
read-back of the exported file against the solver's own `H_eff(k)`.

## 6. Tests

```bash
pytest
```

The core suite is self-contained.  Tests marked `external_data` are skipped
when the corresponding external datasets are absent.
