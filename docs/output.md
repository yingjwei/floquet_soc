# Output reference

Each `calc` entry of `floquet.in` writes into its own directory
`<outdir>/<name>/<calc>/` (default `outdir = runs`).  An existing non-empty
directory is never overwritten unless `--overwrite` is given.  All figures are
PNG only; no PDF, SVG or external-code input files are produced.  Text files
use LF line endings.

## Status vocabulary

Validation and physics-status fields use one token vocabulary:

| Token | Meaning |
| --- | --- |
| `PASS` | the check ran and met its tolerance; the only passing token |
| `WARN` | ran, outside tolerance but within a factor of 2, or a documented caveat |
| `FAIL` | ran and failed |
| `BLOCKED` | cannot run because of a missing external dependency |
| `SKIP` | not applicable / not requested |
| `NEEDS_INPUT` | required input data missing; an unrun check is never a pass |
| `NOT_VALIDATED` | the number is computed but lack independent/physics validation |
| `UNCONVERGED` | convergence parameter insufficient |
| `NOT_APPLICABLE` | dimension does not apply (e.g. symmetry-forbidden splitting) |

`status` (technical correctness) and `physics_status` (whether the
high-frequency effective Hamiltonian is trustworthy at the chosen drive) are
reported separately; `NOT_VALIDATED` is a reliability caveat and does not block
an export whose format and read-back validation passed.

## `calc = validate`

- `input_validation.json` - parsed model dimensions, file checks, drive checks.
- `validate.json`, `validate.md` - full check report with status tokens,
  values, tolerances and resolution conditions.
- `config.json`, `floquet.in`, `run.json`, `provenance.json`.

## `calc = bands`

- `bands_static.dat`, `bands_effective.dat` - two-column band tables
  (`k distance`, `E` in eV), one block per band.
- `bands_static.png`, `bands_effective.png` - PNG figures (600 dpi,
  publication-style, high-symmetry lines).
- `bands.npz` - k points, static and light-dressed bands, labels, `E_ref`.
- `bands.json`, `bands.md` - summary, gaps and validity flags.

## `calc = export_dressed`

Writes to `<calc>/export/`:

| File | Content |
| --- | --- |
| `wannier90_hr.dat` | light-dressed effective Hamiltonian `H_eff(R)` in standard Wannier90 format (`ndegen = 1`, explicit R list, LF, 15 decimals) |
| `model_info.json` | lattice, Wannier centres, orbital order, SOC flag, energy reference, drive parameters with units, solver and truncation settings |
| `input.json`, `input_validation.json` | resolved configuration and its validation |
| `harmonics.npz` | Fourier components `H_p(R)` and metadata |
| `effective_hr.npz` | real-space `H_eff(R)`, `R` list and `ndegen` |
| `gap_report.json` | direct/indirect gaps, VBM/CBM positions, definitions |
| `convergence.json` | harmonic/photon truncation convergence (overall status) |
| `validation.json` | independent read-back: format correctness, Hermiticity, matrix/eigenvalue difference against direct `H_eff(k)`, zero-field regression |
| `physics_validity.json` | high-frequency/resonance validity assessment and `topology_status = NOT_EVALUATED` |
| `quasi_tracking.npz` | Floquet quasienergies and state-tracking diagnostics |
| `bands_*.dat`, `bands_*.png`, `bands_comparison.png` | static, effective, quasi bands and comparison figure |
| `provenance.json` | version, config/input hashes, timestamps |

The exported file is the static first-order van Vleck Hamiltonian
`H_eff(k) = H_0(k) + sum_{q>0} [H_q, H_{-q}] / (q hbar omega)`; it is not the
time-dependent Hamiltonian and not the folded Floquet quasienergy spectrum.
`physics_status = NOT_VALIDATED` flags drives where the high-frequency
expansion is not reliable (resonance, strong drive, truncation).

## `calc = field_scan` / `floquet-soc field_scan`

- `gap_report.json` - tiered grid results: minimum direct gap and position,
  indirect gap, local gap at the minimum, convergence flags, physics status,
  `topology_status = NOT_EVALUATED`.
- `field_scan.csv` - one row per grid point.
- `candidate_points.csv` - small-gap candidates and local refinement.
- `convergence.json`, `validation.json`, `field_scan.png`, `run.json`.

## `calc = mnosp`

Nonlinear-optical response products (spectra of shift/injection current, SHG
tensor, spin torque) written as `.npz`, `.dat` and PNG figures in the `mnosp`
directory.  See `floquet-soc run --help` and the `floquet_soc.mnosp` module
docstrings for options.

## Other commands

- `floquet-soc plot <bands.dat>` - PNG figure from a saved band table.
- `floquet-soc benchmark` - PASS/WARN report (`.md`, `.json`, figures) for the
  analytic benchmarks.
- `floquet-soc soc_scan` / `scan` / `converge` - `*.json`, `*.csv`, `*.png`.
- `floquet-soc provenance` - `provenance.json` with version and input hashes.
