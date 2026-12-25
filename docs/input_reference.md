# Input reference

`floquet_soc` is driven by a single free-format input file (`floquet.in`),
similar to `wannier90.win` or `INCAR`:

- one `key = value` per line; case-insensitive keywords;
- comments start with `#` or `!`;
- paths are relative to the directory of the input file (or `root`);
- unknown keywords or malformed values are errors, never silently ignored.

Create a template with `floquet-soc init --outdir DIR`, then run it with
`floquet-soc run DIR/floquet.in --outdir RUNS`.  The input file is also
accepted by `floquet-soc validate DIR/floquet.in`.

## Calculation selection

| Keyword | Values | Meaning |
| --- | --- | --- |
| `calc` | list of names | calculations to run: `validate`, `bands`, `export_dressed`, `mnosp` |
| `name` | string | material/run name; output goes to `RUNS/<name>/<calc>/` |

## Material and Wannier files

| Keyword | Meaning |
| --- | --- |
| `kind` | input model kind (default `wannier90`) |
| `root` | directory containing the Wannier files (default `.`) |
| `win`, `hr` | Wannier90 `wannier90.win` and `wannier90_hr.dat` (required for a Wannier model) |
| `centres` | Wannier centres file (`.xyz`); optional but recommended |
| `chk`, `eig`, `spn`, `wout`, `wsvec` | optional files for spin operators, symmetry checks and `use_ws_distance` interpolation |
| `use_ws_distance` | `.true.`/`.false.` override for wsvec handling |
| `num_electrons` | electron count of the cell (number of occupied spinor bands for plots and gaps) |
| `num_wann` | optional check of the Wannier function count |
| `fermi_ev` | Fermi level in eV for plots and energy-reference metadata |
| `kpath` | `L kx ky kz ; ...` path, e.g. `G 0 0 0 ; X 0.5 0 0 ; M 0.5 0.5 0 ; G 0 0 0` |
| `nk_seg` | points per k-path segment (default 20) |
| `spin_source` | spin operator source when `.spn`/`.chk` are present |

If `centres` is absent, Wannier centres are approximated by atomic positions
with orbital counts read from the `begin projections` block of the win file;
this is flagged in the model metadata (`model_info.json`,
`provenance.json`).  A win file without a projection block requires an
explicit centres file.

## Periodic drive

| Keyword | Meaning |
| --- | --- |
| `polarization` | `linear`, `circular` or `elliptical` |
| `hw` | photon energy `hbar*omega` in eV (must be > 0) |
| `gamma` | dimensionless amplitude `gamma = e A0 a_ref / hbar` (default 0) |
| `kA` | alternative amplitude `kA = e A0 / hbar` in 1/Angstrom; must be consistent with `gamma` via `gamma = kA * a_ref` |
| `a_ref` | reference length in Angstrom (default: `|a1|` of the lattice) |
| `ellipticity` | `A2/A1` ratio for elliptical polarization (default 1) |
| `theta_deg` | polar angle; sets `ellipticity = tan(theta)` |
| `phi`, `phi_deg` | phase difference between the two components (radians / degrees) |
| `sign` | `+1`/`-1` handedness for circular polarization |
| `e1`, `e2` | three Cartesian unit vectors spanning the polarization plane (default x, y) |

`Drive` validates all of these and is the single source of truth:
`q0 = |A0| = gamma / a_ref`, `e_peak[V/nm] = 10 * hw[eV] * q0[1/Angstrom]`.
Giving both `gamma` and `kA` with inconsistent values is rejected.
The Peierls phase uses `d = R_cart + tau_j - tau_i`, so non-zero Wannier
centres matter.

## Floquet numerics

| Keyword | Meaning |
| --- | --- |
| `n_step` | time slices per drive period for the evolution solver |
| `m_sp` | photon-sector range / harmonic order used in Sambe and van Vleck comparisons |
| `pmax` | Bessel/Fourier truncation order `|p| <= pmax` for `exp(i A(t).d)` |

`pmax` controls the Fourier/Bessel truncation (`H_p`, `p = -pmax..pmax`) and
is distinct from the harmonic order of the high-frequency expansion.
The driver emits a `TruncationWarning` when the discarded Bessel weight
(computed exactly by Parseval's identity) exceeds `1e-3`.

## Nonlinear optics (mnosp) block

| Keyword | Meaning |
| --- | --- |
| `opt_nk` | `nkx nky` mesh |
| `opt_eta` | broadening in eV |
| `opt_hv_min`, `opt_hv_max`, `opt_n_hv` | photon-energy window for the response |
| `opt_ne`, `opt_solver`, `opt_n_harm`, `opt_n_step` | band count, solver and numerics |

## Command line

| Command | Purpose |
| --- | --- |
| `floquet-soc --version` / `--help` | version and command list |
| `floquet-soc init --outdir DIR [--overwrite]` | write a starter `floquet.in` |
| `floquet-soc example --outdir DIR [--overwrite]` | write the self-contained two-band example |
| `floquet-soc validate INPUT` | validate an input file (or `--config file.json` for a JSON config) |
| `floquet-soc run INPUT --outdir RUNS [--overwrite]` | run all calculations in `calc` |
| `floquet-soc plot DATA.dat [...] [--outdir DIR]` | plot band `.dat` files to 600 dpi PNG |
| `floquet-soc benchmark --which all --outdir DIR` | run analytic benchmarks |

Calculations are written to `RUNS/<name>/<calc>/`.  If a target directory
already exists and is non-empty, `run` stops with an error unless
`--overwrite` is passed.

## Output files

| Calculation | Files |
| --- | --- |
| `validate` | `validation.json`, `validation.md`, `provenance.json` |
| `bands` | `bands_static.dat`, `bands_effective.dat`, `bands.npz`, `bands_static.png`, `bands_effective.png` |
| `export_dressed` | `resolved_config.json`; `export/wannier90_hr.dat`, `model_info.json`, `harmonics.npz`, `validation.json`, `convergence.json`, `gap_report.json`, `static_bands.dat/.png`, `bands_effective.dat/.png`, `bands_quasi.dat/.png`, `bands_comparison.png`, `provenance.json`, `input.json` |
| `run.json` | per-run summary and configuration |

`wannier90_hr.dat` is the static light-dressed effective Hamiltonian
(first-order van Vleck) in standard Wannier90 `_hr.dat` format.  No
light-dressed or modified `.chk`, `.spn` or `wsvec` files are produced.
`model_info.json` records the lattice, Wannier centres, orbital order, SOC
flag, energy reference, drive parameters and units, solver, expansion order
and harmonic truncation of the exported file.

Band `.dat` files have columns `x kx ky kz E_1 ... E_n`.

## Status vocabulary

Reports use a fixed vocabulary:

- `PASS`: check satisfied;
- `WARN`: completed but outside the recommended range;
- `FAIL`: check violated;
- `UNCONVERGED`: convergence criterion not reached;
- `BLOCKED`: a required input or solver step failed;
- `NEEDS_INPUT`: mandatory data missing;
- `NOT_APPLICABLE`: check does not apply to this product;
- `SKIP`: optional step skipped.
