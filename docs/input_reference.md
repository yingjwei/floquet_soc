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
| `calc` | list of names | calculations to run: `validate`, `bands`, `export_dressed`, `field_scan`, `mnosp` |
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
| `track_fields` | number of field-ramp steps used to track Floquet states from zero field (default 4) |

`pmax` controls the Fourier/Bessel truncation (`H_p`, `p = -pmax..pmax`) and
is distinct from the harmonic order of the high-frequency expansion.
The driver emits a `TruncationWarning` when the discarded Bessel weight
(computed exactly by Parseval's identity) exceeds `1e-3`.

## Validity thresholds (optional `validity` block)

Thresholds used by `physics_validity.json` and `field_scan`.  Unknown keys are
rejected; every field is optional and overrides the default.

| Keyword | Meaning |
| --- | --- |
| `bessel_tail_warn`, `bessel_tail_fail` | Parseval Bessel tail weight thresholds (default `1e-3`, `1e-2`) |
| `pmax_eig_warn_ev`, `pmax_eig_fail_ev` | eigenvalue change when raising `pmax -> pmax+2` (default `1e-4`, `1e-3` eV) |
| `hf_ratio_warn`, `hf_ratio_fail`, `hf_gap_ratio_warn`, `hf_gap_ratio_fail` | `||H_eff-H_0||` relative to `hbar*omega` and to the local level spacing |
| `resonance_detuning_ev`, `resonance_coupling_ev`, `resonance_floor_ev` | photon-resonance channel window, coupling cut and ratio floor |
| `resonance_ratio_warn`, `resonance_ratio_fail`, `near_degenerate_ev` | resonance strength and near-degeneracy tolerance |
| `kgrid_gap_warn_ev`, `kgrid_gap_fail_ev` | k-grid gap change thresholds |
| `wannier_warn_ev`, `wannier_fail_ev` | Wannier interpolation / read-back residual thresholds |
| `tracking_min_overlap`, `tracking_margin` | eigenvector-overlap matching thresholds; below them `BAND_TRACKING_AMBIGUOUS` is reported |

## Field gap scan (`field_scan` block, `calc = field_scan`)

Tiered k-grid gap scan of the effective model with local adaptive refinement,
exact Floquet cross-checks at key k points and polarization comparison.

| Keyword | Meaning |
| --- | --- |
| `grids` | list of uniform NxN grids, default `21 31 41` |
| `polarizations` | variant labels (`circular+`, `circular-`, `linear`, `elliptical_0.5`, ...), `configured` for only the config drive, or omit for all variants at the same single-axis amplitude |
| `ellipticities` | elliptical ratio list for the automatic variants (default `0.25 0.5 0.75 1.0`) |
| `do_exact` | run exact evolution/Sambe cross-checks (default true) |
| `exact_points` | optional fixed k points (fractional) instead of the auto key-point set |
| `n_exact_candidates` | number of lowest-gap candidate points to check (default 2) |
| `exact_n_harm` | Sambe harmonic order for the exact check (default 3) |
| `exact_n_step` | time slices per period for the exact check (default `n_step`) |
| `exact_n_fields` | field-ramp steps for state tracking (default 4) |
| `candidate_gap_ev` | direct-gap threshold below which points are listed as candidates (default 0.05 eV) |
| `converged_ev` | grid-convergence tolerance (default `1e-3` eV) |
| `n_refine_centers`, `local_n`, `refinement_rounds` | local refinement patch settings |
| `pmax` | photon order override |
| `cache_dir` | directory for cached real-space effective Hamiltonians |

Exact Floquet checks are only run at key points; coarse/fine grids use the
cached `H_eff(R)` Fourier sum.  Technical execution status and physics
reliability status are reported separately (`validation.json`), and a
`NOT_VALIDATED` physics status never blocks writing diagnostic files.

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
| `floquet-soc field_scan --config CFG --outdir DIR ...` | tiered gap scan + exact cross-checks from a JSON config |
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
| `export_dressed` | `resolved_config.json`; `export/wannier90_hr.dat`, `model_info.json`, `harmonics.npz`, `effective_hr.npz`, `input_validation.json`, `physics_validity.json`, `quasi_tracking.npz`, `validation.json`, `convergence.json`, `gap_report.json`, `static_bands.dat/.png`, `bands_effective.dat/.png`, `bands_quasi.dat/.png`, `bands_comparison.png`, `provenance.json`, `input.json` |
| `field_scan` | `gap_report.json`, `field_scan.csv`, `candidate_points.csv`, `convergence.json`, `validation.json`, `scan_config.json` |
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
