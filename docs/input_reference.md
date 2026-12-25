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
| `calc` | list of names | calculations to run: `validate`, `bands`, `export_dressed`, `topology`, `edge`, `scan_topology`, `mnosp` |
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
| `num_electrons` | electron count of the cell |
| `num_occupied` | number of occupied spinor bands used by topology/edge/WannierTools; defaults to `num_electrons` |
| `num_wann` | optional check of the Wannier function count |
| `fermi_ev` | Fermi level in eV for plots and `wt.in` |
| `kpath` | `L kx ky kz ; ...` path, e.g. `G 0 0 0 ; X 0.5 0 0 ; M 0.5 0.5 0 ; G 0 0 0` |
| `nk_seg` | points per k-path segment (default 20) |
| `spin_source` | spin operator source when `.spn`/`.chk` are present |

`num_electrons` and `num_occupied` are kept separate: for a non-spin-polarized
insulator with SOC they coincide (both count spinor bands), while magnetic or
metallic models can set a different occupied-band count without editing the
electron count.  Calculation blocks may override with `topo_occupied` /
`edge_occupied`.

If `centres` is absent, Wannier centres are approximated by atomic positions
with orbital counts read from the `begin projections` block of the win file;
this is flagged in the model metadata.  A win file without a projection block
requires an explicit centres file.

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

## Topology block

| Keyword | Meaning |
| --- | --- |
| `topo_nk` | `nkx nky` mesh (default 101 101) |
| `topo_solver` | `static`, `effective` (first-order van Vleck), `van_vleck`, `sambe`, `self_energy`; default `sambe` when a drive is present, else `static` |
| `topo_n_harm` | harmonic order for `effective`/`sambe` (default 3) |
| `topo_pmax` | Bessel truncation for topology (default: `n_harm`) |
| `topo_occupied` | occupied band count override |
| `topo_emin`, `topo_emax`, `topo_nE` | energy window and number of points for AHC/SHC curves |
| `topo_spin` | `.true.`/`.false.` compute spin-resolved quantities |

## Edge block

| Keyword | Meaning |
| --- | --- |
| `edge_along` | ribbon direction (`a1`, `a2`, `a3`) |
| `edge_nk` | k points along the edge (default 401) |
| `edge_emin`, `edge_emax`, `edge_nE` | energy window |
| `edge_delta` | imaginary broadening in eV |
| `edge_solver` | solver for the ribbon Hamiltonian |
| `edge_n_harm`, `edge_pmax`, `edge_occupied` | solver and occupancy overrides |

## Phase-diagram scan block

| Keyword | Meaning |
| --- | --- |
| `scan_param` | drive parameter to scan (e.g. `hw`, `gamma`) |
| `scan_from`, `scan_to`, `scan_n` | scan range and number of points |
| `scan_nk`, `scan_solver`, `scan_n_harm`, `scan_pmax`, `scan_occupied` | topology settings per scan point |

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
| `floquet-soc example --outdir DIR [--overwrite]` | write the self-contained Haldane example |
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
| `export_dressed` | `resolved_config.json`; `export/effective_hr.dat`, `harmonics.npz`, `wt.in`, `validation.json` (includes the `wt_in` readiness record), `convergence.json`, `gap_report.json`, `bands_effective.dat`, `bands_quasi.dat`, `static_bands.dat` and their PNGs, `provenance.json`, `input.json` |
| `topology` | `topology.json`, `topology.npz`, `berry.png`, `ahc.png`, `shc.png` |
| `run.json` | per-run summary and configuration |

Band `.dat` files have columns `x kx ky kz E_1 ... E_n`.

## Status vocabulary

Reports use a fixed vocabulary:

- `PASS`: check satisfied;
- `WARN`: completed but outside the recommended range;
- `FAIL`: check violated;
- `UNCONVERGED`: convergence criterion not reached;
- `BLOCKED`: a required input or solver step failed;
- `NEEDS_INPUT`: mandatory data missing (e.g. WannierTools projectors);
- `NOT_VALIDATED`: produced but not independently verified (external runs);
- `NOT_APPLICABLE`: check does not apply to this product;
- `SKIP`: optional step skipped.
