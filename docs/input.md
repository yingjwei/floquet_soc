# Input reference (v0.4.7)

A calculation is described by one free-format `floquet.in` file in the working
directory. Run `floquet-soc init` to write a minimal template, or
`floquet-soc init --full` for a fully annotated English template. JSON
configuration files and historical subcommands remain available for advanced
workflows; see `floquet-soc --help`.

## Syntax rules

- One `key = value` per line. Keys are case-insensitive (`kA`, `KA`, `ka` are
  identical). `#` and `!` start comments.
- A leading hex colour after `=`, such as
  `plot_effective_color = #C62828`, is preserved as a value; quoting it
  (`"#C62828"`) also works.
- Multiple values in `calc` are separated by whitespace, commas or semicolons:
  `calc = bands; export_dressed` and `calc = bands export_dressed` are both
  valid. Duplicate keywords are refused with both line numbers.
- Every numeric keyword has one physical category (`energy`, `inv_length`,
  `length`, `electric_field`, `dimensionless`, `angle_rad`, `angle_deg`).
  Bare numbers are accepted with the category's default unit for compatibility;
  suffixes must belong to that category. For example `hw = 3.0 eV` and
  `hw = 3000 meV` are valid, while `hw = 2 Ang`, `kA = 50 meV` and
  `gamma = 1 V/nm` are rejected.
- Errors report `filename:line: keyword`, the reason and a correct format
  example.
- Relative paths resolve against `root` (default `.`), which itself resolves
  against the directory containing `floquet.in`. Nothing depends on the
  installation directory.

## Keyword groups

### 1. Calculation tasks and execution

| Keyword | Meaning |
| --- | --- |
| `calc` | One or more of `validate`, `bands`, `export_dressed`; `field_scan` must be run alone (combining it with other tasks is an explicit error, never silently ignored) |
| `calc_mode` | `fast` (screen), `standard` (default) or `rigorous`; `fast` always marks physics `NOT_VALIDATED` |
| `output_level` | `minimal`, `standard` (default) or `debug` |
| `overwrite` | `true` to write into an existing non-empty results directory (default `false`); only software-generated outputs are removed, and all input/scan/path checks plus symlink-conflict checks finish before anything is deleted |
| `resume` | `true` to reuse matching `field_scan` cache checkpoints (symlinked software outputs or checkpoints are rejected before use) |
| `threads` | BLAS/OpenMP thread cap applied at process start |

### 2. Wannier files and model

| Keyword | Meaning |
| --- | --- |
| `name` | Run/material name (default `material`) |
| `seedname` | Base name for automatic Wannier90 file discovery |
| `root` | Directory holding the Wannier90 files (default `.`) |
| `kind` | `wannier90` (auto-set when `seedname` is used) or `analytic` |
| `win`, `hr`, `chk`, `eig`, `spn`, `centres`, `wsvec`, `wout` | Explicit file overrides; each overrides only its own auto-detected file |
| `num_wann` | Optional override of the Wannier function count (normally read from `.win`) |
| `use_ws_distance` | Enable the Wannier90 `wsvec` pair-shift representation (`true`/`false`) |
| `spin_source` | `pauli` or a `.spn` file source |

Automatic discovery from `seedname` recognises `seedname.win`,
`seedname_hr.dat`, `seedname_centres.xyz`, `seedname_wsvec.dat`, `seedname.chk`,
`seedname.eig`, `seedname.wout` and `seedname.spn`. Discovery status, including
detected files and warnings, is printed by `floquet-soc check` and recorded in
`result.json`.

- If several distinct Wannier models are present, the code refuses to guess;
  set `seedname` or explicit file keywords.
- Missing `wsvec` produces an explicit reliability warning; missing Wannier
  centres does **not** silently fall back to atomic positions.
- Model routes accepted for `kind = wannier90` are the same validated routes as
  in v0.3.2: `.win` + `_hr.dat`, `.chk` + `_hr.dat`, `.chk` + `.eig`, or
  `u_mat` (+ `u_dis_mat`) + `.eig` (+ `.win`).

Analytic validation models (`kind = analytic`) use `model_type` (`rashba`,
`rashba_dresselhaus`, `kane_mele`, `two_level`) together with `model_alpha`,
`model_beta`, `model_hbar2_over_2m`, `model_g`, `model_q0` and `model_sign`.

### 3. System parameters and occupancy

| Keyword | Meaning |
| --- | --- |
| `num_occupied` | **Required.** Number of occupied spinor bands in the Wannier model |
| `fermi_ev` | **Required.** Static Fermi level in eV; the shared energy reference for all plots |
| `num_electrons` | Legacy alias of `num_occupied` (actual cell electron count for spinor models; no spin-degeneracy factor is applied) |
| `custom_ef` | Custom reference energy in eV (only with `energy_reference = custom`) |
| `energy_reference` | `fermi` (default), `vbm`, `absolute` or `custom` |

The static and light-dressed band structures always share one energy reference
`e_ref`; they are never zeroed independently, so light-induced band-edge shifts
remain visible. Plotting references never modify the exported effective
Hamiltonian.

### 4. Light field

| Keyword | Meaning |
| --- | --- |
| `polarization` | `linear`, `circular` or `elliptical` (aliases `circ+`, `sigma+`, `s+`, `circ-`, `sigma-`, `s-`, `lin`) |
| `hw` | Photon energy `hbar*omega` in eV (or meV); must be positive |
| `kA` | `e A0 / hbar` in 1/Å (single-axis peak) |
| `gamma` | Dimensionless amplitude `gamma = kA * a_ref` |
| `E0` | Single-axis peak electric field in V/nm, `E0 = 10 * hw[eV] * kA[1/Å]` |
| `sign` | Circular handedness `+1` or `-1` (`phi = sign * pi/2`); see the propagation/observation convention below |
| `ellipticity` | Axis ratio `A2/A1` (`0` linear, `1` circular) |
| `phi`, `phi_deg` | Explicit phase difference in radians / degrees |
| `theta_deg` | Legacy ellipticity parametrisation (`tan(theta_deg)`) |
| `e1`, `e2` | Three-component polarization basis vectors (default `1 0 0`, `0 1 0`) |
| `incidence` | Three-component incidence direction |
| `a_ref` | Reference length in Å; an explicit user value has priority over the lattice reference `|a1|` with the same `kA = gamma / a_ref` rule in single-point and scan drives |

Specify **one** amplitude keyword (`kA`, `gamma` or `E0`). When two or more are
given, their consistency is checked and inconsistent values are rejected. The
relations and the chosen `kA` / `E0` conversion are displayed automatically.
`E0` is the single-axis peak field, not an RMS or total-ellipse field.

The vector potential is
`A(t) = A0 [e1 cos(omega t) + e2 cos(omega t + phi)]` with `r = ellipticity`
and, for circular polarization, `phi = sign * pi/2`.  The convention is
**propagation along +k_hat** in the right-handed polarization basis
(`e1 x e2 = k_hat`), **viewed facing the incoming beam (looking along -k_hat
towards the source)**: `sign = +1` rotates clockwise (right-handed), `sign = -1`
counterclockwise (left-handed).  For an arbitrary crystal basis, determine the
handedness from the actual `(e1, e2, k_hat)` triad; never swap `sign` or the
Chern number merely to match a publication.

### 5. k-path and k mesh

| Keyword | Meaning |
| --- | --- |
| `kpath` | `LABEL kx ky kz ; LABEL kx ky kz ; ...` in fractional coordinates; `G` or `Gamma` renders the true Γ symbol |
| `nk_seg` | Number of k-points per segment (default 20) |
| `kmesh` | Monkhorst-Pack-like fractional mesh, `n1 n2 n3` (advanced) |

The horizontal axis of every band figure is the cumulative distance in
**Cartesian reciprocal space** (Å⁻¹): with real-space lattice rows `A` (Å),
`B = 2*pi*inv(A).T`, `k_cart = k_frac @ B`, and distance is the cumulative norm
of successive differences. All three components, including `kz`, are retained;
non-orthogonal and three-dimensional lattices are handled without a planar
approximation. High-symmetry vertical lines and labels are placed at the actual
path nodes.

### 6. Numerical solution

| Keyword | Meaning |
| --- | --- |
| `n_step` | Time slices per period (default 150; `fast`: 60, `rigorous`: 300) |
| `m_sp` | Photon-sector / harmonic truncation (default 8; `fast`: 4, `rigorous`: 16) |
| `pmax` | Maximum Fourier harmonic `|p|` (default 4; `fast`: 2, `rigorous`: 8) |
| `do_quasi` | Compute folded quasienergy diagnostic (`true`/`false`, default `false`) |
| `do_exact` | Compute Sambe / time-evolution cross-check (`true`/`false`, default `false`) |
| `jobs` | Number of parallel jobs where supported |

`pmax`, `m_sp` and `n_step` are **independent** truncations: `pmax` controls the
Peierls Fourier/Bessel harmonic order of `H(k,t)` for every first-order van
Vleck path (bands, field scans, effective HR export and read-back, convergence
and diagnostics); `m_sp` is the photon-space truncation of the Sambe/exact
solvers; `n_step` is the time-evolution discretization.  An explicit `pmax` is
never overridden by `m_sp` or `n_step`; Sambe matrix construction keeps its own
`pmax >= 2*n_harm` completeness rule.  `calc_mode` selects the defaults above
while explicit `n_step`, `m_sp`, `pmax` and `nk_seg` values in `floquet.in` take
precedence. All solver settings, the actual method and the k mesh are recorded
in `result.json` and `run.log`.

### 7. Plotting (PNG only)

| Keyword | Meaning |
| --- | --- |
| `plot_mode` | `static` -> `bands_static.png`, `effective` -> `bands_dressed.png`, `overlay` (default) -> `bands_comparison.png`, `zoom` -> `bands_zoom.png`, `field_compare`, `gap_vs_field`, `gap_map` |
| `plot_emin`, `plot_emax` | Energy window in eV (or meV) |
| `plot_width`, `plot_height` | Figure size in inches (default 3.5 × 3.5) |
| `plot_fontsize`, `plot_ticksize`, `plot_symsize`, `plot_legend_size` | Text sizes in points (14, 12, 13, 11) |
| `plot_linewidth`, `plot_framewidth` | Band and frame linewidths (1.1, 1.2) |
| `plot_static_color`, `plot_effective_color` | Colours (`black`, `#C62828` by default) |
| `plot_dpi` | PNG resolution (default 600) |
| `plot_legend`, `plot_title` | Legend and verbose title switches (default `true`, `false`) |
| `plot_ytick_step` | Vertical tick spacing in eV (optional) |
| `plot_fontfamily` | Font family (default `Arial`, with Liberation Sans / DejaVu Sans fallback) |
| `band_window` | Legacy energy window `emin emax` in eV |

Publication defaults (identical for every figure of the package): Arial with
Liberation Sans fallback, 3.5 x 3.5 inch canvas, 600 dpi, white background,
black axes of width 1.2 pt, inward ticks on all four sides, no grid, no title,
band linewidth 1.1 pt, axis title 14 pt, ticks 12 pt, high-symmetry labels
13 pt, legend 11 pt, static bands black, light-dressed bands `#C62828`,
light-grey high-symmetry guides, grey dashed Fermi line, PNG only. Every
figure is a single independent axes: there are no panels, `(a)`/`(b)` labels,
side-by-side composites or numbered file names.

Independent replotting does not recompute any Hamiltonian:

```bash
floquet-soc plot results/ --emin -0.5 --emax 0.5 --mode overlay \
    --width 4.0 --height 3.6 --effective-color "#C62828" --outdir replot/
```

`plot` writes only the figure of the requested mode (`--mode static` ->
`bands_static.png`, `--mode effective` -> `bands_dressed.png`,
`--mode overlay` -> `bands_comparison.png`, `--mode zoom` -> `bands_zoom.png`).

### 8. Field scan (`calc = field_scan`)

| Keyword | Meaning |
| --- | --- |
| `scan_hw` | Photon energies: list `1.5, 3.0, 5.0` or range `1.0:5.0:0.5` (eV); `field_scan` requires either `scan_hw` or a scalar `hw`, and every value must be finite and strictly positive |
| `scan_kA` | Field amplitudes: list or range in 1/Å (e.g. `0.00:0.10:0.02`) |
| `scan_gamma`, `scan_E0`, `scan_sign`, `scan_polarization` | Optional additional axes (dimensionless / V/nm / ±1 / names) |
| `scan_ellipticity` (alias `scan_ratio`), `scan_phi`, `scan_phi_deg` | Optional polarization-ratio and phase axes |
| `scan_mode` | `fixed_kA` (default) or `fixed_E0`; requested axes form a Cartesian product that is then deduplicated by the physical drive `A(t)` |
| `scan_nk` | Scan k mesh `n1 n2 n3` (default `24 24 1`) |
| `refine_nk` | Denser k mesh used for small-gap candidates |
| `candidate_gap` | Direct-gap threshold (eV) triggering `refine_nk` |
| `do_quasi`, `do_exact` | Execute the Sambe and/or time-evolution solvers at sampled k points (recorded explicitly as `EXECUTED` / `NOT_REQUESTED`) |
| `resume` | Reuse a schema-compatible `field_scan_cache.json` checkpoint (never bypasses output-directory protection) |

`field_scan` validates the complete Cartesian product before touching output:
all scan axes must be non-empty finite values (photon energies `> 0`, field
amplitudes `>= 0`, `scan_sign` values `-1` or `+1`), `scan_nk`/`refine_nk` must
be three positive integers, and a zero-point scan is an input error. A
`field_scan` gap evaluation, or any run using `energy_reference = vbm`,
requires `num_occupied` (or legacy `num_electrons`). Ordinary bands and HR
export with a non-VBM reference do not require an occupied-band count. The
same preflight runs for `floquet-soc check` and `floquet-soc run`; invalid
input exits with a concise error before any result is deleted or created.
Computationally identical drives are evaluated once: linear polarization
ignores `scan_sign` and phase, and circular/elliptical drives sharing the same
amplitude, ellipticity and phase are merged before cache keys, progress totals,
resume checkpoints and output lists are constructed.

The cache key is a SHA-256 digest of the complete canonical calculation
parameters: model content fingerprint (including `HR_full`/`Rlist_full` and
all Wannier input files), `ALGORITHM_VERSION`, `num_occupied_bands`, full
normalized drive (including `hw`, `kA`, `gamma`, `a_ref`, polarization, sign,
ellipticity, phase, `e1`/`e2`), solver settings, validity thresholds, coarse
or refined mesh, and candidate criteria. Legacy checkpoints are never reused;
writes are atomic. `fixed_E0` scans use `E0` on the plot x-axis, and distinct
polarization or handedness combinations produce separate curves in the same
single-axes figure.
Each scan row reports photon energy, amplitude, `E0`, handedness, polarization,
ellipticity and phase, minimum direct gap and its k position, indirect gap,
VBM/CBM, measured truncation/physics status, elapsed time and cache key. Only
actual computed quantities are plotted; no topological invariant is inferred.

## Complete minimal example

```ini
calc = bands export_dressed
name = material
seedname = wannier90
root = .
num_occupied = REQUIRED
fermi_ev = REQUIRED
polarization = circular
hw = 3.0 eV
kA = 0.05 1/Ang
sign = 1
kpath = G 0 0 0 ; X 0.5 0 0 ; S 0.5 0.5 0 ; Y 0 0.5 0 ; G 0 0 0
nk_seg = 40
plot_emin = -1.0 eV
plot_emax = 1.0 eV
output_level = standard
```

Replace both `REQUIRED` values; `floquet-soc check` reports them explicitly if
left unset.

## Field-scan example

```ini
calc = field_scan
name = material
seedname = wannier90
num_occupied = REQUIRED
fermi_ev = REQUIRED
polarization = circular
hw = 3.0 eV
kA = 0.05 1/Ang
sign = 1
scan_hw = 1.5, 3.0, 5.0
scan_kA = 0.00:0.10:0.02
scan_sign = -1, 1
scan_nk = 24 24 1
refine_nk = 48 48 1
candidate_gap = 0.02 eV
resume = true
```

## Public example

`examples/graphene/floquet.in` is the complete, runnable public example: it
lists every applicable keyword (active values plus the unused optional ones as
commented lines) with a Chinese trailing comment on each line, uses relative
paths only, and is verified by an actual run. It is also checked by the test
suite (`tests/test_v042.py`), which parses the file and asserts that every
active keyword is a real parser keyword. Run it with:

```bash
cd examples/graphene
floquet-soc run
```
