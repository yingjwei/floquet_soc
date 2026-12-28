# Output reference (v0.4.7)

`floquet-soc run` writes a single flat results directory, `./results/` by
default (override with `--outdir`). `floquet-soc example` writes into
`<outdir>/results/`. An existing non-empty results directory is never
overwritten unless `overwrite = true` in `floquet.in` or `--overwrite` on the
command line. All figures are PNG only (600 dpi); no PDF, SVG or external-code
input files are produced.

## Output levels

| Level | Files |
| --- | --- |
| `minimal` | the single figure selected by `plot_mode`, `result.json`, `run.log`; `wannier90_hr.dat` when `export_dressed` is requested |
| `standard` (default) | all of `minimal`, plus `bands_static.dat`, `bands_data.npz`, `gap_report.csv`; `bands_effective.dat` when light-dressed bands exist; `wannier90_hr.dat` when `export_dressed` is requested |
| `debug` | all of `standard`, plus `bands_static.png`, `bands_dressed.png`, `bands_comparison.png`, `bands_zoom.png`, `physics_validity.json`, `convergence.json`; `harmonics.npz` and `effective_hr.npz` when `export_dressed` is requested |

Exactly one PNG is written per requested view. `plot_mode` chooses it:
`static` -> `bands_static.png`, `effective` -> `bands_dressed.png`,
`overlay` -> `bands_comparison.png`, `zoom` -> `bands_zoom.png`. No duplicate
view, no composite figure and no numbered file name is produced.
`floquet-soc plot --mode` regenerates only the figure the user selects, without
rerunning any Floquet calculation.

`result.json` always retains the essential reproducible metadata even at
`minimal`: version and algorithm version, lattice rows in Å, Wannier centres
and their source, orbital order (no reordering), number of Wannier functions,
occupied spinor bands, static `fermi_ev`, shared `energy_reference` and `e_ref`,
discovered Wannier files and warnings, drive parameters with units, solver
settings and calculation mode, export read-back validation, physics validity
status and the output file list. `output_files` lists exactly the files written
for that run, including every polarization/handedness scan figure and debug
artefact; it never records a file that was not created.

## Band data for independent replot

Both `bands_static.dat` and `bands_effective.dat` are self-describing. They
start with a header declaring the format, column names, energy unit, k-path
distance unit, energy reference, `e_ref`, high-symmetry labels, node indices
and a JSON metadata line. The header makes the number of band columns
unambiguous; extra metadata columns are never interpreted as bands. `x` is the
cumulative Cartesian reciprocal-space distance in Å⁻¹ (`B = 2*pi*inv(A).T`),
and energies are in eV relative to the shared `e_ref`.

`bands_data.npz` stores the same arrays (`x`, `energies`, optional
`energies_effective`, `kpts`, `labels`, `node_indices`, `lattice`, `e_ref_ev`,
`energy_reference`, metadata). Both formats are read by
`floquet-soc plot`, which handles v0.3.2 band DAT files as well; headerless
DAT tables are rejected rather than guessed.

## WannierTools-compatible effective Hamiltonian

`wannier90_hr.dat` (written when `export_dressed` is in `calc`) is the static
first-order van Vleck real-space Hamiltonian `H_eff(R)` in standard Wannier90
format: `num_wann` and `nrpts` headers, explicit `R` list, `ndegen = 1`, 15
decimals, LF line endings, and the original Wannier orbital order and SOC
basis preserved. It is not a folded quasienergy spectrum and not a
time-dependent Hamiltonian.

The export is verified by independent read-back: the file is parsed with the
standard `read_hr` routine, Fourier-transformed at 13 test k-points (including
Γ), and compared against the direct k-space `H_eff(k)` from the solver. The
result (`status`, maximum matrix difference, maximum eigenvalue difference and
maximum Hermiticity deviation) is recorded under `export_validation` in
`result.json`. A failed read-back sets the run status to `FAIL`.

`debug` additionally writes `harmonics.npz` (Fourier harmonics `H_p(R)`,
`T_p`, `ndegen`) and `effective_hr.npz` (`H_eff(R)`, `R`, `ndegen`, units eV).

No `wt.in` file is generated, no external program is invoked, and no Chern
number, Berry curvature or Wilson loop is computed. WannierTools appears only
in the independent public verification example under
`examples/graphene/wanniertools/` (hand-written `wt.in` plus raw outputs); it
is not a dependency of the package and none of its source or binaries are
shipped.

## Gap report

`gap_report.csv` lists the minimum direct gap (eV), indirect gap (eV), VBM and
CBM energies and their **fractional k coordinates**, for the static and
light-dressed bands. Every row carries a `kind` field that states exactly how
the gap was obtained:

| `kind` | Meaning |
| --- | --- |
| `path_static`, `path_effective` | sampled on the high-symmetry k path only; **not** a global BZ gap |
| `uniform_mesh_effective` | uniform Brillouin-zone mesh (`scan_nk`) |
| `refined_mesh_effective` | local refined mesh (`refine_nk`) for small-gap candidates |

`scope`, `mesh` and `num_occupied_bands` record the sampling domain, the k
mesh and the occupation used for the VBM/CBM split. For field scans the report
additionally contains one row per parameter combination with photon energy
(`hw_ev`), amplitude (`kA_inv_ang`), `gamma`, `E0_v_nm`, handedness,
polarization, ellipticity and phase, truncation/physics/exact statuses,
timing and cache key. A closed direct gap is reported as a numerical result
only; it is not evidence of a topological phase transition.

The CSV is written only after the physics-validity and exact-solver stages
finish, so every status column agrees with `result.json`. Statuses use one
vocabulary: `NOT_REQUESTED` (diagnostic not enabled), `NOT_EVALUATED`
(requested but no metric computed), `EXECUTED` (solver ran; an execution flag,
not a verdict), `PASS`, `FAIL`, `UNVERIFIED` (inconclusive spectrum match or
borderline grade), and `NOT_VALIDATED` (overall physics validity not
established; `physics_status` additionally keeps the legacy value
`VALIDATED_NONRESONANT` when evaluated components pass at the sampled points).
`exact_status`/`exact_solver_status` are distinct: the former records execution,
the latter the graded verdict. `exact_kpoints` and `exact_validation_scope`
state the actual k points checked; an exact-solver check is a local verification
at those k points and never a whole-Brillouin-zone `PASS`.

Field scans deduplicate tasks by the physical vector potential `A(t)`: linear
polarization is computed once regardless of `scan_sign`, and circular/elliptical
combinations with the same amplitude, ellipticity and phase share one task.
Cache keys, progress totals, resume checkpoints, CSV rows and `output_files`
all follow the deduplicated task list, and polarization figures are likewise
generated only for distinct physical drives.

## Figures

Every figure is one independent single-axes PNG. There are no multi-panel or
side-by-side figures, no `(a)`/`(b)`/`(c)` panel labels, no numeric file-name
prefixes and no stitched images; static and light-dressed bands are compared by
overlaying them in one coordinate system.

All plotting entry points share one configuration (`PlotConfig`, defaults in
the table below) -- no module defines its own font, canvas, colour or line
width:

| Parameter | Default | Keyword |
| --- | --- | --- |
| font | Arial (fallback Liberation Sans) | `plot_fontfamily` |
| canvas | 3.5 x 3.5 inch | `plot_width`, `plot_height` |
| resolution | 600 dpi | `plot_dpi` |
| background | white | -- |
| axis-title size | 14 pt | `plot_fontsize` |
| tick-label size | 12 pt | `plot_ticksize` |
| high-symmetry label size | 13 pt | `plot_symsize` |
| legend size | 11 pt | `plot_legend_size` |
| band linewidth | 1.1 pt | `plot_linewidth` |
| frame linewidth | 1.2 pt | `plot_framewidth` |
| static band colour | black | `plot_static_color` |
| light-dressed band colour | `#C62828` | `plot_effective_color` |
| tick direction | inward (all four sides) | -- |
| title | off | `plot_title` |
| grid | off | -- |
| output format | PNG only | -- |

Static and light-dressed bands always share one energy reference (the Fermi
level is never shifted separately). High-symmetry tick positions come from the
actual reciprocal-space path length (`B = 2*pi*inv(A).T`). Legends are placed
outside the data area and `bbox_inches="tight"` prevents clipped labels.

| File | Content |
| --- | --- |
| `bands_static.png` | static bands on the shared energy reference |
| `bands_dressed.png` | light-dressed (first-order van Vleck) bands |
| `bands_comparison.png` | static and light-dressed bands overlaid in one axes |
| `bands_zoom.png` | zoomed view around the energy reference |
| `gap_vs_field.png`, `gap_vs_field_<polarization>.png`, `gap_map*.png` | field-scan direct gap vs amplitude (`fixed_E0` uses `E0` on the x-axis) and photon-energy x amplitude map; distinct polarization/handedness combinations are separate curves; a single-field curve uses a visible marker. Multi-parameter maps use physical names such as `gap_map_circular_plus.png`, `gap_map_circular_minus.png`, `gap_map_linear.png`, with ellipticity (`r...`) and phase (`phi...deg`) tags when those axes are distinguished; a single map is `gap_map.png`. |

The independent WannierTools verification figures (`bands.png`,
`berry_curvature.png`, `edge_states.png`) are not produced by the program.
They live only in the public example directory
`examples/graphene/wanniertools/`, are drawn with the same style defaults, and
are generated by an example-local script from the raw WannierTools output
files kept next to them.

## Status vocabulary

| Token | Meaning |
| --- | --- |
| `PASS` | check ran and met its tolerance; the only passing token |
| `WARN` | ran, outside tolerance but within a factor of 2, or a documented caveat |
| `FAIL` | ran and failed |
| `BLOCKED` | cannot run because of a missing external dependency |
| `SKIP` | not applicable / not requested |
| `NEEDS_INPUT` | required input data missing; an unrun check is never a pass |
| `NOT_VALIDATED` | computed, but not independently or physically validated |
| `NOT_EVALUATED` | the check was not run; its numeric value is `None` and it can never be a pass |
| `UNCONVERGED` | truncation/grid insufficient |
| `UNVERIFIED` | a requested comparison could not be matched reliably (for example ambiguous Sambe physical branches); no numeric value is reported |
| `NOT_APPLICABLE` | quantity does not apply (e.g. symmetry-forbidden splitting) |

`status` (technical/format correctness) and `physics_validity.status` (whether
the high-frequency approximation is trustworthy at the chosen drive) are
reported separately. `NOT_VALIDATED` never blocks an export whose format and
read-back validation passed. `fast` mode is for screening only: it always
reports `NOT_VALIDATED` and its unrun components are `NOT_EVALUATED`, so it
can never report `VALIDATED_NONRESONANT`. `standard` evaluates the available
diagnostics; `rigorous` additionally performs the requested uniform-mesh
convergence check and exact-solver cross-checks. `result.json` records
`exact_solvers` with `EXECUTED` or `NOT_REQUESTED` for `do_quasi`/`do_exact`,
and any unexecuted external material-data validation is `NOT_VALIDATED`.
Exact quasienergy comparisons are one-to-one periodic matches for
equal-dimension physical spectra and physical-branch matches (photon
replicas removed) for Sambe extended space; an unreliable identification is
recorded as `UNVERIFIED` and its metric stays `None` (`NOT_EVALUATED`).
The exported-HR read-back residual is recorded separately under
`validity_diagnostics.hr_readback`; `validity_diagnostics.wannier_diff_ev`
is reserved for a measured DFT-to-Wannier fit error and stays `None` when no
such measurement is supplied (the `wannier_interpolation` component is then
`NOT_EVALUATED`, never `PASS`). In `standard` mode a gap difference sampled
on the 1D k path is reported as `kpath_gap_diff_ev`/`kpath_details` and never
as full-Brillouin-zone `kgrid_gap_diff_ev`; only `rigorous` mode evaluates a
uniform-mesh grid comparison. The executed task list is recorded in
`result.json` under `tasks_executed`.

## Logs

`run.log` records stage names, k-point counts, model size, photon energy and
field amplitude, elapsed time, estimated remaining time, cache hits and final
status. Workflow-stage progress and per-k-point sampling progress are reported
on separate lines; the stage numerator never exceeds its denominator, the
remaining-time estimate is never negative, and the last stage is `100%`. It is
written on Linux clusters without any GUI interaction.

## Legacy JSON workflows

Advanced subcommands (`validate`, `bands`, `field_scan`, `mnosp`, `benchmark`,
`scan`, `converge`, etc.) still accept JSON configurations and write their
historical report files under `<outdir>/<name>/<calc>/`; their format is
documented in the command-line `--help` output. New calculations should use
the single `floquet.in` workflow above.
