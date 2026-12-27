# Output reference (v0.4.0)

`floquet-soc run` writes a single flat results directory, `./results/` by
default (override with `--outdir`). `floquet-soc example` writes into
`<outdir>/results/`. An existing non-empty results directory is never
overwritten unless `overwrite = true` in `floquet.in` or `--overwrite` on the
command line. All figures are PNG only (600 dpi); no PDF, SVG or external-code
input files are produced.

## Output levels

| Level | Files |
| --- | --- |
| `minimal` | `wannier90_hr.dat` (when `export_dressed` is requested), `bands_comparison.png`, `result.json`, `run.log` |
| `standard` (default) | all of `minimal`, plus `bands.png`, `bands_static.dat`, `bands_effective.dat`, `bands_data.npz`, `gap_report.csv`; `wannier90_hr.dat` when `export_dressed` is requested |
| `debug` | all of `standard`, plus `bands_static.png`, `bands_effective.png`, `bands_side_by_side.png`, `bands_zoom.png`, `harmonics.npz`, `effective_hr.npz`, `physics_validity.json`, `convergence.json` |

Identical figures are hardlinked (or copied when hardlinks are unsupported)
instead of being re-rendered, so no duplicated image bytes are written.

`result.json` always retains the essential reproducible metadata even at
`minimal`: version and algorithm version, lattice rows in Å, Wannier centres
and their source, orbital order (no reordering), number of Wannier functions,
occupied spinor bands, static `fermi_ev`, shared `energy_reference` and `e_ref`,
discovered Wannier files and warnings, drive parameters with units, solver
settings and calculation mode, export read-back validation, physics validity
status and the output file list.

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
number, Berry curvature or Wilson loop is computed.

## Gap report

`gap_report.csv` lists the minimum direct gap (eV), indirect gap (eV), the k
point of the minimum direct gap, and VBM/CBM positions for the static and
light-dressed bands. For field scans it contains one row per parameter
combination with photon energy (`hw_ev`), amplitude (`kA_inv_ang`), `gamma`,
`E0_v_nm`, handedness, polarization, direct and indirect gaps, VBM/CBM,
convergence and physics status, timing, cache key, and any `refined_*` values
from `refine_nk`.

## Figures

Publication defaults are shared by every plotting entry point: white
background, black axes of width 1.2, inward ticks on all four sides, no grid,
band linewidth 1.1, title 14 pt, high-symmetry labels 13 pt, tick labels 12 pt,
legend 11 pt, light-grey high-symmetry vertical lines, grey dashed Fermi line,
true Γ label, Times New Roman with a Linux serif fallback, PNG at 600 dpi.

| File | Content |
| --- | --- |
| `bands_comparison.png` | static + light-dressed overlay on the shared energy reference |
| `bands.png` | same content as `bands_comparison.png` (hardlink, no duplicate bytes) |
| `bands_{static,effective,side_by_side,zoom}.png` | `debug` extra views |
| `gap_report.csv` | gap table (standard and debug) |
| `gap_vs_field.png`, `gap_map.png` | field-scan direct gap vs amplitude and photon-energy × amplitude map |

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
| `UNCONVERGED` | truncation/grid insufficient |
| `NOT_APPLICABLE` | quantity does not apply (e.g. symmetry-forbidden splitting) |

`status` (technical/format correctness) and `physics_validity.status` (whether
the high-frequency approximation is trustworthy at the chosen drive) are
reported separately. `NOT_VALIDATED` never blocks an export whose format and
read-back validation passed. `fast` mode always reports `NOT_VALIDATED`.

## Logs

`run.log` records stage names, k-point counts, model size, photon energy and
field amplitude, elapsed time, estimated remaining time, cache hits and final
status. It is written on Linux clusters without any GUI interaction.

## Legacy JSON workflows

Advanced subcommands (`validate`, `bands`, `field_scan`, `mnosp`, `benchmark`,
`scan`, `converge`, etc.) still accept JSON configurations and write their
historical report files under `<outdir>/<name>/<calc>/`; their format is
documented in the command-line `--help` output. New calculations should use
the single `floquet.in` workflow above.
