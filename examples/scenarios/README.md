# Regression scenarios (Floquet-SOC 0.4.8)

Two directly runnable scenarios based on the small graphene Wannier model
(`root = .`, including `wannier90_hr.dat`), covering the v0.4.5/v0.4.6 fixes
and re-verified on the frozen 0.4.7/0.4.8 core.

## `field_scan_dedup/` — physical-drive deduplication and polarization grouping

- Inputs: `scan_hw = 20, 30`, `scan_kA = 0.02, 0.04`,
  `scan_polarization = linear, circular`, `scan_sign = -1, 1`
  (16 parameter combinations).
- Result: **PASS**. Deduplication by physical drive yields 12 unique drives
  (4 linear + 8 circular) and 12 unique cache keys; linear polarization is no
  longer duplicated over `sign`.
- Figures: `gap_map_linear.png`, `gap_map_circular_plus.png`,
  `gap_map_circular_minus.png` (no duplicate `linear_plus/linear_minus`), plus
  `gap_vs_field.png`, `gap_vs_field_linear.png`, `gap_vs_field_circular.png`.
- `gap_report.csv` has 12 rows; `output_files` matches disk; final progress
  line `12/12 (100%) eta=0.0s`.

## `status_csv/` — exact diagnostic status consistency between CSV and JSON

- Inputs: `do_exact = true`, `do_quasi = true`.
- Result: **PASS**. `result.json` has `exact_status = EXECUTED`,
  `exact_kpoints = [[0.3333333333, -0.3333333333, 0.0]]`;
  `exact_status / exact_solver_status / validity_status` agree exactly between
  `gap_report.csv` and `result.json`.
- `exact_validation_scope` states
  `"listed exact_kpoints only (local verification, not whole Brillouin-zone PASS)"`.

## Run

From either scenario directory (with `floquet-soc 0.4.8` installed):

```bash
floquet-soc check floquet.in
floquet-soc run floquet.in --outdir results --overwrite
```
