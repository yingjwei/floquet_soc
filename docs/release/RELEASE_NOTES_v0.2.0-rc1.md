# Release notes — floquet_soc v0.2.0-rc1 (untagged working tree)

**Type:** feature + long-term-maintenance uplift. The physics core is
unchanged: every material result recorded in `docs/STATUS_REGISTRY.md`
§1–§7 keeps its token (W-01…W-13, U-01…U-04, N-01, NV-01, NI-01, B-01/B-02,
NA-01 are all still WARN / NOT_VALIDATED / UNCONVERGED / BLOCKED /
NEEDS_INPUT / NOT_APPLICABLE). Nothing here "fixes" an old physics conclusion;
this release closes the documented *capability* gaps and adds the maintenance
machinery.

## Why

`docs/REQUIREMENTS_GAP_MATRIX.md` listed four capability gaps and one
process gap that blocked the framework from being called a long-term
maintenance release:

| gap | where it hurt |
|---|---|
| `.u.mat`/`.u_dis.mat` unsupported (`PHASE_A_ACCEPTANCE.md` §4) | a run that kept `write_u_matrices = .true.` output but no `.chk` could not be used at all; the code raised "not implemented yet" |
| SOC-on/off `H = H_scalar + λH_SOC` (GAP #25) | no λ decomposition interface; `soc_off_difference` refused subtraction but nothing consumed the result |
| Benchmark 4 (Kane–Mele) | the intrinsic-SOC / TRS / light-induced-gap physics had no analytic reference |
| `floquet_match_tol` = 5 meV made every MAT_C target "unreliable" | the only remedy on the table was *deleting* `outputs/` — i.e. throwing away evidence instead of reporting it correctly |
| no standards / CI / debt / dev-guide | every new contributor re-derived the conventions |

## What landed

### 1. `.u.mat` / `.u_dis.mat` input path (GAP → closed, WARN on real files)

- New `floquet_soc/core/u_mat.py`: `read_u_mat` (formatted **and** Fortran
  unformatted, auto-detected; three header variants each, strict element-count
  checking, explicit errors listing tried variants), `build_v_matrix_from_u`
  (element-for-element the same bookkeeping as `core.chk.build_v_matrix`),
  `u_mat_checks`, `infer_window`.
- New `WannierModel.from_u_mat(u_mat, eig, win, u_dis)` in `core/wannier.py`
  (H(R) reconstructed exactly like `from_chk_eig`; `_reconstruct_hr` factored
  out and shared).
- `core/spin_operator.py`: the `".u.mat rotation is not implemented yet"`
  refusal is gone. Transform resolution order is now explicit config
  (`spin.chk/eig/u_mat/u_dis_mat`) → seedname derivation
  (`MAT_C.spn` → `MAT_C.chk` / `MAT_C_u.mat` / `MAT_C_u_dis.mat`) → the historical
  `wannier90.*` names. `metadata.v_source` records which route was used, and
  `resolve_transform_files` reports per-slot where each file came from.
- `core/model_factory.build_model` gained the `files.u_mat` (+`u_dis_mat`)
  branch, so a `u.mat`-only run is buildable from config alone.

**Evidence** (`tests/test_u_mat.py`, 27 tests): `v(u.mat)` vs `chk["v_matrix"]`
= **0.0**; `from_u_mat` vs `from_chk_eig` `H(k)` over 37 k points = **0.0**;
`u_unitarity 8.9e-14`, `u_dis_isometry 9.1e-15`.
**What is still WARN:** the repository contains no real `seedname_u.mat`, so
byte layout and `u_dis` row order rest on "same construction as `read_chk` +
synthetic round-trip". Do not quote this as "real u.mat validated".

### 2. SOC-on/off λ decomposition (GAP #25 → closed, analytic PASS)

New `floquet_soc/observables/soc_decomposition.py` (+ private
`_decomp_utils.py`):

- `basis_guard(model_on, model_off)` — `num_wann`, lattice, `Rlist`/`ndegen`
  and `H(k)` shape. Its `gauge_check` is deliberately tri-state:
  `OK` (identical real-space content) / `NOT_VERIFIED` (structure agrees but
  the Wannier gauge cannot be proven from the model objects) /
  `NOT_APPLICABLE` (analytic model). The authoritative file-level rule stays
  `soc_splitting.soc_off_difference` (win/hr/centres SHA1) and `decompose`
  calls it whenever both configs are present — one rule, not two.
- `soc_matrix` (Hermitised, hard `max|H−H†|` check), `lambda_scan`
  (`H(λ)=H_off+λH_SOC`, gap-edge pairs, least-squares slope/R²/`soc_fraction`,
  `Δ(λ=0)=0` assertion), `spin_projected_split` (single-model split in the spin
  operator's eigenbasis, `NOT_VALIDATED` when the operator does not resolve the
  signs cleanly), `decompose` (high-level, JSON-serialisable).
- `floquet.py soc_decompose --config ... [--config-off ...]`.

**Evidence:** analytic Rashba α=0.1 vs α=0: `H_SOC` equals the analytic
α(σ×k) with deviation **0.0**; fitted slope differs from 2α|k| by **3.5e-18**;
R² **1.0**; `max|resid|` 3.5e-18 eV; `Δ(λ=0)` **0.0**; `soc_fraction` **1.0**.
CLI: `status=OK, method=lambda_decomposition`.
**What is still WARN:** real materials have no SOC-off run, so the λ path
returns `NEEDS_INPUT` there (by design) and only the spin-projected split is
available — exact algebra, but interpretable only where the spin operator is
complete.

### 3. Benchmark 4 — Kane–Mele (GAP → PASS 6/6)

New `floquet_soc/benchmarks/kane_mele.py::KaneMeleModel` (interface aligned
with `RashbaModel`: `Hk`, `nw`, `lattice`, `a_ref`, so `floquet_points`,
`soc_scan` and `spectrum` accept it unchanged) and `run(outdir)` registered as
`BENCHMARKS["kane_mele"]`.

| check | measured |
|---|---|
| `kane_mele_bulk_gap` | Δ(K)=Δ(K′)=**0.259807621135 eV = 3√3λ_SO**, rel err 0 |
| `kane_mele_spin_conservation` | λ_R=0 → `max|[H,σ_z]|` **0.0**; λ_R=1e-2 → 3.0e-2 |
| `kane_mele_trs` | `max|E(k)−E(−k)|` **0.0**; `max|dz(k)+dz(−k)|` **0.0** |
| `kane_mele_dirac_points` | λ_SO=0 → gap **0.0**; slope **5.196152423** = 3√3, R² **1.0** |
| `kane_mele_floquet_static_recovery` | **2.22e-16 eV**, spin **1.11e-16** |
| `kane_mele_floquet_vs_sambe` | **1.547e-13 eV** at a non-reciprocal H(t) |

**Two physics corrections to the request, documented in the module:**

1. The reference form given in the task (nearest-neighbour `sin` term) cannot
   open a gap at the Dirac points: `Σ_i sin(K·δ_i) = Im γ_NN(K) = 0`, and K is
   *defined* by `γ_NN(K)=0`. The intrinsic term is the next-nearest-neighbour
   Haldane term (`b_i = δ_p − δ_q`, `ν_i = (−1,+1,−1)`), verified numerically
   as `Σν sin(K·b_i) = +3√3/2`, `Σν sin(K′·b_i) = −3√3/2`.
2. Normalisation: with `dz = λ_SO Σν sin(k·b)` the Dirac mass is exactly
   `3√3|λ_SO|`; the Haldane-convention coupling `λ_SO^H = λ_SO/2` gives the
   same physics with a gap of `6√3λ_SO^H`.

Also: the upstream tutorial repository has **no** `graphene_KaneMele` data
(see §9), so this benchmark is analytic by necessity, not by preference.

### 4. Semantic precision for < 5 meV-gap materials (replaces deletion)

`observables/soc_scan.py` (+ private `_semantic_scan.py`,
`_semantic_report.py`) and `floquet.py soc_scan --semantic`:

- five-class taxonomy: `single_band_valid` / `symmetry_forced_exact` /
  `symmetry_forced_residual` / `near_degenerate_subspace` /
  `insufficient_evidence`, with the criterion string and its source returned in
  the result;
- three **independent** dimensions, never derived from each other:
  `matching_quality` (overlap / `w_main` / `w_sum`), `label_determinacy`
  (`gap/tol`), `subspace_validity` (projector completeness, in-subspace
  splitting spectrum);
- `subspace_detail` returns `symmetry_forced_degeneracy`,
  `residual_is_numerical`, `residual_meV` and a human-readable note;
- `save()` additionally writes `soc_scan_semantic.md` (9-column table +
  three-dimension table + a "conclusions that must not be quoted" section).

**Measured:** MAT_C Γ/X/S gap-edge pairs **0.31/0.39/0.41 meV** (valence) and
**0.26/0.13/0.11 meV** (conduction) — all below the 5 meV tolerance; Pt is
**exactly 0.0** at X/W/L. Because Γ, X, S are TRIMs (and Pt additionally obeys
PT), those pairs are *symmetry-enforced* degeneracies: the 0.1–0.4 meV is
Fourier-interpolation residue (same origin as W-08's 0.43 meV median), **not**
SOC splitting. `matching_quality` is PASS there (overlap = `w_main` = 1.0) —
which is exactly why the old single boolean `reliable` flag was the wrong
instrument.

This layer **replaces** the "delete `outputs/`" remedy: nothing is deleted,
nothing is hidden, every number is labelled with its quotability level.

### 5. Symmetry: Kramers points + T-Kramers conservation

`core/symmetry.py` gained (with `find_kpairs` byte-for-byte unchanged):

- `kramers_points(kpts, tol)` → `{mask, indices, frac, labels, n}`
  (criterion `min-image dist(2k, ℤ³)`; 2×2×2 mesh → 8 TRIMs);
- `trs_partner_deviation(S_mats, kpts)` → per-k deviation of
  `spec S(−k)` vs `−spec S(k)` (the criterion already validated in
  `spin_wannier.checks`, **not** the element-wise `E_i+E_j` test that
  `README.md` documents as wrong);
- `symmetry_breaking_report(...)` → PASS / WARN / **NOT_VALIDATED** (no `−k`
  partner ⇒ never PASS; `dev = inf`, not 0);
- `floquet.py symmetry`.

**Measured on real Pt data:** `n_kpts=7`, `kramers_points=3`, `pairs=5`,
`max_dev **2.76e-9**`, `median **5.8e-11**` → PASS.

### 6. Typed configuration (primitive obsession → domain types)

New `floquet_soc/core/config_schema.py`: `ModelKind`, `SpinSource`,
`Polarization` (the member set is *measured* from what `make_drive` and
`peirce.Drive` actually accept, and a test calls each consumer to prevent
drift), `FilesConfig`, `SpinConfig`, `DriveConfig`, `NumericsConfig`,
`BandInfo`, `ConfigSchema`. The allowlist now has exactly one source
(`_KNOWN_SUBKEYS`), and `to_dict()` returns a plain `dict` that is
`==` to the `json.load` result for all six shipped configs — so the hundreds
of existing `cfg.get(...)` call sites are untouched.
`core/model_factory.py` shrank from 178 to 117 lines: validation moved into the
schema, path resolution stayed put. 33 tests / 56 subtests.

### 7. Validation protocol (industrial tolerances)

`floquet_soc/validation/protocol.py`: `CheckResult`, `Tolerance`,
`TOLERANCES` (16 entries; every `rationale` must cite a real file in the
repository or construction raises — two anti-fabrication guards), `classify`
(boundary-inclusive, `warn_factor` band, `tol=0` handled), `ValidationProtocol`
(missing context → `NEEDS_INPUT`, never a crash), `cross_validate` (median/MAD
outlier standard across materials), `assert_token_consistency` (a PASS count
that contains `NOT_VALIDATED` raises).
`floquet_soc/validation/report.py`: `render_markdown` / `write_report` (md +
json; `report.json` summary keys match the existing benchmark reports).
38 tests / 39 subtests. Registered as `measured_ceiling` rather than
`acceptance` where the number only proves "no regression from the recorded
value" (Pt band interpolation 54.1 meV, Pt off-grid Kramers 0.43/4.54 meV).

### 8. CI/CD, debt monitoring, data acquisition

- `.github/workflows/ci.yml`: `test` (matrix unchanged, ruff still
  informational, `--junitxml` + artifact on failure), `validation-report`
  (analytic benchmarks + debt scan + artifact; `mat_c_spin` is the only
  private-data dependency and is skipped explicitly), `token-consistency`
  (exits 0 with `skipped: outputs/ not in repository` when `outputs/` is
  absent). `python -m floquet_soc.benchmarks` does not exist (no
  `__main__.py`) — CI uses an inline `from floquet_soc.benchmarks import
  BENCHMARKS` loop instead.
- `tools/debt_monitor.py` (stdlib AST): long functions/classes/modules,
  ≥8-line duplicate blocks, TODO/FIXME, exception swallowing, `print` in
  library code, hard-coded absolute paths, missing `from __future__`, branch
  complexity. Live repository: **102 files / 23346 lines → P1=4, P2=108,
  P3=12**; exit 1 when P1 exceeds `--max-p1` (default 0).
  Current P1s: `cli.py` (2107 lines), `core/wannier.py` (1146), an 18-line
  duplicate block in the stage-A/B tests, 4 swallowed exceptions in
  `spin_plot.py`.
- `tools/fetch_wannier_data.py`: dry-run by default, `git show HEAD:<path>`
  per file (whole-tree checkout fails on Windows for names containing `:`),
  required-file verification against upstream blob ids, and
  `benchmarks_data/materials/MANIFEST.json` with repo URL, pinned commit,
  licence and verification result. `--verify-existing` proves the vendored Pt
  data: **10/10 IDENTICAL** (SHA256) to `wannier-tutorials@1ea0739`.

### 9. Documentation

`CODING_STANDARDS.md` (501 lines; naming, dependency directions with the seven
**measured** deviations D-1…D-7, docstring four-part form, token vocabulary,
test requirements, prohibition list) and `docs/DEVELOPER_GUIDE.md` (610 lines;
architecture, the three MINIMAL input paths, how to add a benchmark / an
observable / a validation check, runnable API examples, eight classes of traps,
release checklist, extension-point index). `DIRECTORY.md` updated.

## Facts that contradict the task brief

Reported as found, not worked around silently:

1. **Upstream data paths in the brief do not exist.**
   `wannier-tutorials` is organised by year/workshop; there is no `examples/`
   tree, no `examples/topological_insulators/graphene_KaneMele`, no
   `examples/magnetic_materials/bcc_Fe`, no `examples/2D_materials/janus_WSe2`.
   Real: `2022_05_Trieste/DAY2_WBERRI/advanced/spin_hall/data_Pt` (✓, and
   byte-identical to the vendored copy). `bcc_Fe` exists only as Quantum
   ESPRESSO input decks (`2022_05_Trieste/DAY1_W90/ex6`), unusable as a Wannier
   benchmark. `wannier_tools` has `examples/MoS2-1Tp` and `examples/WSe2-1Tp`,
   but no `graphene_KaneMele` and no `janus_WSe2`.
2. **Licence status.** `wannier-tutorials` has **no LICENSE file and no
   copyright/licence statement in its README**; `wannier_tools` is GPL-3.0.
   Both are recorded in `MANIFEST.json`; upstream files are not bundled into
   the package.
3. **The Kane–Mele reference formula** in the brief cannot open the gap (see
   §3 above).
4. **`resolve_points` alias bug** (pre-existing): the alias table mapped `"g"`
   → `"Γ"` *before* looking at the config's own kpath labels, so the Pt
   benchmark (whose Γ is labelled `"G"`) could not be addressed with `"G"`.
   Fixed: an exact label match now wins; `python floquet.py symmetry --config
   configs/pt.json` relies on it.
5. **`_u.mat` cannot be turned into a model without `.win`** — it stores no k
   coordinates, no lattice and no disentangling window. `from_u_mat` therefore
   requires (or auto-discovers) `<seed>.win` and says so, instead of inferring
   a mesh from `.eig`.
6. **`tests/` had no `C:\...\Desktop` fixture path** any more (the
   `STATUS_REGISTRY` §7 SKIP-01 text was stale); corrected in place.

## Verification

```
python -m pytest -q                     → 374 passed, 4 skipped, 0 failed
python -m floquet_soc.cli benchmark --which kane_mele   → exit 0 (PASS 6/6)
python floquet.py soc_decompose --config <on> --config-off <off>  → status=OK, R²=1.0
python floquet.py symmetry --config configs/pt.json     → PASS, max dev 2.8e-9
python floquet.py soc_scan --config configs/pt.json --semantic → WARN + soc_scan_semantic.md
python tools/debt_monitor.py --root .                   → P1=4 P2=111 P3=12 (exit 1)
python tools/fetch_wannier_data.py --dry-run --verify-existing → Pt 10/10 IDENTICAL
python -m pytest --co -q | wc -l                        → 34 test files
```

All eight registered benchmarks in one pass (each `run(outdir)`):

| benchmark | summary |
|---|---|
| `rashba` | 6 PASS / 0 FAIL |
| `rashba_dresselhaus` | 5 PASS / 0 FAIL |
| `floquet_rashba` | 8 PASS / 0 FAIL |
| `mat_c_spin` | 10 PASS / 0 FAIL |
| `pt` | 13 PASS / 5 WARN / 0 FAIL (the 5 WARN are the documented W-07…W-11) |
| `spin_degenerate` | 3 PASS / 0 FAIL |
| `magnetic_soc` | 4 PASS / 0 FAIL |
| `kane_mele` (new) | 6 PASS / 0 FAIL |
| **total** | **55 PASS / 5 WARN / 0 FAIL** |

Debt after the `validation/` module split (`protocol.py` 953 → `judgement.py` 165 +
`tolerances.py` 314 + `protocol.py` 542): **P1=4, module-size=7**; no v0.2.0 module
is a P1 any more. The four remaining P1 are pre-existing: `cli.py` (2115),
`core/wannier.py` (1184), an 18-line duplicate block in the stage-A/B tests, and
four swallowed exceptions in `observables/spin_plot.py`.

Not verified on this machine: GitHub Actions runtime (no runner), and the
`_u.mat` byte layout against a real file (none exists in the repository).

## Remaining non-PASS (unchanged, by design)

- All §1–§4 material rows of `STATUS_REGISTRY.md` (MAT_C/Pt WARN, `U-01`
  photon truncation UNCONVERGED, `B-01` official `hr.dat` BLOCKED, `NI-01`
  SOC-on/off NEEDS_INPUT for real materials, `NA-01` Pt SOC splitting
  NOT_APPLICABLE).
- New: `NEW-01` real-material λ decomposition, `NEW-02` real u.mat file,
  `NEW-05` semantic conclusions are degradations not upgrades, `NEW-06` CI
  runtime.
- `docs/REQUIREMENTS_GAP_MATRIX.md` §5.4 (point-group allowed-term
  enumeration) is still WARN/GAP: Kramers/TRIM quantification is not the same
  thing as enumerating symmetry-allowed SOC terms.
