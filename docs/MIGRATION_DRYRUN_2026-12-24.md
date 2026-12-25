# Directory migration dry-run (2026-12-24)

Read-only inventory of root-level items; **nothing was moved, deleted or renamed**.
Generated in the remediation session; rollback for any future move = git checkout of the
moved paths + restoration from the external backup recorded in STATUS/report.

| item | type | size | git tracked | sha256 (files <= 20 MB) | references in code/docs | proposed target (not executed) |
|---|---|---:|---|---|---|---|
| `.gitattributes` | file | 0.00 MB | yes | 5e36f63af83185da | — | _keep (no action) |
| `.github` | dir | 0.01 MB | yes | — | test_fetch_data.py, CODE_HYGIENE_AUDIT_2026-10-28.md, DEVELOPER_GUIDE.md, MNOSP_PORT.md | _keep (no action) |
| `.gitignore` | file | 0.00 MB | yes | ea40d05a2e1d42a9 | CODE_HYGIENE_AUDIT_2026-10-28.md, DEVELOPER_GUIDE.md, RELEASE_NOTES_v0.1.1-rc1.md, RELEASE_NOTES_v0.1.2-rc1.md | _keep (no action) |
| `.pytest_cache` | dir | 0.05 MB | no | — | debt_monitor.py, find_unused_defs.py | _keep (no action) |
| `.ruff_cache` | dir | 0.01 MB | no | — | debt_monitor.py | _keep (no action) |
| `.workbuddy` | dir | 0.51 MB | no | — | README.md, reorganize_outputs.py, DIRECTORY.md | _keep (no action) |
| `AGI_MAINTENANCE_PROMPT.md` | file | 0.01 MB | no | 42973b4953f27a8a | — | archive/prompts (historical maintenance prompt) |
| `AGI_URGENT_MAINTENANCE_PROMPT.md` | file | 0.01 MB | no | e58cbbabc1306c34 | — | archive/prompts (historical maintenance prompt) |
| `AI_REVIEW_APPENDIX.md` | file | 0.02 MB | no | ca477ed6bef01b1c | — | docs/reports/ (keep; audit appendix) |
| `AI_REVIEW_BRIEF.md` | file | 0.02 MB | no | 147a0ba4f31a3854 | — | docs/reports/ (keep; audit summary) |
| `CHANGELOG.md` | file | 0.01 MB | yes | 5a631b87397be7f5 | DEVELOPER_GUIDE.md, DIRECTORY.md | _keep (no action) |
| `CODING_STANDARDS.md` | file | 0.04 MB | no | e24620d0f96094e3 | CODE_HYGIENE_AUDIT_2026-10-28.md, DEVELOPER_GUIDE.md, RELEASE_NOTES_v0.2.0-rc1.md, REQUIREMENTS_GAP_MATRIX.md | _keep (no action) |
| `DIRECTORY.md` | file | 0.01 MB | yes | a1f0f93346e945dc | DEVELOPER_GUIDE.md, RELEASE_NOTES_v0.2.0-rc1.md, README.md | _keep (no action) |
| `Floquet.lnk` | file | 0.00 MB | no | fb27397a7f2f6846 | CODE_HYGIENE_AUDIT_2026-10-28.md | _keep (no action) |
| `LICENSE` | file | 0.00 MB | yes | 3284724833e280ec | test_fetch_data.py, RELEASE_NOTES_v0.2.0-rc1.md, REQUIREMENTS_GAP_MATRIX.md, STATUS_REGISTRY.md | _keep (no action) |
| `MANIFEST.in` | file | 0.00 MB | yes | 75962f1a5116e10d | DIRECTORY.md | _keep (no action) |
| `README.md` | file | 0.01 MB | yes | b7aac5cf681d6281 | symmetry.py, __init__.py, READING_LIST.md, RELEASE_NOTES_v0.1.3-rc1.md | _keep (no action) |
| `VERSION` | file | 0.00 MB | yes | c16725acefb2bb8e | test_release_regressions.py, CODE_HYGIENE_AUDIT_2026-10-28.md, DEVELOPER_GUIDE.md, RELEASE_NOTES_v0.1.1-rc1.md | _keep (no action) |
| `MAT_B_floquet_verdict.png` | file | 0.22 MB | no | 179c795579ee7bb5 | mat_b.json | archive/data (historical figure computed with pre-2026-12-24 formulas) |
| `__pycache__` | dir | 0.04 MB | no | — | CODE_HYGIENE_AUDIT_2026-10-28.md, debt_monitor.py, find_unused_defs.py | _delete_candidate (bytecode cache) |
| `_gh_probe` | dir | 0.07 MB | no | — | CODE_HYGIENE_AUDIT_2026-10-28.md | _delete_candidate (one-off probe output) |
| `benchmarks_data` | dir | 21.17 MB | yes | — | cli.py, test_fetch_data.py, test_pt_physics.py, test_soc_decomposition.py | _keep (no action) |
| `build` | dir | 0.89 MB | no | — | mat_c_spin.py, pt.py, cli.py, cache.py | _delete_candidate (stale build/lib copy; pip builds from source) |
| `configs` | dir | 0.04 MB | yes | — | mat_c_spin.py, pt.py, cache.py, input_file.py | _keep (no action) |
| `debt_report.json` | file | 0.04 MB | no | 4aa3a49dab4a902a | CODE_HYGIENE_AUDIT_2026-10-28.md | archive/reports (generated) |
| `debt_report.md` | file | 0.00 MB | no | b42686bbab3f0dff | — | archive/reports (generated) |
| `dist` | dir | 0.31 MB | no | — | kane_mele.py, mat_c_spin.py, pt.py, cli_plotting.py | _delete_candidate (stale wheel; rebuild on release) |
| `docs` | dir | 0.30 MB | yes | — | kane_mele.py, config_schema.py, model_factory.py, symmetry.py | _keep (no action) |
| `floquet.py` | file | 0.00 MB | yes | 1e518a86af1e1929 | cli.py, floquet_points.py, spin_texture_map.py, dft_spin.py | _keep (no action) |
| `floquet_laser_phase_control_primer.html` | file | 0.10 MB | no | 6a96c9f258c71b5d | — | docs/notebooks/ (keep) |
| `floquet_minimal_example.png` | file | 0.07 MB | no | d1061b63e108a385 | — | docs/notebooks/ (keep) |
| `floquet_notebook.html` | file | 0.20 MB | no | 453beb88bec2544a | — | docs/notebooks/ (keep) |
| `floquet_primer.html` | file | 0.04 MB | no | d87421db2eab9f40 | — | docs/notebooks/ (keep) |
| `floquet_soc` | dir | 0.94 MB | yes | — | kane_mele.py, cli.py, cache.py, config_schema.py | _keep (no action) |
| `floquet_soc.egg-info` | dir | 0.02 MB | no | — | — | _delete_candidate (generated metadata) |
| `floquet_mat_d.py` | file | 0.00 MB | no | c2ce858c3ea7739b | mat_d.json | _keep (no action) |
| `floquet_mat_b.py` | file | 0.01 MB | no | 6cb7d4bbad4e30e3 | — | _keep (no action) |
| `github_structure_test_report.json` | file | 0.00 MB | no | 740575a1da36a6c5 | CODE_HYGIENE_AUDIT_2026-10-28.md | archive/reports (generated) |
| `install.cmd` | file | 0.00 MB | no | f61b216b1eae4af4 | wannier_audit.py | _keep (no action) |
| `install.py` | file | 0.01 MB | no | 4a3867d5ae2ca22d | wannier_audit.py | _keep (no action) |
| `install.sh` | file | 0.00 MB | no | 7ee107c2509f098c | wannier_audit.py | _keep (no action) |
| `notebook_figs` | dir | 16.12 MB | no | — | — | docs/notebooks/ (keep) |
| `outputs` | dir | 312.15 MB | no | — | cli.py, cache.py, van_vleck.py, soc_scan.py | _keep (runtime products; per-run dirs; .gitignore) |
| `pip-build-tracker-g9v5c8es` | dir | 0.00 MB | no | — | — | _delete_candidate (stale pip temp) |
| `pip-ephem-wheel-cache-tfu62sf6` | dir | 0.00 MB | no | — | — | _delete_candidate (stale pip temp) |
| `pip-install-nh1fju5q` | dir | 0.00 MB | no | — | — | _delete_candidate (stale pip temp) |
| `pip-unpack-oxdsh6xn` | dir | 0.00 MB | no | — | — | _delete_candidate (stale pip temp) |
| `plot_mat_b_verdict.py` | file | 0.00 MB | no | fcee91566919db09 | — | _keep (no action) |
| `pyproject.toml` | file | 0.00 MB | yes | 242d0b9a09727c20 | DEVELOPER_GUIDE.md, README.md, README.md, DIRECTORY.md | _keep (no action) |
| `requirements.txt` | file | 0.00 MB | yes | fc427f96792059ce | DIRECTORY.md | _keep (no action) |
| `scan_all_gaps.py` | file | 0.00 MB | no | 739020a8701d6eed | — | _keep (no action) |
| `test_github_structure.py` | file | 0.01 MB | no | 18d338af0d8c0521 | — | archive/one-off (not in pytest discovery? check naming: test_ prefix at root IS collected by pytest!) |
| `test_github_structure_windows.py` | file | 0.01 MB | no | ba0f8b6a0092216a | — | archive/one-off (root test_ file is collected by pytest) |
| `tests` | dir | 0.37 MB | yes | — | spin_operator.py, wannier.py, _decomp_utils.py, tolerances.py | _keep (no action) |
| `thirdparty` | dir | 5.25 MB | no | — | cli.py, test_fallback_centres.py, CODE_HYGIENE_AUDIT_2026-10-28.md, DEVELOPER_GUIDE.md | _keep (no action) |
| `tmp` | dir | 5.05 MB | no | — | cache.py, parallel.py, test_cache.py, test_cache_key.py | archive/tmp (historical one-off scripts; keep as provenance, not a package entry point) |
| `tmpt_ai8jqf` | dir | 0.00 MB | no | — | — | _keep (no action) |
| `tools` | dir | 0.13 MB | no | — | cli.py, wannier_audit.py, __init__.py, test_debt_monitor.py | _keep (no action) |
| `wannier90-test` | dir | 353.21 MB | no | — | CODE_HYGIENE_AUDIT_2026-10-28.md | archive/upstream (1.5 GB external repo clone; not part of the package; move outside repo or keep ignored) |
| `mat_b_cache_hr.py` | file | 0.00 MB | no | 141e3762e254bdb1 | — | _keep (no action) |
| `mat_b_fine.py` | file | 0.00 MB | no | 47aaf48c17873c56 | — | _keep (no action) |
| `mat_b_hotspot.py` | file | 0.00 MB | no | b141d32fa8d1d960 | — | _keep (no action) |
| `mat_b_hr.npz` | file | 12.92 MB | no | d834212ebd375775 | — | archive/data (historical cache, superseded by outputs/MAT_B/_cache/mat_b_hr_v2.npz) |
| `mat_b_verdict.npz` | file | 0.00 MB | no | 94725e1054c06ede | mat_b.json | archive/data (historical result computed with pre-2026-12-24 formulas) |

## Notes

- `outputs/` contains historical results and the new per-run folders created on 2026-12-24; it is git-ignored and stays in place.
- `wannier90-test/` (1.5 GB) is an upstream clone and not referenced by the package; candidate for moving outside the workspace in a later, separately approved cleanup.
- Root `test_github_structure*.py` match pytest discovery (`test_*.py`) and are NOT part of the package test suite: moving them under `tools/` would prevent accidental collection.
- New root scripts (`floquet_mat_b.py`, `mat_b_fine.py`, `mat_b_hotspot.py`, `plot_mat_b_verdict.py`, `floquet_mat_d.py`, `scan_all_gaps.py`, `mat_b_cache_hr.py`) are kept as thin config-driven drivers over the package API (no duplicated physics).
- No file listed above was modified or moved by this dry-run.
