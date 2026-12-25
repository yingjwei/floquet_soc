# Contributing

Contributions are welcome: bug reports, documentation improvements, new
benchmarks and well-scoped features.

## Development setup

```bash
python -m pip install -e ".[dev]"
pytest
```

Python >= 3.10 is required.  Install optional build tools with
`python -m pip install build`.

## Guidelines

1. **Keep conventions single-sourced.**  The drive parameters live in
   `floquet_soc/drives/peierls.py` (`Drive`), the high-frequency kernel in
   `floquet_soc/solvers/vv.py`, the real-space convolution in
   `floquet_soc/solvers/effective_hr.py`, and the light-dressed export in
   `floquet_soc/workflows/dressed_export.py`.  New code must call these
   instead of duplicating formulas.
2. **Physics changes need regression tests.**  Add tests for signs,
   conventions, limits (zero field, high frequency) and invariant behavior
   (gauge, orbital reordering, integer translations).
3. **No external data in the core suite.**  Tests that need a dataset not
   shipped with the package must be marked `external_data` and skip cleanly
   when it is absent.  The core test suite must not require private files.
4. **No PDF/SVG output.**  Figures are PNG only, written via
   `floquet_soc.plotting` (`apply`, `save_png`) with the fixed publication
   style baseline.
5. **No personal paths or material-specific constants** in package code or
   docs.
6. **Status vocabulary.**  Reports use `PASS`, `WARN`, `FAIL`, `UNCONVERGED`,
   `BLOCKED`, `NEEDS_INPUT`, `NOT_VALIDATED`, `NOT_APPLICABLE`, `SKIP`.
   Distinguish "computed" from "validated".
7. **Update the removal of old code.**  Replace implementations directly
   rather than keeping dead branches or `.bak`/`_old` files; history is in
   git.
8. **Line endings.**  `.hr` files (and every text output read by Linux
   tools) must be written with LF endings so they work on Linux and Windows
   alike.

## Submitting changes

- Make small, focused commits with descriptive messages.
- Run `pytest` (and `ruff check floquet_soc tests` if available) before
  submitting.
- For a new feature, update `docs/` and `CHANGELOG.md`.

## Reporting issues

Please include:

- operating system and Python/numpy/scipy versions;
- the command line and a minimal input (an analytic model is ideal);
- the full traceback or the relevant JSON report entries;
- whether external data was involved.
