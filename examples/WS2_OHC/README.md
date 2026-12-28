# Monolayer WS2 (WannierTools official OHC example, 22 spinor WFs)

Source: WannierTools `examples/OHC/WS2` (22 spinor WFs, `NumOccupied = 14`,
`E_F = -1.0165 eV`; `wannier90.win` reconstructed from the official `wt.in`
lattice and projections W:d / S:p).

## Wannier centres (incomplete)

No original `wannier90_centres.xyz`, `wannier90.wout` or `wannier90.chk` for
this 22-WF dataset is available locally. Atomic coordinates must **not** be
substituted for true Wannier centres. The model therefore uses Bravais R-vector
geometry with explicit status tags:

`peierls_geometry = BRAVAIS_ONLY`,
`wannier_centres_status = MISSING`,
`physical_validation = LIMITED`.

`floquet-soc check` and `run` warn explicitly, and full physical-validation
(`calc_mode = rigorous`) asks the user to supply the original centres or a
`wout`/`chk` file. HR read-back PASS does not remove this geometry limitation.

## 0.4.8 measured results

`calc = bands export_dressed`, `hw = 20.0 eV`, `kA = 0.05 1/Ang`, `sign = 1`,
`pmax = 3`, `m_sp = 8`, `n_step = 150`, `use_ws_distance = false` (explicit).

- Zero-field recovery: max |dH| = 0.0 eV against `model.Hk(k)`.
- Static minimum direct gap along the path: `1.5497776727 eV`; dressed:
  `1.5437988818 eV`.
- HR export/read-back: `PASS`, matrix `4.530e-14 eV`, spectrum `3.997e-14 eV`,
  Hermiticity `9.327e-15 eV`; exported HR size ≈ 75.318 MB (not packaged).
- Harmonic truncation on 5 representative k points vs `pmax = 6`:
  `pmax = 2: 7.50e-9 eV`, `3: 8.86e-11 eV`, `4: 2.46e-13 eV`, `5: 2.66e-15 eV`.
- `truncation_status = FAIL`, `physics_status = NOT_VALIDATED`.

The large `wannier90_hr.dat` input is supplied in
`floquet_soc_v0.4.8_test_systems.zip`. `results/bands_comparison.png` is the
single representative figure (Arial, 600 dpi, black static, dark-red dressed).
