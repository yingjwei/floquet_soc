# 1T'-MoS2 (WannierTools official DFT+SOC example, 48 spinor WFs)

Source: WannierTools `examples/MoS2-1Tp` (GGA+SOC, Mo:s,d / S:p projections;
`NumOccupied = 28`, `E_F = -3.60 eV`).

## Wannier centres (complete)

The 48 true Wannier centres were recovered from the `Final State` block of the
original `wannier90.wout` shipped with this dataset and are stored in
`data/wannier90_centres.xyz`; `data/wannier90.wout` is retained for provenance.
`peierls_geometry = WANNIER_CENTRES`, `wannier_centres_status = AVAILABLE`.

## 0.4.8 measured results

`calc = bands export_dressed`, `hw = 20.0 eV`, `kA = 0.05 1/Ang`, `sign = 1`,
`pmax = 3`, `m_sp = 8`, `n_step = 150`, `use_ws_distance = false` (explicit).

- Zero-field recovery: max |dH| = 0.0 eV against `model.Hk(k)`.
- Static minimum direct gap along the path: `0.0894348579 eV`; dressed:
  `0.0886661086 eV`.
- HR export/read-back: `PASS`, matrix `1.821e-14 eV`, spectrum `2.398e-14 eV`,
  Hermiticity `2.921e-15 eV`; exported HR size ≈ 24.878 MB (not packaged).
- Harmonic truncation on 5 representative k points vs `pmax = 6`:
  `pmax = 2: 1.27e-8 eV`, `3: 1.64e-10 eV`, `4: 1.12e-12 eV`, `5: 6.22e-15 eV`.
- `truncation_status = UNVERIFIED`, `physics_status = NOT_VALIDATED`;
  HR format agreement is not converted into a physical-validity PASS.

`results/bands_comparison.png` is the single representative figure (Arial,
600 dpi, black static, dark-red dressed). The large `wannier90_hr.dat` input is
supplied in `floquet_soc_v0.4.8_test_systems.zip`, not in the source tree.
