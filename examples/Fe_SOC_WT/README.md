# bcc Fe + SOC (real first-principles Wannier model)

Source: WannierTools official Fe example (same DFT+SOC dataset as Wannier90
tutorial 17): `a = 2.87 Ang`, 16 spinor Wannier functions, `NumOccupied = 8`,
`E_F = 9.1839 eV`. Fe is metallic; this example validates zero-field recovery,
light dressing and HR export/read-back, not an insulating gap or Chern number.

## Wannier centres (incomplete)

No original 16-WF `wannier90_centres.xyz`, `wannier90.wout` or matching
`wannier90.chk` is available locally (the `Fe.chk` found in legacy checkpoints
belongs to a different 28-WF dataset and was deliberately not used). Atomic
coordinates are not substituted for true Wannier centres. The model uses
Bravais R-vector geometry with explicit status tags:

`peierls_geometry = BRAVAIS_ONLY`,
`wannier_centres_status = MISSING`,
`physical_validation = LIMITED`.

`floquet-soc check` and `run` warn explicitly; full physical validation asks
the user to supply the original centres or a matching `wout`/`chk` file. HR
read-back PASS does not remove this geometry approximation.

## 0.4.8 measured results

- `check` / `run`: PASS; `hw = 20 eV`, `kA = 0.05 1/Ang`, `pmax = 3`,
  `m_sp = 4`, `n_step = 150`, `use_ws_distance = false` (explicit).
- G-H-N path minimum direct gap: static `2.3368 meV`, dressed `1.9321 meV`
  (unchanged from 0.4.7 on the frozen core).
- Zero-field recovery: `0.0 eV`; static Hermiticity `8.91e-15 eV`.
- Independent HR read-back: `PASS`, matrix `2.185e-13 eV`, spectrum
  `1.279e-13 eV`, Hermiticity `6.515e-14 eV`.
- External WannierTools 2.7.1 Gamma-point 16-band comparison (0.4.6, relevant
  core unchanged): max |dE| `4.96e-10 eV`.
- Export resource estimate: 680.86 MB disk, 1773.14 MB peak array memory,
  0 strictly zero R blocks, R/-R paired, `decimals = 15`, `ndegen = 1`.

Large data files are intentionally distributed in
`floquet_soc_v0.4.8_test_systems.zip` rather than the source tree:
`data/wannier90_hr.dat` (17.5 MB) and the generated dressed
`results/wannier90_hr.dat` (680.86 MB, regenerable by `run`).
`results/bands_comparison.png` is the single representative figure (Arial,
600 dpi, black static, dark-red dressed).
