# MoS2-1Tp — third-party validation data

Source: WannierTools examples (directory `examples/MoS2-1Tp`), used here as a
public spinor Wannier dataset for read-back and export validation.

System: 1T'-MoS2 monolayer (distorted octahedral 1x1 cell, 2 f.u.), 48 spinor
Wannier functions (Mo s+d, S p, `spinors = .true.`), 144 DFT bands, mp_grid
8x4x1.  The dataset is shipped with 28 occupied spinor bands and a reference
Fermi level of -3.60 eV.  The static Wannier Hamiltonian gives a 0.0503 eV gap
between bands 28 and 29 at -3.611 / -3.561 eV, reproducing that reference
level without tuning — an independent check of the `wannier90_hr.dat`
reader.

## Files

| File | Description |
|---|---|
| `wannier90.win` | Wannier90 input (projections, disentanglement windows) |
| `wannier90.wout` | Wannier90 output (final bands and convergence information) |
| `wannier90_hr.dat` | Tight-binding real-space Hamiltonian H(R) |
| `POSCAR` | Structure (note: the title line says `WSe2` while the species block is Mo 2 / S 4, a typo in the upstream example) |

## Known limitations

- The dataset ships **no** `wannier90.spn` / `.chk` / `.eig`, so spin
  observables in this framework fall back to the tau-based operator:
  `mean|S|` is not quantitative here; the quasienergy spectrum and bands are.
- The upstream repository does not ship an explicit licence; the data are
  included for interoperability validation, with original copyright held by
  the WannierTools authors.  Check the upstream licence terms before
  redistributing.
