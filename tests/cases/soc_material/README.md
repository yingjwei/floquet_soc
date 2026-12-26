# Real SOC Wannier model validation dataset (MoS2-1Tp example)

This case exercises the public workflow on a real spinor Wannier Hamiltonian:
48 spinor Wannier functions, 144 DFT bands, 45 real-space vectors with
`ndegen` values 1, 2 and 4.

## Scope of this case

- The model uses the **atomic positions as an approximate Wannier-centre
  geometry** (no `wannier90_centres.xyz` / `wannier90_wsvec.dat` file is
  supplied).  The Peierls displacement `d_ij(R) = R_cart + tau_j - tau_i` is
  therefore approximate.
- The tests validate: reading the real spinor SOC Hamiltonian, numerical
  evaluation (Hermiticity, Fourier components, Floquet solvers) and
  `wannier90_hr.dat` export read-back.
- `num_electrons = 28` is a **band-selection input index** for this case; it
  is **not** evidence of the physical filling of a real material and must not
  be used as such.
- This case is **not** a physical validation of light-induced topological
  phases (the package computes no topology quantities).

## External data

The raw Wannier90 files are **not** included in this MIT-licensed repository.
They are part of the WannierTools example collection under GPL-3.0:

- Repository: https://github.com/quanshengwu/wannier_tools
- Directory: `examples/MoS2-1Tp`
- Fixed commit: `362171ce35450118828c6960a882e3a6d08c73f5`
- License: GPL-3.0 (upstream repository license)
- Citation: Q. Wu, S. Zhang, H.-F. Song, M. Troyer, A. A. Soluyanov,
  *WannierTools: An open-source software package for novel topological
  materials*, Comput. Phys. Commun. 224, 265 (2018).

Download only the two required files into this directory:

```bash
base=https://raw.githubusercontent.com/quanshengwu/wannier_tools/362171ce35450118828c6960a882e3a6d08c73f5/examples/MoS2-1Tp
curl -L "$base/wannier90.win"     -o wannier90.win
curl -L "$base/wannier90_hr.dat"  -o wannier90_hr.dat
```

After the files are present, the tests **automatically verify their SHA-256
digests** against `reference.json` (the same checksums are listed there for
manual verification).  A missing file causes the external-data tests to be
skipped with an explicit reason; a checksum mismatch fails the external-data
tests with the expected and computed digest.

```bash
floquet-soc run tests/cases/soc_material/floquet.in --outdir runs
pytest tests/test_case_soc_material.py
```

All other tests in the public suite are self-contained.
