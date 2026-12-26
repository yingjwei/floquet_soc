# Real SOC Wannier model validation dataset (MoS2-1Tp)

This case validates the public workflow on a real spinor Wannier Hamiltonian:
48 spinor Wannier functions, 144 DFT bands, 45 real-space vectors with
`ndegen` values 1, 2 and 4, and 28 occupied bands.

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
sha256sum wannier90.win wannier90_hr.dat
```

Expected SHA-256 checksums and all independent reference values are recorded
in `reference.json`.  After downloading, run:

```bash
floquet-soc run tests/cases/soc_material/floquet.in --outdir runs
pytest tests/test_case_soc_material.py
```

If the files are absent, the external-data test is skipped with an explicit
reason; all other tests in the public suite are self-contained.
