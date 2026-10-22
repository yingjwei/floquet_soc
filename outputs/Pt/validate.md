# validate: Pt

Summary: **PASS**=24, **FAIL**=0, **WARN**=4, **BLOCKED**=0, **SKIP**=0

| check | status | detail |
|---|---|---|
| `model_parse` | **PASS** | kind=wannier90, num_wann=18 |
| `win_metadata` | **PASS** | num_wann=18, num_bands=24, spinors=True, kpoints=64, mp_grid=[4, 4, 4]; source=wannier90.chk+eig Fourier interpolation (+win metadata); no hr.dat |
| `H_R_hermiticity` | **PASS** | max|H(-R)-H(R)^dag| = 1.11e-16 (tol 1e-10) |
| `Hk_hermiticity` | **PASS** | max|H(k)-H(k)^dag| = 8.88e-15 (tol 1e-10) |
| `ndegen_consistency` | **PASS** | ndegen in [1,8], mismatched R/-R pairs: 0 |
| `wannier_centres` | **WARN** | tau source = wannier90.chk centres |
| `static_gap` | **WARN** | no gap on the chosen k-path (gap -2.6952 eV): metallic / semimetallic (num_electrons=10) |
| `spn_format` | **PASS** | Pt.spn: vasp-binary-spn, header='Created on 13May2022 at 15:23:23', num_bands=24, num_kpts=64 |
| `spn_hermiticity` | **PASS** | max|S-S^dag| = 0.00e+00 |
| `spn_real_diagonal` | **PASS** | max|Im diag| = 0.00e+00 |
| `spn_pauli_eigenvalue_bound` | **PASS** | eigenvalues in [-1.000,+1.000]; Pauli bound [-1,1] |
| `spn_spin_sum_rule` | **WARN** | eig(sum_i S_i^2) in [0.333,3.000] (3 for a spin-complete basis; <3 means spin weight outside the Wannier band window) |
| `spn_band_polarization_bound` | **PASS** | max per-band |<sigma>| = 1.000 |
| `spin_hermiticity` | **PASS** | max|S-S^dag| = 0.00e+00 (tolerance 1e-10) |
| `spin_real_diagonal` | **PASS** | max|Im diag| = 0.00e+00 (tolerance 1e-10) |
| `spin_eigenvalue_bound` | **PASS** | eigenvalues in [-1.000,+1.000], Pauli bound [-1,1] |
| `spin_diagonal_polarization_bound` | **PASS** | max |<sigma>_band| = 1.000 (Pauli bound 1) |
| `spin_wannier_hermiticity` | **PASS** | max|S-S^dag| = 0.00e+00 |
| `spin_wannier_trs` | **PASS** | max|sorted eig S(-k) + reverse sorted eig S(k)| = 0.0000 (0 expected for a TRS-preserving non-magnetic system; large values indicate mismatched runs or inaccurate spin matrices) |
| `spin_wannier_interpolation` | **PASS** | max|S(k_mesh)-S_W(k_mesh)| = 1.44e-15 |
| `spin_wannier_hermiticity_offgrid` | **PASS** | WS/ndegen interpolation: max|S(k)-S(k)^dag| off-grid = 6.66e-16 |
| `spin_wannier_eigenvalue_bound` | **PASS** | eig range [-1.000,+1.000] (Pauli bound [-1,1]) |
| `spin_wannier_sum_rule` | **WARN** | eig(sum_i S_i^2) in [2.918,3.000] (3 for a spin-complete basis; <3 means spin weight outside the Wannier window) |
| `checkpoint_hamiltonian_consistency` | **PASS** | max|H_W-H_hr| = 4.62e-14 eV (tol 0.001 eV over 64 k) |
| `checkpoint_transformation` | **PASS** | U unitarity 1.35e-13, v isometry 1.35e-13, lattice error 9.10e-18 |
| `spin_operator_wannier_basis` | **PASS** | chk rotation applied (Pt.chk); max|H_W-H_hr| = 4.62e-14 eV |
| `spin_texture_wannier` | **PASS** | gauge-consistent spin operators available; static spin texture can be computed (see `spin_static`) |
| `drive_config` | **PASS** | drive parameters parsed |
