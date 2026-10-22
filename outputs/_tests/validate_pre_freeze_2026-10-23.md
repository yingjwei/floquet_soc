# validate: PbNV

Summary: **PASS**=12, **FAIL**=0, **WARN**=2, **BLOCKED**=2, **SKIP**=0

| check | status | detail |
|---|---|---|
| `model_parse` | **PASS** | kind=wannier90, num_wann=156 |
| `win_metadata` | **PASS** | num_wann=156, num_bands=192, spinors=True, kpoints=36, mp_grid=[6, 6, 1] |
| `H_R_hermiticity` | **PASS** | max|H(-R)-H(R)^dag| = 0.00e+00 (tol 1e-10) |
| `Hk_hermiticity` | **PASS** | max|H(k)-H(k)^dag| = 1.24e-14 (tol 1e-10) |
| `ndegen_consistency` | **PASS** | ndegen in [1,4], mismatched R/-R pairs: 0 |
| `wannier_centres` | **PASS** | tau source = wannier90_centres.xyz |
| `static_gap` | **PASS** | indirect gap on chosen k-path = 1.487057 eV (num_electrons=112) |
| `spn_format` | **PASS** | wannier90.spn: VASP binary, header='Created from WAVECAR at 2026-01-29T23:23:09.791451', num_bands=192, num_kpts=36 |
| `spn_hermiticity` | **PASS** | max|S-S^dag| = 0.00e+00 |
| `spn_real_diagonal` | **PASS** | max|Im diag| = 0.00e+00 |
| `spn_pauli_eigenvalue_bound` | **WARN** | eigenvalues in [-1.632,+1.632]; Pauli bound [-1,1] -> violated: pseudo-wavefunction non-orthonormality (known vaspspn/PAW limitation); spin matrices are approximate |
| `spn_spin_sum_rule` | **WARN** | eig(sum_i S_i^2) in [0.541,7.962] (orthonormal basis expects 3); deviation quantifies the pseudo-wavefunction error |
| `spn_band_polarization_bound` | **PASS** | max per-band |<sigma>| = 1.000 |
| `spin_operator_wannier_basis` | **BLOCKED** | spn matrices are 192x192 in the WAVECAR band basis, but H(k) is 156x156 in the Wannier basis; rotation needs the Wannier transformation (wannier90.chk / .u.mat / .u_dis.mat). Missing files: wannier90.chk, wannier90.u.mat, wannier90.u_dis.mat, wannier90.amn, wannier90.mmn, wannier90.eig, wannier90.nnkp |
| `spin_texture_wannier` | **BLOCKED** | static/Floquet spin texture for this material cannot be computed gauge-consistently until the transformation files are provided; the framework refuses to guess band ordering |
| `drive_config` | **PASS** | drive parameters parsed |
