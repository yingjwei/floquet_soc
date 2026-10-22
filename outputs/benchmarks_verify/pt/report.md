# Benchmark 7: fcc Pt (spinor SOC, chk+eig input)

Summary: **PASS**=9, **FAIL**=0, **WARN**=1, **BLOCKED**=0, **SKIP**=0

| check | status | detail |
|---|---|---|
| `pt_model_source` | **PASS** | num_wann=18, num_bands=24, kpoints=64, mp_grid=[4, 4, 4]; source=wannier90.chk+eig Fourier interpolation (+win metadata); no hr.dat |
| `pt_hr_reconstruction` | **WARN** | no wannier90_hr.dat in the public dataset: H(R) rebuilt from chk+eig; exact on the 4x4x4 DFT mesh, Fourier interpolation between mesh points (see band comparison) |
| `checkpoint_transformation` | **PASS** | U unitarity 1.35e-13, v isometry 1.35e-13, lattice error 9.10e-18 |
| `checkpoint_hamiltonian_consistency` | **PASS** | max|H_W-H_hr| = 2.19e-14 eV (tol 0.001 eV over 64 k) |
| `spin_wannier_hermiticity` | **PASS** | max|S-S^dag| = 0.00e+00 |
| `spin_wannier_interpolation` | **PASS** | max|S(k_mesh)-S_W(k_mesh)| = 1.29e-14 |
| `pt_spn_quality` | **PASS** | input .spn (QE pw2wannier90): eig range [-1.0000,+1.0000], sum-rule [0.333,3.000] (Pauli bound 1, sum 3) |
| `pt_spin_texture_finite` | **PASS** | 81 k-points x 18 bands; figure band 9 |
| `pt_band_polarization_bound` | **PASS** | max per-band |<sigma>| = 1.000 (Pauli bound 1) |
| `pt_band_interpolation_vs_wannier90` | **PASS** | nearest-reference deviation over 593 path points: median 33.7 meV, max 773.8 meV (hr-less Fourier interpolation limitation, documented) |
