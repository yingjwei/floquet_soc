# Benchmark 7: WCCl (488 Wannier, chk-only input)

Summary: **PASS**=6, **FAIL**=0, **WARN**=2, **BLOCKED**=0, **SKIP**=0

| check | status | detail |
|---|---|---|
| `wccl_model_source` | **PASS** | num_wann=488, num_bands=512, kpoints=9, mp_grid=[np.int64(3), np.int64(3), np.int64(1)]; source=reconstructed from wannier90.chk (win file missing) |
| `checkpoint_transformation` | **PASS** | U unitarity 1.03e-13, v isometry 1.03e-13, lattice error 2.22e-16 |
| `checkpoint_hamiltonian_consistency` | **PASS** | max|H_W-H_hr| = 4.09e-06 eV (tol 0.001 eV over 9 k) |
| `spin_wannier_hermiticity` | **PASS** | max|S-S^dag| = 0.00e+00 |
| `spin_wannier_interpolation` | **PASS** | max|S(k_mesh)-S_W(k_mesh)| = 1.63e-12 |
| `wccl_spn_quality` | **WARN** | input .spn eig range [-1.431,+1.431], sum-rule [0.636,6.132]; the file is pseudo-wavefunction data -> spin texture is semi-quantitative |
| `wccl_spin_texture_finite` | **PASS** | 25 k-points x 488 bands, band 244 used in figure |
| `wccl_band_polarization_bound` | **WARN** | max per-band |<sigma>| = 1.226 (Pauli bound 1; deviation traces the pseudo-wavefunction .spn) |
