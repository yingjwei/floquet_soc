# exchange_rashba (four-band magnetic topological model)

Model form after Qiao et al., Phys. Rev. B 82, 161414 (2010) with custom
test parameters. Basis A-up, B-up, A-down, B-down; on-site exchange M sigma_z
(M = 0.3 eV); A-to-B hopping -2.7 I + 0.15i (sigma_x dy - sigma_y dx) eV.
True Wannier centres are supplied for the two sublattices A (0,0,0) and
B (0,1.42,0) Angstrom. With fixed magnetization the reference magnitude is
|C| = 2; flipping light helicity alone does not require a Chern sign flip,
while reversing both magnetization and helicity obeys time-reversal
correspondence.

Run from this directory:

    floquet-soc check floquet.in
    floquet-soc run floquet.in --outdir results

`calc = bands export_dressed` performs zero-field recovery, static and
light-dressed bands, HR export and independent read-back. `reference.csv`
holds the 0.4.5 computed gaps and splittings; the 0.4.8 run reproduces them
to <= 3.3e-10 eV and reproduces the 1600-step period-evolution gaps to
<= 4.3e-10 eV. `results/bands_comparison.png` is the single representative
figure (Arial, 600 dpi, black static, dark-red dressed). Independent
WannierTools Chern and edge-state results are recorded in `wanniertools/`.
