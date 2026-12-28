# Monolayer MoS2 (three-orbital + SOC, six-band model)

Tight-binding parameters from Liu et al., arXiv:1305.6089, Table II (GGA
nearest-neighbour hopping, SOC 0.073 eV). Each spin block contains dz2, dxy and
dx2-y2; all six true Wannier centres sit at the metal site and are supplied in
`wannier90_centres.xyz`.

Run from this directory:

    floquet-soc check floquet.in
    floquet-soc run floquet.in --outdir results

`calc = bands export_dressed` performs zero-field recovery, static and
light-dressed bands, HR export and independent matrix/eigenvalue read-back.
`reference.csv` holds the 0.4.5 independently computed gaps and valence
splittings; the 0.4.8 run reproduces them to <= 5e-10 eV and reproduces the
1600-step period-evolution gaps to <= 4.2e-10 eV. Valleys K and Kp exchange
under reversal of the light helicity. `results/bands_comparison.png` is the
single representative figure (Arial, 600 dpi, black static, dark-red dressed).
