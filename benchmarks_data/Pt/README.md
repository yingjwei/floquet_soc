# Pt benchmark data (Benchmark 7, stage D)

Source: Wannier90 tutorial repository
  https://github.com/wannier-developers/wannier-tutorials
  commit branch: master
  directory: 2022_05_Trieste/DAY2_WBERRI/advanced/spin_hall/data_Pt

Files: Pt.win, Pt.chk, Pt.eig, Pt.spn, Pt.wout, Pt.nnkp,
       Pt_band.dat, Pt_band.kpt, Pt_band.labelinfo.dat, scf.out

System: fcc Pt, non-collinear spinor Wannier functions (SOC, spin Hall
tutorial).  num_bands=24, num_wann=18, mp_grid=4x4x4 (64 k points).

Note: the tutorial data set does not contain wannier90_hr.dat, so the
framework reconstructs H(R) from the checkpoint + eigenvalues
(WannierModel.from_chk_eig).  On the 4x4x4 DFT mesh this is exact
(7e-10 eV); between mesh points it is a Fourier interpolation.  The
index-aligned deviation from Pt_band.dat is median 54 meV / max 1.14 eV; the
reference may have been produced with different Wannier settings, so the final
Benchmark 7 records this comparison as WARN (see outputs/benchmarks/pt/).

The data are redistributed here only for framework validation; see the
upstream repository for licensing.
