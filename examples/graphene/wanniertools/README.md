# Independent WannierTools verification

This directory is **not** part of the Floquet-SOC package. It documents an
independent third-party check of the exported light-dressed Hamiltonian with
[WannierTools](https://www.wanniertools.com/). The program never generates
`wt.in`, does not link or bundle WannierTools, and has no Chern-number, Wilson
loop or edge-state features.

WannierTools used here: banner version `2.7.1`, `develop` branch `d4b0260`
(2019-09-05), compiled from `wannier_tools-master.zip` with GNU Fortran 16.2.0
(MSYS2 UCRT64, `-O2`, OpenBLAS/LAPACK) into `wt.x`. The raw WannierTools
outputs were produced with Floquet-SOC 0.4.2 and are kept unchanged. In the
Floquet-SOC 0.4.5 review, the public example `bands_effective.dat` was compared
again with the existing `bulkek.dat` (maximum `|dE| = 4.985e-10 eV`); the
WannierTools topology outputs (Wilson-loop Chern, Berry curvature, edge
states) were not recomputed in this review. `topology_summary.json` records the
original generation version and the review version separately.

## Inputs and raw outputs

All inputs read the Hamiltonian exported by Floquet-SOC directly through the
relative path `Hrfile = "../results/wannier90_hr.dat"` (no copy is kept).
`NumOccupied = 1`, `SOC = 0`, `E_FERMI = 0` in every input.

| Input | Purpose | Raw output kept |
| --- | --- | --- |
| `wt.in` | bulk bands along A-K-B (`Nk1 = 121` per segment) + Wilson-loop Chern number (`Chern_3D_calc = T`) | `bulkek.dat`, `wanniercenter3D_Chern.dat` |
| `wt_slab.in` | 200-cell slab/ribbon bands for edge states | `slabek.dat` |
| `wt_berry.in` | Berry curvature on the full Brillouin zone, `801 x 801` | included in `berry_curvature.npz` |
| `wt_berry_kpatch.in` | Berry curvature on a `201 x 201` cartesian patch around K | included in `berry_curvature.npz` |

`berry_curvature.npz` stores the WannierTools values as `float32` arrays:
`kx_full`, `ky_full`, `omega_z_full` (full BZ, shape `801 x 801`) and
`kx_patch`, `ky_patch`, `omega_z_patch` (K patch, shape `201 x 201`); `kx`,
`ky` are in `1/A` and the Berry curvature `Omega_z` is in `A^2`. The file was
created from the raw WannierTools `Berrycurvature.dat` outputs (18 columns;
the occupied-band `Omega_z` is column 9).

`Berrycurvature.dat` is written by WannierTools with 18 columns; the
occupied-band total in column 9 is the `zz`-component returned by
`Berry_curvature_singlek_numoccupied_total`:

```
Omega_z(k) = 2 Im sum_{m occupied, n empty}
             v_x(n,m) v_y(m,n) / (E_m - E_n)^2        [Angstrom^2]
```

i.e. the Kubo formula with velocities
`v = dH(k)/dk` in the eigenbasis of `H(k)`, summed over occupied-to-empty
pairs. The full-BZ integral reported below uses the positive orientation
`C_Berry = (1 / 2 pi) integral_BZ Omega_z(k) dk_x dk_y = mean(Omega_z) *
A_BZ / (2 pi)`. With this convention the `sign = +1` data give `+0.99695`.

`wanniercenter3D_Chern.dat` is the Wannier-centre data of the six Wilson-loop
planes (`Chern_3D_calc` in `wannier_tools/src/wanniercenter.f90`): planes are
`k1=0, k1=0.5, k2=0, k2=0.5, k3=0, k3=0.5`. `get_chern_number_from_wcc`
first sums the occupied WCC modulo 1 on each k-point of the loop and then adds
the wrapped differences along the loop:

```
w_sum(k) = (sum_occ wcc_occ(k)) mod 1
C_Wilson = sum_k wrap( w_sum(k_{i+1}) - w_sum(k_i) )   # wrap into [-0.5, 0.5)
```

For the 2D model only the `k3=0` and `k3=0.5` planes are closed and both give
the same integer. `C_Wilson` has the opposite sign to `C_Berry` here: the two
numbers are the same topological invariant obtained with opposite loop /
curvature orientation conventions (`C_Wilson = -sign(C_Berry) * |C|` in this
data set). Both definitions are internally consistent and both flip sign when
the light helicity is reversed (`sign = -1`), which is the physical check.

`wanniercenter3D_Chern_reverse_helicity.dat` is the same raw output for the
opposite light helicity (`sign = -1`), produced by rerunning the example input
with `sign = -1` into a scratch directory and running the same `wt.in` on that
exported Hamiltonian (the extra HR file is not duplicated here).

## Reproducing the WannierTools runs

The inputs contain `Hrfile = "../results/wannier90_hr.dat"`, so the scratch
tree must keep `results/` and `wanniertools/` as siblings. WannierTools always
reads the file named `wt.in` from the current directory and writes its outputs
next to it. From the repository root, copy both directories into the scratch
location, verify that the HR file really exists at the resolved path, then
back up `wt.in` before selecting another input:

```bash
rm -rf /tmp/wt_check
mkdir -p /tmp/wt_check
cp -r examples/graphene/results       /tmp/wt_check/results
cp -r examples/graphene/wanniertools  /tmp/wt_check/wanniertools
test -f /tmp/wt_check/results/wannier90_hr.dat || {
  echo "missing /tmp/wt_check/results/wannier90_hr.dat"; exit 1; }
cd /tmp/wt_check/wanniertools
ls -l ../results/wannier90_hr.dat          # must be listed
cp wt.in wt.in.original                    # never lose the shipped input
cp wt_slab.in wt.in && wt.x                # slab edge states
# similarly: cp wt_berry.in wt.in && wt.x ; cp wt.in.original wt.in
```

When the package is already installed and the public example was unpacked
somewhere else, use that example root in place of `examples/graphene`; the
relative layout (`<example>/results` and `<example>/wanniertools`) is what
matters. The `<example>/results` directory is created by running the public
example (`floquet-soc run floquet.in` in the example root).

The runs are fast (seconds for bands, Chern and the slab; about a minute for
the `801 x 801` Berry curvature). WannierTools writes many auxiliary files
(`POSCAR-*`, `*.gnu`, `Orbitalmagnetization.dat`, the large text
`Berrycurvature.dat`); those were deliberately removed and only the raw data
listed above are kept.

## Figures

```bash
python plot_wt_results.py
```

regenerates the three independent single-panel PNGs with the same style
defaults as the main package (`floquet_soc.plot_style` / `PlotConfig`: Arial,
3.5 x 3.5 inch, 600 dpi, inward ticks, no title, PNG only):

- `bands.png` - Floquet-SOC light-dressed bands (red) with WannierTools bulk
  eigenvalues (black open circles) along A-K-B;
- `berry_curvature.png` - `Omega_z(kx, ky)` on the K patch;
- `edge_states.png` - slab eigenvalues of the 200-cell slab around `E_F`;
  bulk-like states are drawn as thin black lines while surface-localized
  states are coloured by their `BS` (bottom surface, red) and `TS` (top
  surface, blue) weights from columns 3-4 of `slabek.dat`.

## Results

| Check | Result |
| --- | --- |
| WT vs Floquet-SOC bands, 241 k-points on A-K-B | max abs difference `5.0e-10 eV` (text-output precision) |
| Wilson-loop Chern, `sign = +1` | `k3=0`: `-1`; `k3=0.5`: `-1`; other planes `0` |
| Wilson-loop Chern, `sign = -1` | `k3=0`: `+1`; `k3=0.5`: `+1` |
| Berry-curvature integral over the full BZ (`801 x 801`), `sign = +1` | `+0.99695` (in units of `2 pi`) |
| Berry-curvature integral over the full BZ (`801 x 801`), `sign = -1` | `-0.99695` |
| Berry curvature at K (patch) | `Omega_z = 2.737e4 A^2` |
| edge states of the 200-cell slab | 78 states at 39 k-points inside the 48.79 meV gap, `E = -23.6 ... +23.6 meV`, surface weight 0.09-1.0 |
| edge-branch crossing | `k = 1.2773 1/A`, `E = 0`; one state on each surface |

The full-BZ Berry-curvature integral converges slowly because `Omega_z` is a
sharp peak at K (height `2.737e4 A^2`, width about `4.5e-3 1/A`): a `601 x 601`
grid undersamples it, `801 x 801` gives `0.997`. The integer Chern number is
therefore taken from the Wilson-loop output (`-1`), while the Berry-curvature
map and integral are reported as a cross-check with the same magnitude and
helicity dependence. WannierTools' Wilson-loop `Chern_3D_calc` and its
Berry-curvature output differ by an overall sign convention; both flip sign
when the circular-polarization handedness is reversed (`sign = -1`).

`topology_summary.json` collects all numbers and file provenance in machine-
readable form.
