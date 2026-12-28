# Floquet-SOC

Floquet-SOC generates light-dressed effective Wannier Hamiltonians from
Wannier90 tight-binding models with spin-orbit coupling. It reads a standard
Wannier90 model, applies a periodic Peierls drive, and computes static and
light-dressed bands, band gaps, first-order van Vleck effective Hamiltonians,
and a standard `wannier90_hr.dat` export with independent read-back validation.

The package is designed for Linux workstations and HPC clusters: one
`floquet.in` file, one command, deterministic outputs, single-panel PNG-only
figures, no topology classification and no calls to external codes.

## Installation

Requires Python >= 3.10, `numpy`, `scipy` and `matplotlib`.

```bash
python -m pip install .
floquet-soc --version
```

Conda environments, user installs, offline wheelhouse installs, BLAS thread
settings and PBS/Slurm job examples are documented in
[docs/installation.md](docs/installation.md).

## Quick start

```bash
floquet-soc example --outdir my_example
```

This generates a self-contained two-band Wannier90 model and runs the full
calculation into `my_example/results/`.

For your own material, copy the Wannier90 files into a directory, then:

```bash
cd my_calculation
floquet-soc init            # writes a minimal floquet.in
# edit num_occupied and fermi_ev in floquet.in
floquet-soc check           # fast input and model check
floquet-soc run             # full calculation -> ./results/
floquet-soc plot results/ --emin -0.5 --emax 0.5   # replot only
```

`floquet-soc` with no arguments is equivalent to `floquet-soc run`.
`floquet-soc --help` lists the recommended commands and the advanced commands
kept for JSON configurations and spin/optical observables.

## Input file (`floquet.in`)

```ini
calc = bands export_dressed
name = material
seedname = wannier90
root = .
num_occupied = REQUIRED
fermi_ev = REQUIRED
polarization = circular
hw = 3.0 eV
kA = 0.05 1/Ang
sign = 1
kpath = G 0 0 0 ; X 0.5 0 0 ; S 0.5 0.5 0 ; Y 0 0.5 0 ; G 0 0 0
nk_seg = 40
plot_emin = -1.0 eV
plot_emax = 1.0 eV
output_level = standard
```

- `seedname` auto-detects `seedname.win`, `seedname_hr.dat`,
  `seedname_centres.xyz`, `seedname_wsvec.dat`, `seedname.chk`, `seedname.eig`
  and `seedname.wout`; explicit file keywords override auto-detection.
- `num_occupied` is the number of occupied spinor bands in the Wannier model.
  `num_electrons` remains as a compatibility alias; no spin-degeneracy factor
  is applied to spinor models.
- Choose one field-amplitude variable: `kA` (Å⁻¹), `gamma` (dimensionless,
  `gamma = kA * a_ref`) or `E0` (V/nm, single-axis peak
  `E0 = 10 * hw * kA`). Simultaneous values are checked for consistency.
- Physical quantities carry explicit categories: energies accept `eV`/`meV`,
  `kA` accepts `1/Ang`, `gamma` is dimensionless, and `phi`/`phi_deg`
  distinguish radians from degrees. Wrong units, duplicate keywords and
  missing values are rejected with file, line and a format example.

The complete keyword reference, field-scan syntax, units and plotting options
are in [docs/input.md](docs/input.md).

## Outputs

With `output_level = standard` (default), `floquet-soc run` writes:

| File | Content |
| --- | --- |
| `wannier90_hr.dat` | light-dressed effective Hamiltonian (Wannier90 format) |
| `result.json` | lattice, Wannier centres, orbital order, occupancy, drive, solver settings, export read-back validation and physics validity status |
| `bands_comparison.png` | static and light-dressed bands overlaid in one axes (shared energy reference) |
| `bands_static.dat`, `bands_effective.dat`, `bands_data.npz` | self-describing data for independent replot |
| `gap_report.csv` | minimum direct gap, indirect gap, VBM/CBM positions |
| `run.log` | progress, timing and cache status |

Depending on `plot_mode` the run writes one of `bands_static.png`,
`bands_dressed.png`, `bands_comparison.png`, `bands_zoom.png`,
`bands_field_compare.png`, `gap_vs_field.png` or `gap_map.png` (multi-parameter
maps use physical names such as `gap_map_circular_plus.png`,
`gap_map_circular_minus.png`, `gap_map_linear.png`);
`floquet-soc plot results --mode static|effective|overlay|zoom` adds the other
band views without recomputing the physics. All figures are independent
single-panel images drawn with one shared style (Arial, 3.5 x 3.5 inch,
600 dpi, white background, inward ticks, static bands black, light-dressed
bands `#C62828`, titles and grids off); there are no panel letters, numeric
file prefixes or stitched multi-panel images.

`minimal` keeps only `wannier90_hr.dat`, the requested figure, `result.json`
and `run.log` (all essential metadata remains in `result.json`); `debug`
additionally keeps `harmonics.npz`, `effective_hr.npz`, convergence records and
extra figure modes. Existing result directories are never overwritten without
`overwrite = true`. See [docs/output.md](docs/output.md).

## Public examples and case studies

- `examples/graphene/` is a complete, runnable case: a two-band graphene
  Wannier90 model under circularly polarized light (`hw = 20 eV`,
  `gamma = 0.3`, `num_occupied = 1`), the published high-frequency Chern-
  insulator model of Oka and Aoki, Phys. Rev. B **79**, 081406 (2009). It
  contains a fully commented `floquet.in`, the Wannier90 input files, the
  results of the reference run (`bands_static.png`, `bands_dressed.png`,
  `bands_comparison.png`, `gap_report.csv`, `result.json`, exported HR) and an
  independent third-party verification with WannierTools in
  `examples/graphene/wanniertools/` (band comparison, Wilson-loop Chern number,
  Berry curvature, edge states, raw outputs and figures).
- `examples/Fe_SOC_WT/` — real first-principles bcc Fe + SOC (16 spinor WFs,
  WannierTools/Wannier90 tutorial 17 data): `floquet.in`, `wannier90.win`,
  comparison figure, band data, `gap_report.csv`, `result.json` and logs.
  Verified against independently compiled WannierTools.
- `examples/BiSb_PR109_2024/` — real DFT+SOC Wannier model from Phys. Rev. B
  **109**, 125101 (2024): main run plus `precision_check/` and `exact_check/`
  inputs, outputs and figures. With the v0.4.7 pmax/m_sp decoupling, HR export
  read-back now **PASSES** (`3.91e-14 eV` matrix, `3.29e-14 eV` spectral,
  wsvec on; also PASSES with wsvec off); the high-frequency approximation still
  FAILS at the reported strong drive (`A_F = 0.5 1/Ang`, `hw = 8 eV`), so the
  physics validity remains honestly `NOT_VALIDATED`; see the directory README.
- `examples/MoS2_1Tp/` and `examples/WS2_OHC/` — classic 1T'-MoS2 and monolayer
  WS2 Wannier90 DFT+SOC models from the official WannierTools examples, with
  fully commented Chinese inputs, `calc = bands export_dressed`, comparison
  figures and measured HR read-back results. MoS2_1Tp uses 48 true Wannier
  centres recovered from the original `wannier90.wout`; WS2_OHC has no
  original centres available and is explicitly marked
  `peierls_geometry = BRAVAIS_ONLY`, `wannier_centres_status = MISSING`,
  `physical_validation = LIMITED`.
- `examples/MoS2/`, `examples/WS2/` — three-orbital + SOC six-band tight-binding
  semiconductor models with true Wannier centres, `reference.csv` and freshly
  executed dressed HR export/read-back.
- `examples/exchange_rashba/` — four-band magnetic topological model with true
  A/B sublattice centres and an independent WannierTools directory
  (`wanniertools/`: Wilson-loop Chern numbers for static, dressed,
  helicity-reversed and magnetization-reversed Hamiltonians, slab edge states,
  numerical summary and a single PNG). WannierTools is an external tool and is
  not called by Floquet-SOC.
- `examples/scenarios/` — two directly runnable regression cases on the small
  graphene model: `field_scan_dedup/` (physical-drive deduplication, 12 unique
  drives and plots) and `status_csv/` (CSV/JSON exact-status consistency).

Large Wannier90 Hamiltonian data (`data/wannier90_hr.dat`,
`data/wannier90_wsvec.dat`) and exported HR results are deliberately excluded
from the repository and installation packages; each case README states which
files to restore from `floquet_soc_v0.4.8_test_systems.zip` (`systems/`) to
reproduce a run. The included figures, band data, CSVs, JSONs and logs are the
actual 0.4.8 reference outputs.

WannierTools is used there only as an external cross-check: it is not a
dependency, its source and binary are not part of the repository or
installation packages, Floquet-SOC never generates `wt.in`, and no Chern
number, Berry curvature, Wilson loop or edge-state calculation is implemented
in the package.

## Physics methods and scope

- Fourier convention: `H(k) = sum_R H(R)/ndegen(R) exp(2 pi i k.R)`.
- Peierls coupling: `H(k,t) = sum_R H(R) exp(i A(t).d) exp(2 pi i k.R)` with
  `A(t) = A0 [e1 cos(omega t) + e2 cos(omega t + phi)]` and, for circular
  polarization, `phi = sign * pi/2`.  Propagation is along `+k_hat` in the
  right-handed basis `e1 x e2 = k_hat`; viewed facing the incoming beam (along
  `-k_hat`), `sign = +1` rotates clockwise (right-handed) and `sign = -1`
  counterclockwise (left-handed).  Never swap `sign` or the Chern number merely
  to match a publication.
- First-order van Vleck effective Hamiltonian:
  `H_eff(k) = H_0(k) + sum_{p>0} [H_p(k), H_{-p}(k)] / (p hbar omega)`.
- `pmax`, `m_sp` and `n_step` are independent truncations: `pmax` alone controls
  the Peierls Fourier/Bessel harmonics in every first-order van Vleck path
  (bands, scans, HR export/read-back, convergence and diagnostics), `m_sp` is
  the Sambe photon-space cutoff, and `n_step` is the time-evolution grid.
  An explicit `pmax` is never overridden by `m_sp`.
- The exported `wannier90_hr.dat` is the static real-space `H_eff(R)` with
  `ndegen = 1`, verified by independent Fourier read-back against direct
  k-space `H_eff(k)`. It is not a folded quasienergy spectrum.
- The high-frequency expansion is an off-resonant approximation; validity and
  truncation diagnostics are reported separately from format validation.
  No Chern number, Berry curvature, Wilson loop or WannierTools input is
  produced. Derivations and limits are in [docs/theory.md](docs/theory.md).

## Testing and building

```bash
pytest
python -m build            # wheel + sdist in dist/
```

The test suite covers the physics regression references, input validation,
output contracts, field scans and cache behaviour, the single-figure plotting
style, the public example and the absence of any WannierTools integration.
The source distribution includes `examples/`; the wheel contains only the
`floquet_soc` package.

## Citation and license

MIT License (see `LICENSE`). Cite this software using `CITATION.cff`.
Repository: https://github.com/yingjwei/floquet_soc
