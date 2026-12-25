# floquet_soc

**floquet_soc** is an open-source Python toolkit for Wannier-based Floquet and
spin-orbit-coupling calculations.  It reads standard Wannier90 output
(`wannier90.win`, `wannier90_hr.dat`, optional centres/chk/eig/spn/wsvec),
applies a periodic Peierls drive, and provides:

- static and light-dressed band structures,
- first-order high-frequency (van Vleck) and time-evolution Floquet solvers,
- a real-space light-dressed effective Wannier Hamiltonian (`effective_hr.dat`)
  in Wannier90 `_hr.dat` format,
- a WannierTools input generator (`wt.in`) with explicit readiness status,
- Chern numbers, Berry curvature, anomalous Hall and spin Hall conductivity,
- edge spectra, SOC decomposition, spin textures and optical response,
- a tiered validation workflow with machine-readable JSON reports,
- publication-style PNG plotting (600 dpi, white background, black axes).

The package is designed for Linux workstations and HPC clusters: one input
file, one command, deterministic outputs, no personal paths or bundled
material-specific data.

## Installation

Requires Python >= 3.10 and `numpy`, `scipy`, `matplotlib`.

```bash
git clone https://github.com/yingjwei/floquet_soc.git
cd floquet_soc
python -m pip install .
```

For development and tests:

```bash
python -m pip install -e ".[dev]"
pytest
```

To build a wheel and source distribution:

```bash
python -m build
```

See [docs/installation.md](docs/installation.md) for details, including HPC
notes and offline installation.

## Quick start

Generate the self-contained 2-band Chern insulator example (a Qi-Wu-Zhang
model written as Wannier90 files plus a `floquet.in` input file):

```bash
floquet-soc example --outdir my_example
floquet-soc run my_example/floquet.in --outdir runs
```

This runs `validate`, `bands`, `export_dressed` and `topology`.  Expected
output includes:

- `runs/haldane_qwz/topology/topology.json` with `C = -1.000000`,
- `runs/haldane_qwz/export_dressed/export/effective_hr.dat`,
- `runs/haldane_qwz/export_dressed/export/wt.in` (`file_status: READY`,
  `validation_status: NOT_VALIDATED`),
- convergence report with `overall.status = PASS`,
- PNG figures for bands, Berry curvature and conductivity curves.

Plot any exported band file with:

```bash
floquet-soc plot runs/haldane_qwz/bands/bands_effective.dat
```

For a new material, create a template and edit it:

```bash
floquet-soc init --outdir my_calculation
$EDITOR my_calculation/floquet.in
floquet-soc run my_calculation/floquet.in --outdir runs
```

The complete input-file reference is in
[docs/input_reference.md](docs/input_reference.md).

## Workflow overview

| Step | Input keyword / CLI | What it produces |
| --- | --- | --- |
| Input check | `calc = validate` | `validation.json`, `validation.md` |
| Static and light-dressed bands | `calc = bands` | `bands_static.dat`, `bands_effective.dat`, PNG, `bands.npz` |
| Light-dressed Wannier Hamiltonian | `calc = export_dressed` | `effective_hr.dat`, `harmonics.npz`, `wt.in`, read-back validation, convergence report |
| Topology | `calc = topology` | Chern number, Berry curvature, AHC/SHC curves, `topology.npz`, PNG |
| Edge spectrum | `calc = edge` | ribbon bands and bulk-boundary check |
| Phase diagram scan | `calc = scan_topology` | Chern number and gap on a drive-parameter grid |
| Nonlinear optics | `calc = mnosp` | shift / injection current, SHG, spin torque spectra |

Each calculation writes into `runs/<name>/<calc>/` and never overwrites a
non-empty output directory unless `--overwrite` is given.

## Conventions

- Fourier transform: `H(k) = sum_R H(R) exp(2 pi i k.R)`; the drive enters
  through the Peierls phase `exp(i A(t).d)` with
  `d = R_cart + tau_j - tau_i`.
- Time-periodic Hamiltonian: `H(t) = sum_p H_p exp(i p omega t)`.
- First-order high-frequency expansion:
  `H_eff = H_0 + sum_{q>0} [H_q, H_{-q}] / (q hbar omega)`.
- Chern number: `C = (1/2 pi) sum_plaquette angle(product of link overlaps)`.
- Energies are in eV, lengths in Angstrom, time in femtoseconds (hbar = 1 in
  the phase factors).

These conventions are derived in [docs/theory.md](docs/theory.md).

## Documentation

- [docs/installation.md](docs/installation.md)
- [docs/quickstart.md](docs/quickstart.md)
- [docs/input_reference.md](docs/input_reference.md)
- [docs/theory.md](docs/theory.md)
- [docs/validation.md](docs/validation.md)
- [docs/limitations.md](docs/limitations.md)

## Testing

```bash
pytest
```

The core test suite is self-contained and must not be skipped.  Tests that
require external Wannier90 datasets are marked `external_data` and are skipped
automatically when those datasets are absent (see
[docs/limitations.md](docs/limitations.md)).

## License and citation

MIT License (see `LICENSE`).  If you use this software in academic work,
please cite it using `CITATION.cff`.
