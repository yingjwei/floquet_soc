# floquet_soc

**floquet_soc** is a lightweight, standalone Python toolkit for light-field
control of Wannier tight-binding models with spin-orbit coupling.  It reads a
standard Wannier90 model (`wannier90.win`, `wannier90_hr.dat`, optional Wannier
centres and `wsvec`), applies a periodic Peierls drive of arbitrary direction,
frequency, amplitude and polarization, and provides:

- static and light-dressed band structures with direct and indirect gaps,
- first-order high-frequency (van Vleck) effective Hamiltonian, time-dependent
  Sambe/Floquet solvers and exact time evolution,
- harmonic (Bessel) truncation and convergence diagnostics, high-frequency
  validity and resonance-risk checks,
- spin-projected band character and spin expectations for spinor models,
- a real-space light-dressed effective Wannier Hamiltonian written as
  `wannier90_hr.dat` in standard Wannier90 `_hr.dat` format, together with
  `model_info.json` metadata and an independent read-back validation report,
- drive-parameter scans (field amplitude, photon energy) of bands and gaps,
- publication-style PNG figures only (600 dpi, white background, black axes).

The exported `wannier90_hr.dat` is a static effective Hamiltonian that can be
read by third-party tight-binding codes (for example WannierTools) for further
downstream post-processing.  This package does not itself perform topological
calculations or generate input files for external codes.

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

Generate the self-contained two-band square-lattice example (a Qi-Wu-Zhang
model written as Wannier90 files plus a `floquet.in` input file):

```bash
floquet-soc example --outdir my_example
floquet-soc run my_example/floquet.in --outdir runs
```

This runs `validate`, `bands` and `export_dressed`.  Expected output includes:

- `runs/haldane_qwz/bands/bands_static.dat`, `bands_effective.dat` and PNG
  figures for the undriven and light-dressed bands,
- `runs/haldane_qwz/export_dressed/export/wannier90_hr.dat`: the light-dressed
  effective Wannier Hamiltonian in Wannier90 `_hr.dat` format,
- `runs/haldane_qwz/export_dressed/export/model_info.json`: lattice, Wannier
  centres, orbital order, drive parameters, solver and file metadata,
- `runs/haldane_qwz/export_dressed/export/bands_comparison.png`: static versus
  light-dressed band comparison,
- `runs/haldane_qwz/export_dressed/export/gap_report.json`,
  `convergence.json`, `validation.json` and `provenance.json`.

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

| Step | Input keyword | What it produces |
| --- | --- | --- |
| Input check | `calc = validate` | `validation.json`, `validation.md` |
| Static and light-dressed bands | `calc = bands` | `bands_static.dat`, `bands_effective.dat`, PNG, `bands.npz` |
| Light-dressed Wannier Hamiltonian | `calc = export_dressed` | `wannier90_hr.dat`, `model_info.json`, `bands_comparison.png`, `harmonics.npz`, `effective_hr.npz`, `input_validation.json`, `physics_validity.json`, `quasi_tracking.npz`, read-back validation, convergence report |
| Tiered field gap scan | `calc = field_scan` / `floquet-soc field_scan` | `gap_report.json`, `field_scan.csv`, `candidate_points.csv`, `convergence.json`, `validation.json` (technical vs physics status separated) |
| Nonlinear optics | `calc = mnosp` | shift / injection current, SHG, spin torque spectra |
| Redraw from data | `floquet-soc plot <bands.dat>` | publication-style PNG figure |

Each calculation writes into `runs/<name>/<calc>/` and never overwrites a
non-empty output directory unless `--overwrite` is given.

## Conventions

- Fourier transform: `H(k) = sum_R H(R) exp(2 pi i k.R)`; the drive enters
  through the Peierls phase `exp(i A(t).d)` with
  `d = R_cart + tau_j - tau_i`.
- Time-periodic Hamiltonian: `H(t) = sum_p H_p exp(i p omega t)`.
- First-order high-frequency expansion:
  `H_eff = H_0 + sum_{q>0} [H_q, H_{-q}] / (q hbar omega)`.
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
