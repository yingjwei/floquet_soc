# floquet_soc

**floquet_soc** is a lightweight, self-contained Python toolkit for light-field
control of Wannier tight-binding models with spin-orbit coupling.  It reads a
standard Wannier90 model (`wannier90.win`, `wannier90_hr.dat`, optional Wannier
centres and `wsvec`), applies a periodic Peierls drive of arbitrary direction,
frequency, amplitude and polarization, and computes:

- static and light-dressed band structures, direct and indirect band gaps;
- the first-order high-frequency (van Vleck) effective Hamiltonian, Sambe
  Floquet Hamiltonians and exact time-evolution quasienergies;
- Bessel truncation and convergence diagnostics, high-frequency validity and
  resonance-risk assessment;
- spin projections and spin expectations for spinor models;
- a light-dressed effective Wannier Hamiltonian written in standard Wannier90
  `wannier90_hr.dat` format with an independent read-back validation report;
- drive-parameter scans of bands, gaps and spin quantities;
- publication-style figures (PNG only, default 600 dpi, white background,
  black axes).

The package targets Linux workstations and HPC clusters: one input file, one
command, deterministic outputs, no personal paths and no bundled
material-specific data.  It performs no topological classification and never
generates input files for, or calls, external codes; the exported
`wannier90_hr.dat` is a plain static effective Hamiltonian that any Wannier90
reader can consume.

## Installation

Python >= 3.10 with `numpy`, `scipy` and `matplotlib`:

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

Build a wheel and source distribution with `python -m build`.

## Quick start

Generate the self-contained two-band square-lattice example (a Qi-Wu-Zhang
model written as Wannier90 files plus a `floquet.in` input file), then run it:

```bash
floquet-soc example --outdir my_example
floquet-soc run my_example/floquet.in --outdir runs
```

This runs `validate`, `bands` and `export_dressed` and writes, under
`runs/haldane_qwz/`:

- `bands/bands_static.dat`, `bands_effective.dat` and PNG figures,
- `export_dressed/export/wannier90_hr.dat` (light-dressed effective
  Hamiltonian, Wannier90 `_hr.dat` format),
- `export_dressed/export/model_info.json` (lattice, Wannier centres, orbital
  order, drive and solver metadata),
- `export_dressed/export/bands_comparison.png`,
- `export_dressed/export/gap_report.json`, `convergence.json`,
  `validation.json`, `physics_validity.json`, `provenance.json`,
  `harmonics.npz`, `effective_hr.npz`.

For a new material, write a template and edit it:

```bash
floquet-soc init --outdir my_calculation
$EDITOR my_calculation/floquet.in
floquet-soc run my_calculation/floquet.in --outdir runs
```

Re-render a saved band table as a PNG figure:

```bash
floquet-soc plot runs/haldane_qwz/bands/bands_effective.dat
```

## Input file

One free-format keyword file (`floquet.in`, `key = value`, comments start with
`#`) describes the material, the drive and the requested calculations:

```ini
calc          = validate bands export_dressed
name          = my_material
kind          = wannier90
root          = .
win           = wannier90.win
hr            = wannier90_hr.dat
centres       = wannier90_centres.xyz
num_electrons = 1
kpath         = G 0.0 0.0 0.0 ; X 0.5 0.0 0.0 ; M 0.5 0.5 0.0 ; G 0.0 0.0 0.0
nk_seg        = 20
polarization  = circular
hw            = 2.0
gamma         = 0.5
sign          = 1
n_step        = 120
m_sp          = 8
pmax          = 4
```

All keywords, analytic model options, units and the equivalent JSON config
schema are documented in [docs/input.md](docs/input.md).

## Outputs

Each `calc` entry writes into its own directory `runs/<name>/<calc>/`; an
existing non-empty output directory is never overwritten unless `--overwrite`
is given.  See [docs/output.md](docs/output.md) for the complete file list,
formats and status vocabulary.  In short:

| `calc` | Main products |
| --- | --- |
| `validate` | `validate.json`, `validate.md`, `input_validation.json` |
| `bands` | `bands_static.dat`, `bands_effective.dat`, PNG figures, `bands.npz` |
| `export_dressed` | `wannier90_hr.dat`, `model_info.json`, `bands_comparison.png`, `harmonics.npz`, `effective_hr.npz`, `gap_report.json`, `convergence.json`, `validation.json`, `physics_validity.json`, `provenance.json` |
| `field_scan` (`calc = field_scan`, `floquet-soc field_scan`) | `gap_report.json`, `field_scan.csv`, `candidate_points.csv`, `convergence.json`, `validation.json` |
| `mnosp` | nonlinear-optical response spectra (shift/injection current, SHG, spin torque) |

## Command-line overview

`floquet-soc --help` lists every command.  The most used ones:

| Command | Purpose |
| --- | --- |
| `run floquet.in` | run the calculations requested by `calc` |
| `validate floquet.in` | check input files, model and drive configuration |
| `bands`, `export_dressed`, `field_scan` | individual workflow commands (JSON config) |
| `example`, `init`, `plot` | create an example, write a template, redraw PNGs |
| `spectrum`, `floquet_bands`, `floquet_points`, `spin_floquet` | Floquet spectral and spin observables |
| `soc`, `pst`, `soc_scan`, `soc_decompose`, `symmetry`, `rashba` | SOC / spin-texture analysis |
| `scan`, `converge` | drive-parameter scans and solver convergence |
| `benchmark`, `status`, `provenance` | analytic benchmarks, module overview, run provenance |

## Conventions and scope

- Fourier transform: `H(k) = sum_R H(R) / ndegen(R) * exp(2 pi i k . R)`.
- Peierls substitution: `H(k, t) = sum_R H(R) exp(i A(t) . d) exp(2 pi i k . R)`
  with `d = R_cart + tau_j - tau_i` and a spatially uniform vector potential
  `A(t) = A0 [cos(omega t) e1 + r cos(omega t + phi) e2]`.
- Time-periodic Hamiltonian: `H(t) = sum_p H_p exp(+i p omega t)`.
- First-order van Vleck effective Hamiltonian:
  `H_eff(k) = H_0(k) + sum_{q>0} [H_q, H_{-q}] / (q hbar omega)`.
- Units: energies and `hw = hbar*omega` in eV, lengths in Angstrom,
  `gamma = e A0 a_ref / hbar` dimensionless, peak field
  `E_peak[V/nm] = 10 * hw[eV] * q0[1/Angstrom]`.
- Wannier model arrays (`HR`, `Rlist`, `ndegen`, `tau`, `lattice` and the
  wsvec-expanded `HR_full`/`Rlist_full`) are read-only.  Update the model by
  replacing a whole array (`model.HR = model.HR + dHR`, `model.tau = new_tau`,
  ...), which invalidates the geometry and effective-HR caches consistently;
  in-place writes raise an explicit error instead of silently returning stale
  results.  Rebuild the model from files to change an `Rlist` on a
  wsvec-expanded model.

The first-order van Vleck expansion is a high-frequency, off-resonant
approximation: it is not universal and does not replace the exact Floquet
problem near resonances (`hw` comparable to a band gap or splitting) or at
strong drive.  The exported `wannier90_hr.dat` is the static `H_eff(k)` in real
space; it is not the exact Floquet quasienergy spectrum, and folded
quasienergies are never written as a static Hamiltonian.  Derivations, the
Sambe construction, the truncation criterion and the validity/resonance limits
are given in [docs/theory.md](docs/theory.md).

## Testing and validation

```bash
pytest
pytest -m "not external_data"
```

The core test suite is self-contained and requires no external data.  Three
public validation cases live in `tests/cases/`:

- `two_level`: rotating-field two-level model with analytic quasienergies and
  first-order van Vleck effective Hamiltonian;
- `graphene`: honeycomb tight-binding model under circularly polarized light
  (Dirac point, gap opening, weak-field scaling, polarization dependence);
- `soc_material`: real spinor Wannier model (48 Wannier functions, 1T'-MoS2).
  The Wannier90 files are not redistributed with this MIT package; download
  instructions, checksums and provenance are in
  `tests/cases/soc_material/README.md`.  The model uses the atomic-position
  approximation for the Wannier centres; the tests validate reading the real
  SOC Hamiltonian, numerical evaluation and HR export read-back.  The
  `num_electrons = 28` setting is a band-selection input index, not evidence
  of the physical filling of a real material, and this case does not validate
  light-induced topological phases.  When the files are present their SHA-256
  digests are verified automatically against `reference.json`; tests that need
  these files are marked `external_data` and are skipped with an explicit
  reason when the files are absent.

## License and citation

MIT License (see `LICENSE`).  If you use this software in academic work,
please cite it using `CITATION.cff`.  Repository:
https://github.com/yingjwei/floquet_soc
