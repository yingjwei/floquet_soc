# Input reference

A calculation is described either by a free-format keyword file
(`floquet.in`, used by `floquet-soc run`) or by an equivalent JSON
configuration file (used by the individual commands such as `floquet-soc
bands --config cfg.json`).  Both are validated by the same schema
(`floquet_soc.core.config_schema.ConfigSchema`): unknown keys and
out-of-range values raise a `ValueError` instead of being silently ignored.

## Keyword file (`floquet.in`)

- One `key = value` per line; `#` and `!` start comments; blank lines are
  ignored.
- Multiple values (`calc`, `kpath`) are separated by whitespace, `,` or `;`.
- Optional unit suffixes are accepted on numbers (`eV`, `Ang`, `AA`, `1/Ang`).
- Paths are relative to `root` (or to the directory of the input file when
  `root` is omitted or `.`).

### Calculation and material

| Keyword | Meaning |
| --- | --- |
| `calc` | list of calculations to run: `validate`, `bands`, `export_dressed`, `field_scan`, `mnosp` |
| `name` | run/material name used for the output directory `runs/<name>/<calc>/` |
| `kind` | `wannier90` (default) or `analytic` |
| `root` | base directory for the Wannier90 input files |
| `win`, `hr`, `chk`, `eig`, `spn`, `centres`, `wsvec`, `wout` | Wannier90 input files inside `root` |
| `use_ws_distance` | use the Wannier90 `wsvec`-expanded representation (`true`/`false`) |
| `num_electrons` | number of occupied bands (defines VBM/CBM and gap-edge bands) |
| `num_wann` | optional override of the Wannier function count (normally read from `win`) |
| `fermi_ev` | Fermi energy / energy reference in eV |
| `nk_seg` | number of k-points per path segment (default 20) |
| `kpath` | path as `LABEL kx ky kz ; LABEL kx ky kz ; ...` in fractional coordinates; `G`/`Gamma` label Γ |
| `spin_source` | spin operator source; `pauli` for analytic models or a `.spn` file for Wannier models |

Model inputs accepted by `kind = wannier90`: `win` + `hr` (standard),
`chk` + `hr`, `chk` + `eig` (reconstructs `H(R)` on the DFT mesh), or
`u_mat` (+ optional `u_dis_mat`) + `eig` (+ `win`).  `hr`, `spn`, `wsvec`,
`centres` and `chk` are optional depending on the route.

### Analytic validation models (`kind = analytic`)

| Keyword | Meaning |
| --- | --- |
| `model_type` | `rashba`, `rashba_dresselhaus`, `kane_mele` or `two_level` (Kane-Mele parameters `t`, `lambda_so`, `lambda_r`, `a` are set in the JSON `model` block) |
| `model_alpha`, `model_beta` | Rashba / Dresselhaus coupling constants (eV·Å) |
| `model_hbar2_over_2m` | quadratic band parameter (eV·Å²) |
| `model_g` | rotating-field two-level coupling `g` (eV) |
| `model_q0` | two-level light-matter coupling `q0` (1/Å) |
| `model_sign` | two-level rotation sense `±1` |

### Periodic drive

| Keyword | Meaning |
| --- | --- |
| `polarization` | `linear`, `circular` or `elliptical` (aliases `circ+`, `sigma+`, `s+`, `circ-`, `sigma-`, `s-`, `lin` are accepted) |
| `hw` | photon energy `hbar*omega` in eV (must be > 0) |
| `gamma` | dimensionless amplitude `gamma = e A0 a_ref / hbar` (>= 0) |
| `sign` | circular handedness `+1` or `-1` (sets `phi = sign * pi/2`) |
| `ellipticity` | axis ratio `A2/A1`; `0` linear, `1` circular |
| `phi`, `phi_deg` | explicit phase difference between the two axes (radians / degrees) |
| `e1`, `e2` | two (three-component) polarization vectors; default `x` and `y` |
| `a_ref` | reference length `a_ref` (Å); defaults to `|a1|` of the lattice |
| `kA` | alternative amplitude `e A0 / hbar` in 1/Å |
| `theta_deg` | alternative ellipticity parametrisation (kept for compatibility) |

Units: `W = hbar*omega` in eV, `q0 = e A0 / hbar` in 1/Å, `gamma = q0 * a_ref`.
The vector potential is `A(t) = A0 [cos(omega t) e1 + r cos(omega t + phi) e2]`
with `r = ellipticity`; the peak electric field is
`E_peak[V/nm] = 10 * hw[eV] * q0[1/Angstrom]`.

### Numerics

| Keyword | Meaning |
| --- | --- |
| `n_step` | number of time slices per period for time evolution (default 150) |
| `m_sp` | photon-sector (Sambe) truncation for the time-dependent solvers (default 16) |
| `pmax` | maximum Fourier harmonic `|p|` of `H(t)` (default: derived from `m_sp`) |

### Optional blocks (JSON configuration)

The JSON configuration accepts the same flat options grouped into blocks
(`drive`, `files`, `spin`, `numerics`, `model`, `system`, `kmesh`, `soc`,
`pst`, `scan`, `converge`, `validity`, `field_scan`, `optics`, ...) plus
command-specific options.  Run a command with `--help` for its options, for
example:

```bash
floquet-soc bands --help
floquet-soc export_dressed --help
floquet-soc field_scan --help
```

### Examples

Rotating-field two-level model (`tests/cases/two_level/floquet.in`):

```ini
calc          = validate
name          = two_level
kind          = analytic
model_type    = two_level
model_g       = 0.1
model_q0      = 1.0
polarization  = circular
hw            = 2.0
gamma         = 1.0
a_ref         = 1.0
sign          = 1
n_step        = 400
m_sp          = 16
pmax          = 8
```

Graphene under circularly polarized light (`tests/cases/graphene/floquet.in`):

```ini
calc          = validate bands export_dressed
name          = graphene
kind          = wannier90
root          = .
win           = wannier90.win
hr            = wannier90_hr.dat
centres       = wannier90_centres.xyz
num_electrons = 1
fermi_ev      = 0.0
kpath         = G 0.0 0.0 0.0 ; K 0.3333333333 -0.3333333333 0.0 ; M 0.5 0.0 0.0 ; G 0.0 0.0 0.0
nk_seg        = 20
polarization  = circular
hw            = 20.0
gamma         = 0.1
sign          = 1
n_step        = 300
m_sp          = 8
pmax          = 4
```

## Wannier90 input conventions

- `H(k) = sum_R H(R) / ndegen(R) * exp(2 pi i k . R)` with `k` in fractional
  coordinates of the reciprocal lattice.
- `ndegen(R)` in `_hr.dat` is applied once; with `use_ws_distance = true` the
  degenerate star is expanded over `wsvec` shifts.
- Wannier centres are read from `wannier90_centres.xyz` (or a centres block in
  `win`); if absent, orbital positions are inferred from the `begin
  projections` block.
- SOC is recognised from `spinors = .true.` in `win`; spin operators are Pauli
  matrices for analytic models or rotated band-basis matrices from `.spn`.
