# BiSb_PR109_2024: monolayer model of PRB 109, 125101 (2024)

Real DFT(PBE)+Wannier90 spinor model (26 spinor Wannier functions, 173 original
R points), with inputs, measured outputs and a figure from Floquet-SOC 0.4.8.
Reference: Yang, Miao, Li, Zhou, Zhang, *Phys. Rev. B* **109**, 125101 (2024);
static Gamma direct gap ≈ 0.37 eV, gap closing near `hw = 8 eV`,
`A_F ≈ 0.5 1/Ang`. This strong-field example is kept as a numerical stress
test, **not** as a criterion that must produce a topological phase.

## Layout and reproducibility

| Path | Content |
| --- | --- |
| `floquet.in` | main input: `hw = 8 eV`, `kA = 0.5 1/Ang`, `pmax = 5`, `m_sp = 32`, `n_step = 200`, explicit `use_ws_distance = false`, path `K-M-G-K` |
| `data/wannier90.win`, `data/wannier90_centres.xyz` | lattice, orbitals, true Wannier centres (small files) |
| `results/` | static/dressed bands, comparison figure, `gap_report.csv`, `result.json`, `run.log` |
| `precision_check/` | `root = ../data`; explicit `use_ws_distance = false` in `floquet.in` and `true` in `floquet_wsvec.in` |
| `exact_check/` | `root = ../data`, explicit `use_ws_distance = false`, local Gamma/K exact-solver input and results |

Every sub-example sets `use_ws_distance` explicitly; explicit `false` takes
precedence over auto-discovery of `wannier90_wsvec.dat`. All k-path labels are
high-symmetry points `K / M / Gamma / K`; static bands are black, dressed
bands dark red.

Handedness convention (shared by all inputs, templates and docs):
`A(t) = A0 [e1 cos(omega t) + e2 cos(omega t + phi)]`, `phi = sign * pi/2`,
propagation along `+k_hat` in the right-handed basis `e1 x e2 = k_hat`, viewed
facing the incoming beam (along `-k_hat`): `sign = +1` clockwise
(right-handed), `sign = -1` counterclockwise (left-handed). The Chern sign is
never swapped to match a publication.

## Layered measured results (frozen 0.4.7 core, 0.4.8 release)

### 1. Algebraic correctness and HR export consistency

The explicit Fourier truncation `pmax` is independent of the Sambe photon
window `m_sp`; all first-order van Vleck paths use the same `pmax`. HR
read-back is `PASS` with the unchanged `1e-8 eV` matrix / `1e-6 eV` spectral
thresholds:

| Configuration | max matrix diff (eV) | max spectral diff (eV) |
| --- | --- | --- |
| main, `use_ws_distance=false`, pmax=5 | `3.113e-14` | `3.375e-14` |
| forced regression, `use_ws_distance=true`, pmax=5, m_sp=32 | `3.908e-14` | `3.286e-14` |
| `precision_check/results_wsvec`, pmax=8 | `3.198e-14` | `3.29e-14` |

Zero-field recovery `0.0 eV`; static Hermiticity `2.22e-15 eV`; `ndegen=1`,
R/-R paired, `decimals=15`, no lossy truncation; pre-export disk/memory
estimate and strict-zero R-block diagnostics are recorded.

### 2. Harmonic truncation convergence

- Fixed `pmax = 5/8/12` with `m_sp = 3/8/32`: `H_eff(k)` and the exported HR
  are invariant (`0.0 eV`), confirming decoupling.
- `pmax` vs `pmax+2` is genuinely independent and converges monotonically:
  `1.523e-4 -> 1.641e-5 -> 9.813e-7 eV` (`use_ws_distance=true`, pmax=5/8/12).
- Under this strong drive the Bessel tail at `pmax=5` is still significant:
  `harmonic_truncation = FAIL`.

### 3. High-frequency physical validity (kept separate from algebra)

- Static Gamma direct gap `0.395045 eV` (paper ≈ 0.37 eV); main dressed path
  minimum direct gap `0.110039 eV` (`0.10989640228610154 eV` with wsvec).
- Local Gamma exact solvers: Sambe (`n_harm=32, pmax=64`) vs time evolution
  `MATCHED` (`8.835e-5 eV`); time evolution vs first-order van Vleck
  `0.457767 eV` (`0.002 eV` threshold -> **FAIL**).
- On three representative k points (K, M, Gamma), with folded quasienergies in
  `[-hw/2, hw/2)` and a one-to-one circular bijection modulo `hw` (occupied =
  lowest 10 physical states), first-order van Vleck vs time evolution gives
  max occupied-band deviations of `0.526 eV` at `hw=8, kA=0.5`, `0.714 eV` at
  `hw=12, kA=0.5`, `0.480 eV` at `hw=20, kA=0.5`, and `0.290 eV` at
  `hw=20, kA=0.25`. Increasing `pmax` from 5 to 12 does not remove the
  deviation (`0.544 eV` at Gamma, baseline), confirming a genuine `1/omega`
  failure rather than a Fourier-truncation artifact.
- `physics_validity = NOT_VALIDATED`; low-photon Sambe (`n_harm=3`) is
  `UNVERIFIED`, never reported as MATCHED.

## Large data files

The following are not shipped in the source tree; retrieve them from
`floquet_soc_v0.4.8_test_systems.zip` under `systems/BiSb_PR109_2024/`:

- `data/wannier90_hr.dat` (5.85 MB), `data/wannier90_wsvec.dat` (5.62 MB)
- exported dressed `wannier90_hr.dat` files (~54.5 MB for the main run),
  regenerable by `floquet-soc run floquet.in`.
