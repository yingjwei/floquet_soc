# Public example: circularly-polarized light on graphene (Floquet-SOC 0.4.8)

A two-band Wannier90 model of graphene driven by circularly polarized light.
The first-order van Vleck (high-frequency) effective Hamiltonian acquires a
mass term, turning graphene into a Chern insulator with `|C| = 1`.

Reference for the model and the high-frequency result: T. Oka and H. Aoki,
*Photovoltaic Hall effect in graphene*, Phys. Rev. B **79**, 081406 (2009).
For circular polarization the high-frequency mass gap is
`2 (v_F A0)^2 / hbar omega`; with `v_F = 3 t a_cc / 2`, `t = 2.7 eV`,
`a_cc = 1.42 A`, `kA = 0.121975409 1/A` (`gamma = 0.3`) and `hbar omega = 20 eV`
this gives `49.21 meV`, compared with `48.79 meV` from Floquet-SOC (0.85 %
difference from higher orders in `1/omega` and from the finite
`kA`).

## Files

| File | Content |
| --- | --- |
| `floquet.in` | complete, runnable input with Chinese end-of-line comments |
| `wannier90.win` | lattice, orbitals (2 `pz` orbitals), k-points |
| `wannier90_hr.dat` | static Wannier90 Hamiltonian (input) |
| `wannier90_centres.xyz` | Wannier centres |
| `results/` | outputs of the run below |
| `wanniertools/` | independent WannierTools verification (see its README) |

## Parameters

| Parameter | Value |
| --- | --- |
| `calc` | `bands export_dressed` |
| `num_occupied` | `1` (half-filled two-band model) |
| `fermi_ev` | `0.0` |
| `polarization` | `circular` |
| `hw` | `20.0 eV` |
| `kA` | `0.121975409 1/Ang` (`gamma = kA * a_ref = 0.3`) |
| `sign` | `+1` |
| `kpath` | `A-K-B`, `A/B = K -/+ 0.02` in fractional coordinates |
| `nk_seg` | `120` (121 points per segment) |
| plotting window | `-0.6` to `0.6 eV` |

Handedness convention (shared by all inputs, templates and docs):
`A(t) = A0 [e1 cos(omega t) + e2 cos(omega t + phi)]`, `phi = sign * pi/2`,
propagation along `+k_hat` in the right-handed basis `e1 x e2 = k_hat`, viewed
facing the incoming beam (along `-k_hat`): `sign = +1` is clockwise
(right-handed), `sign = -1` counterclockwise (left-handed).  The Chern sign
follows this definition and is never swapped to match a publication.

The k-path is a short segment centred on K (`|A-K| = |K-B| = 0.102 1/A`).
The Floquet gap (49 meV) is centred at K and is much smaller than the band
width, so a full `G-K-M-G` path and a wide energy window would not resolve it.
The same path is used by the WannierTools verification.

## Run

From this directory (with `floquet-soc` installed):

```bash
floquet-soc check floquet.in                    # fast input/model validation
floquet-soc run floquet.in --outdir results     # writes results/
floquet-soc plot results --mode static          # bands_static.png
floquet-soc plot results --mode effective       # bands_dressed.png
```

If `results/` already exists, add `--overwrite` to `run` or choose a new
`--outdir`. When the server install ZIP is used, this `examples/graphene/`
directory is already at the top level and these commands can be run directly
after installing the bundled wheel.

`run` writes `bands_comparison.png` (static and light-dressed bands in the
same axes with the same energy reference), `bands_static.dat`,
`bands_effective.dat`, `bands_data.npz`, `gap_report.csv`, `result.json`,
`run.log` and the exported light-dressed `wannier90_hr.dat`. The additional
independent single figures `bands_static.png` and `bands_dressed.png` in
`results/` are produced by the two `plot` commands above from those saved
band data, without rerunning the Hamiltonian calculation.

## Results

| Quantity | Value |
| --- | --- |
| static direct gap (A-K-B) | `1.96e-9 eV` (numerically zero at K) |
| static indirect gap (A-K-B) | `1.96e-9 eV` |
| light-dressed direct gap (A-K-B) | `48.7937 meV` at K |
| light-dressed indirect gap (A-K-B) | `48.7937 meV` |
| analytic high-frequency gap | `49.21 meV` |
| HR export read-back, max matrix error | `1.9e-15 eV` |
| HR export read-back, max spectral error | `1.8e-15 eV` |
| K-point time-evolution cross-check (`n_step=1200`, `pmax=4`) | `48.73415 meV` (vs `48.79369 meV` van Vleck, `0.0595 meV` difference) |

The gaps are evaluated on the calculated k-path only (`scope` column of
`gap_report.csv`), not on a global Brillouin-zone grid. The K point is the
gap minimum of this model, so the direct and indirect values coincide. The
optional K-point time-evolution cross-check (run separately with
`do_exact = true`; not stored in `results/`) agrees with the van Vleck gap to
`0.06 meV`; it checks one decisive k point, not the full Brillouin zone.

The `physics_validity` entry of `result.json` is `NOT_VALIDATED`: the
high-frequency expansion is borderline here (`1/omega` correction 24 meV
against the smallest level spacing 0.17–0.24 eV, a weak warning), the DFT-to-
Wannier fit error is not measured by this tight-binding example (the HR
export read-back check is a separate format check), and `do_quasi`/`do_exact`
are off by default. The example is intended as a comparison with the
published high-frequency model, not as a claim that the expansion is
asymptotically controlled or validated over the full Brillouin zone.

## WannierTools verification

`wanniertools/` contains standalone WannierTools inputs, raw numerical results
and three independent figures. WannierTools is **not** part of Floquet-SOC:
the program never generates `wt.in`, does not depend on WannierTools and does
not compute Chern numbers, Berry curvature or edge states.
