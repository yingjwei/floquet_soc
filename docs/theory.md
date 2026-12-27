# Theory and conventions

This document states the definitions and sign conventions used by the code.
Each convention has a single implementation and is covered by regression tests
(`tests/test_physics_core.py`, `tests/test_floquet_reference.py`,
`tests/test_export_scenarios.py`, `tests/test_effective_hr_export.py`).

## 1. Wannier Hamiltonian and Fourier transform

The real-space Wannier Hamiltonian `H_ij(R)` is stored in Wannier90
`_hr.dat` format with degeneracy factors `ndegen(R)` (applied exactly once).
The k-space Hamiltonian is

```
H(k) = sum_R H(R) / ndegen(R) * exp(2 pi i k . R)
```

with `k` in fractional coordinates of the reciprocal lattice.  When
`use_ws_distance` is enabled, the expanded representation from
`wannier90_wsvec.dat` is used with pair-dependent shifts.

## 2. Peierls drive

For a spatially uniform time-periodic vector potential `A(t)`,

```
H(k, t) = sum_ij sum_R H_ij(R) exp(i A(t) . d_ij(R)) exp(2 pi i k . R)
d_ij(R) = R_cart + tau_j - tau_i
```

The vector potential is

```
A(t) = A0 [ cos(omega t) e1 + r cos(omega t + phi) e2 ]
```

with `r = ellipticity` (`0` linear, `1` circular) and `phi = sign * pi/2` for
circular polarization.  For each bond, `A(t).d = g cos(omega t - theta)`
with `g = hypot(P.d, Q.d)` and `theta = atan2(Q.d, P.d)`, so the Jacobi-Anger
expansion is exact:

```
exp(i A(t).d) = sum_p i^p J_p(g) exp(-i p theta) exp(+i p omega t)
```

The dimensionless amplitude is `gamma = e A0 a_ref / hbar` (single source of
truth in `Drive`), with `q0 = kA = e A0 / hbar = gamma / a_ref` in 1/Å.  The
single-axis peak electric field is `E0 = E_peak = 10 hw[eV] q0[1/Angstrom]`
V/nm.

### Truncation guard

Cutting the Bessel series at `|p| <= pmax` discards the phase weight

```
W_tail(g, pmax) = 1 - J_0(g)^2 - 2 sum_{n=1}^{pmax} J_n(g)^2
```

by Parseval's identity.  The code reports the RMS error
`sqrt(W_tail)` for the largest `g` and for the actual hopping bonds, and emits
`TruncationWarning` when it exceeds `1e-3`.  This replaces heuristic probes of
extra Bessel orders.

## 3. Periodic Hamiltonian and high-frequency expansion

The time-dependent Hamiltonian is written as

```
H(t) = sum_{p = -pmax}^{pmax} H_p exp(+i p omega t).
```

The Sambe matrix is indexed by photon sectors `m`:

```
H_Sambe[m, n] = H_{m - n} + m hbar omega delta_{m n}.
```

The first-order high-frequency (van Vleck) effective Hamiltonian is

```
H_eff(k) = H_0(k) + sum_{q>0} [H_q, H_{-q}] / (q hbar omega).
```

Note the order of the commutator: `[H_q, H_{-q}]`, consistent with the
`exp(+i p omega t)` convention.  The legacy `order` argument of
`effective_hamiltonian` is mapped as `0 -> 0` and `1 -> 1` first-order
commutator; the modern interface is `vv_order=0/1`, and requesting a
higher-order expansion raises an error instead of silently changing meaning.
`solvers/vv.py` is the shared implementation used by both the `effective`
and `van_vleck` paths.

### Validity check

`high_frequency_check` grades the first-order correction `||corr|| =
max|H_eff - H_0|` with the same `ok / weak / marginal / invalid` ladder
(`ratio <= 0.1, <= 0.5, <= 2.0, > 2.0`) against two independent measures:

- `ratio_hw = ||corr|| / (hbar omega)`, the expansion parameter of the
  `1/omega` series and the direct higher-order-risk indicator;
- `ratio_gap = ||corr|| / min(non-degenerate level spacing)`, using only
  splittings strictly larger than `near_degenerate_ev` (default `1e-3 eV`).

Level splittings at or below `near_degenerate_ev` are treated as an intrinsic
near-degenerate subspace (e.g. a Dirac/Kramers point or the target two-level
subspace) and are excluded from `ratio_gap`.  The zero splitting inside such a
subspace is not a high-frequency failure: the van Vleck correction is what
splits it, and in the degenerate subspace the expansion parameter is
`ratio_hw`, while genuine photon resonances are diagnosed separately by the
matrix-element based `photon_resonance` check.  Higher-order risk and
genuine separated-gap warnings are preserved.  By default a warning is issued
above the validity threshold; `check_validity="raise"` turns it into an
exception, `"off"` disables it.

## 4. Time evolution

The evolution operator over one period is computed by midpoint
exponentialization on `n_step` slices.  Quasienergies are obtained from the
eigenphases after removing the `m hbar omega` shift; `n_step` convergence is
checked by doubling it.

## 5. Real-space effective Hamiltonian export

`solvers/effective_hr.py` computes

```
H_eff(R) = H_0(R) + sum_{q>0} (1 / q hbar omega)
           [ sum_{R1+R2=R} H_q(R1) H_{-q}(R2)
             - H_{-q}(R1) H_q(R2) ]
```

using FFT convolution in the `R` lattice box, pair by pair in `q` (temporary
arrays of a single pair are released before the next pair).  The result is
written in Wannier90 `_hr.dat` format with `ndegen = 1` and LF line endings,
and is read back by an independent parser to check matrix/spectrum/Hermiticity
agreement (`result.json` -> `export_validation`).

## 6. Real-space effective Hamiltonian export (file format)

`export_dressed` writes `wannier90_hr.dat` in standard Wannier90 `_hr.dat`
format: a leading comment line, `num_wann`, `nrpts`, `nrpts` degeneracy
weights (all one, because `H_eff(R)` is defined directly on the R grid),
followed by one line per block with columns
`R1 R2 R3 m n Re Im` (indices `m, n = 1..num_wann`, 15 decimals, LF line
endings).  The orbital count and ordering are identical to the input model.
The file is static: it represents `H_eff(k)`, not the time-dependent
Hamiltonian or the Floquet quasi-spectrum.  The `result.json` metadata block
records the lattice, Wannier centres, orbital order, SOC flag, energy
reference, drive parameters with units, solver and truncation settings.

## 7. Validation of the export

`result.json` -> `export_validation` reports an independent read-back of the
written file: Hermiticity of `H_eff(R)` under `R -> -R`, full-matrix difference
`max |H_read(k) - H_eff(k)|`, eigenvalue difference of the read-back
Hermitian matrices, and zero-field regression against the undriven Wannier
model (`max |H_read(k) - H_0(k)|` when `gamma = 0`).

## 8. Peierls approximation and its scope

The Peierls substitution

```
H_ij(R, t) = H_ij(R) exp(i A(t) . d_ij(R))
```

describes a *spatially uniform* vector potential in the dipole / length-gauge
approximation: the field varies slowly over the unit cell and the lattice is
treated as a set of point-like orbitals at the Wannier centres `tau_i`.  It
neglects field gradients across the unit cell, dipole matrix elements between
different orbitals beyond the phase factor, and any change of the Wannier
functions themselves under the field.  It is therefore the standard
tight-binding model of a long-wavelength (sub-gap, low-frequency) drive, not a
first-principles light-matter coupling for photon energies of the order of the
band separation to higher bands.

Within this model the drive enters only through the dimensionless phase
`q(t) . d` on each bond.  The Bessel expansion converges for every finite `g`
but its truncation at `|p| <= pmax` must be checked (section 2); a
`TruncationWarning` and the Parseval tail `W_tail` quantify the discarded
weight.

## 9. Units and light-field bookkeeping

Internally `hbar = e = 1`, energies and `hbar*omega` are in eV, lengths are in
Angstrom, and `omega` is an angular frequency in eV (a time of `1/hbar*omega`
in eV^-1 equals `0.6582 fs` per eV^-1).  The single source of truth is
`floquet_soc.drives.peierls.Drive`:

- `hw = hbar*omega` in eV;
- `q0 = e A0 / hbar` in 1/Angstrom (`A0` is the single-axis peak);
- `gamma = q0 * a_ref` dimensionless (default `a_ref = |a1|`);
- `E_peak[V/nm] = 10 * hw[eV] * q0[1/Angstrom]`.

For circular/elliptical light the second axis has amplitude
`ellipticity * A0` and phase `phi = sign * pi/2`; no extra `sqrt(2)`
normalisation is applied.  `kA = e A0 / hbar` is an alternative amplitude
keyword and `gamma_from_phase_eta` converts the phase parametrisation
`2*pi*eta*R_x` to `gamma = 2*pi*eta`.

## 10. Sambe Hamiltonian and quasienergy comparison

The Sambe Floquet Hamiltonian in the photon-number basis is

```
H_Sambe[m, n] = H_{m - n} + m hbar omega delta_{m n},
```

truncated to photon sectors `|m| <= m_sp` (or a caller-chosen range).  Its
eigenvalues are the Floquet quasienergies defined modulo `hbar*omega`, labelled
by the expectation value of the photon number operator (photon weights).

The package compares the Sambe spectrum with direct time evolution by:

- wrapping both sets of quasienergies onto the circle
  `[-hbar*omega/2, hbar*omega/2)`;
- clustering near-degenerate modes, tracking the total photon weight of each
  cluster (a physical Floquet state carrying unit weight) and discarding dark
  clusters below `1e-6`;
- checking that the number of physical clusters equals the number of states,
  that `pmax` is sufficient, that edge weights are small, and that clusters
  are separated by at least `cluster_tol`;
- assigning clusters with a periodic-distance optimal matching.

The comparison returns `MATCHED` only when all of these conditions hold and
the maximum quasienergy mismatch is below `tol`; insufficient harmonics,
ambiguous mode tracking or residual mismatches are reported as
`AMBIGUOUS_MODES` or `MISMATCH` and the corresponding `validated` flag is
`False`.  A single mode-to-mode nearest-energy matching is intentionally never
used, because photon replicas and degeneracies make it unreliable.

## 11. High-frequency (van Vleck) expansion: order and limits

The effective Hamiltonian is obtained from the high-frequency expansion in
`1/hbar*omega`:

```
H_eff = H_0 + (1 / hbar*omega) sum_{q>0} [H_q, H_{-q}] / q + O(1/(hbar*omega)^2).
```

Only the first-order (in `1/hbar*omega`) commutator term is implemented; the
legacy `order` keyword maps `order=1 -> H_0` and `order=2 -> first commutator`
(`vv_order=0/1` is the explicit interface).  Higher orders raise an error
rather than being silently approximated.

**The first-order van Vleck Hamiltonian is not universal.**  It is reliable
only when:

- the drive is off-resonant: `hbar*omega` is much larger than the relevant
  band gaps and level splittings (no multiphoton resonance
  `Delta E ~ m hbar*omega`);
- the drive is weak enough that the dimensionless amplitude and the
  commutator norm are small compared with `hbar*omega`;
- the Fourier truncation `pmax` and photon window `m_sp` are converged.

`floquet_soc.solvers.validity` evaluates these conditions (Bessel tail,
`pmax` eigenvalue error, the `ratio_hw` and non-degenerate-gap high-frequency
ratios, genuine photon-resonance channels in the time-averaged eigenbasis,
k-grid/Wannier interpolation quality) and reports `VALIDATED_NONRESONANT` only
when all checks pass; otherwise the physics status is `NOT_VALIDATED` or
`WARN` with explicit reasons.  Degeneracies intrinsic to `H_0(k)` are
reported separately as near-degenerate pairs/subspaces and are not counted as
a high-frequency failure or a photon resonance by themselves.  Near a genuine
resonance or at strong drive the exact time-evolution or Sambe solvers must be
used; the effective Hamiltonian is then only a qualitative guide.

## 12. Applicability of the exported `wannier90_hr.dat`

The exported file is the real-space representation of the first-order van
Vleck `H_eff(k)`.  It is a *static, Hermitian, zero-temperature* effective
Hamiltonian for the chosen drive parameters and inherits every limitation of
section 11:

- it is meaningful in the off-resonant high-frequency regime; near resonances
  or at strong drive it does not reproduce the exact Floquet quasienergy
  spectrum or the time-averaged observables;
- it describes the averaged dynamics (stroboscopic) Hamiltonian, not
  micromotion within a period;
- the Floquet quasienergies are defined modulo `hbar*omega`; the folded
  quasienergy bands are exported separately as `bands_effective.dat` and are
  never written as a static `wannier90_hr.dat`;
- it is not a topological invariant or classification: no Chern number, Berry
  curvature, edge state or Wannier charge centre is computed or implied by the
  export.

`export_validation` certifies format correctness, Hermiticity, agreement with
the direct momentum-space `H_eff(k)` and the zero-field regression; it does not
certify the physics regime, which is reported separately in
`physics_validity`.

## 13. Figures

Every figure is an independent single-axes PNG produced from the shared
`:class:`floquet_soc.core.plot_config.PlotConfig` defaults: 3.5 x 3.5 inch,
600 dpi, Arial with Liberation Sans fallback, white background, inward ticks,
no title or grid, static bands in black and light-dressed bands in `#C62828`.
There are no panels, `(a)/(b)` labels, side-by-side layouts or numbered file
names.  Static and dressed bands always use the same energy reference
(`e_ref`), and the k axis displays only the high-symmetry point labels: no
numeric k ticks and no k-path axis title are drawn.  Allowed modes are `static` (`bands_static.png`), `effective`
(`bands_dressed.png`), `overlay` (`bands_comparison.png`), `zoom`
(`bands_zoom.png`), `field_compare` (`bands_field_compare.png`),
`gap_vs_field` and `gap_map`.  Each mode writes exactly one PNG.
