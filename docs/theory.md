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
truth in `Drive`).  The peak field is `E_peak = 10 hw[eV] q0[1/Angstrom]`
V/nm with `q0 = gamma / a_ref`.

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

`high_frequency_check` compares `||H_eff - H_0||` with the spacing scale
`hbar omega` and classifies the result as `ok`, `weak`, `marginal` or
`invalid` (`||corr||/hbar omega <= 0.1, <= 0.5, <= 2.0, > 2.0`).  By default a
warning is issued above the validity threshold; `check_validity="raise"`
turns it into an exception, `"off"` disables it.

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
agreement (`validation.json`).

## 6. Real-space effective Hamiltonian export (file format)

`export_dressed` writes `wannier90_hr.dat` in standard Wannier90 `_hr.dat`
format: a leading comment line, `num_wann`, `nrpts`, `nrpts` degeneracy
weights (all one, because `H_eff(R)` is defined directly on the R grid),
followed by one line per block with columns
`R1 R2 R3 m n Re Im` (indices `m, n = 1..num_wann`, 15 decimals, LF line
endings).  The orbital count and ordering are identical to the input model.
The file is static: it represents `H_eff(k)`, not the time-dependent
Hamiltonian or the Floquet quasi-spectrum.  `model_info.json` records the
lattice, Wannier centres, orbital order, SOC flag, energy reference, drive
parameters with units, solver and truncation settings.

## 7. Validation of the export

`validation.json` reports an independent read-back of the written file:
Hermiticity of `H_eff(R)` under `R -> -R`, full-matrix difference
`max |H_read(k) - H_eff(k)|`, eigenvalue difference of the read-back
Hermitian matrices, and zero-field regression against the undriven Wannier
model (`max |H_read(k) - H_0(k)|` when `gamma = 0`).
