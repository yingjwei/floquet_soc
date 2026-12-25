# Theory and conventions

This document states the definitions and sign conventions used by the code.
Each convention has a single implementation and is covered by regression tests
(`tests/test_physics_core.py`, `tests/test_floquet_reference.py`,
`tests/test_topology.py`, `tests/test_topology_admission.py`).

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

## 5. Chern number and FHS algorithm

For a set of occupied states `|u_n(k)>` (from the effective or Sambe
Hamiltonian), link variables and plaquette phases are

```
U_mu(k) = det( <u(k) | u(k + delta_mu)> ) / |det|
F(k)    = angle( U_x(k) U_y(k+dx) U_x*(k+dy) U_y*(k) )
C       = (1/2 pi) sum_plaquettes F(k)
```

The implementation streams the mesh row by row: only the first row, the
previous row and the current row are held in memory, so memory scales as
`O(n_kx * n_occ^2)` instead of storing the full eigenvector mesh.  Singular
values of the link overlap matrices are tracked; a small minimum singular
value indicates a gauge/band-crossing problem and appears in the admission
report.

Conventions: a Qi-Wu-Zhang model with `m = +1` gives `C = +1`; `m = -1` gives
`C = -1`.  The sign is tested for Haldane, Kane-Mele and random U(N) models.

## 6. Topology admission

`observables/topology_admission.py` separates four logically independent
questions:

1. **subspace topology** — is a Chern number well defined for the chosen
   subspace (FHS singular values, plaquette phases, mesh convergence)?
2. **insulator gap** — is the direct gap positive and is the indirect gap
   positive on the mesh?
3. **numerical convergence** — do Chern number and gap survive mesh
   refinement?
4. **Floquet approximation status** — is the chosen solver valid in its
   regime (e.g. high-frequency ratio)?

A positive direct gap with a negative indirect gap means the occupied
subspace still has a well-defined Chern number, but the system is a
semimetal, not a Chern insulator: the report says
`subspace Chern number only (not a Chern insulator)` and
`is_chern_insulator = false`.

## 7. Real-space effective Hamiltonian export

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

## 8. WannierTools interface

`io/wanniertools.py` is the single generator of `wt.in`:

- `PROJECTORS` lists the number of spatial Wannier orbitals per atom
  (projection block of `wannier90.win`, or Wannier centres matched to atoms);
  with SOC the sum of projector counts equals `num_wann / 2`;
- `SOC = 1`, `NumOccupied` = occupied spinor band count, `E_FERMI` from
  `fermi_ev`;
- aesthetics such as the k path, surface and slab thickness are explicit
  options; missing mandatory fields produce `! MISSING:` comments and
  `file_status = NEEDS_INPUT` rather than a crash;
- running WannierTools externally records executable version and exit code,
  but `validation_status` always remains `NOT_VALIDATED`.
