# -*- coding: utf-8 -*-
"""Semi-infinite nanoribbon edge states (iterative Green's function).

Builds a real-space chain along one lattice direction from the Wannier
``H(R)`` (photon-dressed ``H_p(R)`` for the Floquet solvers), reblocks it
into superlayers so all hoppings become nearest-neighbour, and computes the
surface spectral function with the Sancho-Rubio iterative Green's function.

Supported solver levels (same vocabulary as :mod:`observables.topology`):

* ``static``: the undriven chain from ``H(R)``;
* ``effective``: the van Vleck ``H_eff(R)``, obtained by an exact Fourier
  convolution of the photon components ``[H_p, H_-p]`` on the (box-shaped)
  ``R`` grid -- the high-frequency effective-Hamiltonian route;
* ``sambe``: the chain carries the full photon structure (layer matrices of
  dimension ``nw * (2 n_harm + 1)``), the small-frequency Sambe route.

Wannier-centre positions (``tau``), when available, refine the layer index
of each orbital pair: a pair ``(a, b)`` at lattice vector ``R`` contributes
to layer ``R[perp] + round((tau_b - tau_a) . u_perp / |a_perp|)`` with
``perp`` the semi-infinite direction, exactly as a ribbon constructed from
the Wannier centres would.
"""
from __future__ import annotations

import numpy as np

from .topology import TopologyError

N_ITER = 60          # Sancho-Rubio iteration cap (quadratic convergence)
TOL_GF = 1e-9        # decimation stop: |alpha|+|beta| below this


# --------------------------------------------------------- R/component setup
def _hr_source(model):
    """Real-space arrays: (R (nr,3), H (nr,nw,nw), ndegen or None)."""
    if getattr(model, "HR_full", None) is not None:
        return (np.asarray(model.Rlist_full, int),
                np.asarray(model.HR_full, complex), None)
    return (np.asarray(model.Rlist, int), np.asarray(model.HR, complex),
            np.asarray(model.ndegen, int))


def _box(R):
    """(Rmin, Rmax) integer box of the R set (per component)."""
    return np.min(R, axis=0), np.max(R, axis=0)


def _effective_R(R, comp, hw):
    """van Vleck ``H_eff(R)`` on the extended R box (2D ribbon subset).

    Delegates the matrix-valued real-space convolution to
    :func:`floquet_soc.solvers.effective_hr.effective_real_space` -- the
    single implementation shared with the ``effective_hr`` export, so the
    edge solver and the exported ``effective_hr.dat`` cannot drift apart.
    ``comp`` carries photon components already divided by ndegen.
    """
    R = np.asarray(R, int)
    if np.any(R[:, 2] != 0):
        raise TopologyError(
            "effective-solver ribbons support 2D R sets only")
    from ..solvers.effective_hr import effective_real_space
    return effective_real_space(R, comp, hw)


def component_arrays(model, drive, solver, n_harm=3, pmax=None):
    """Per-``R`` Hamiltonian components for the requested solver.

    Returns ``dict(R, kind, comps, n_harm)`` with ``kind`` in
    ``{"plain", "photon"}``.  ``plain`` carries a single component 0 (the
    static or effective ``H(R)``); ``photon`` carries ``p = -pmax..pmax``
    (the Sambe chain).  All matrices are divided by ``ndegen``.
    """
    from ..drives.peierls import peierls_hr_components
    solver = (solver or "static").lower()
    if solver not in ("static", "effective", "sambe"):
        raise TopologyError(
            f"unknown solver {solver!r} (static/effective/sambe)")
    if solver == "static":
        R, H, ndegen = _hr_source(model)
        div = 1.0 if ndegen is None else np.asarray(ndegen, float)[:, None, None]
        return dict(R=R, kind="plain", comps={0: H / div}, n_harm=1)
    if pmax is None:
        pmax = n_harm
    hr = peierls_hr_components(model, drive, pmax=pmax)
    R = hr["Rlist"]
    nd = hr["ndegen"]
    div = 1.0 if nd is None else np.asarray(nd, float)[:, None, None]
    comp = {p: hp / div for p, hp in hr["Hp_R"].items()}
    if solver == "sambe":
        return dict(R=R, kind="photon", comps=comp, n_harm=n_harm)
    r2, h2 = _effective_R(R, comp, drive.hw)
    return dict(R=r2, kind="plain", comps={0: h2}, n_harm=1)


# ----------------------------------------------------------- chain builder
def _layer_shift(tau, a_perp):
    """Pairwise layer offset ``round((tau_b - tau_a).a / |a|^2)``, (nw, nw)."""
    a = np.asarray(a_perp, float)
    proj = np.asarray(tau, float) @ a
    proj /= float(np.dot(a, a))
    return np.rint(proj[None, :] - proj[:, None]).astype(int)


def _add_block(h0, hops, layer, mat, q, qq, nw, nh):
    """Add ``mat`` into photon block (q, qq); ``layer`` int or (nw,nw) ints.

    With a per-pair layer array the matrix is split by mask: pairs at
    offset 0 feed the on-site block ``h0``, the others feed ``hops``.
    """
    if np.ndim(layer) == 0:
        if int(layer) == 0:
            h0[q * nw:(q + 1) * nw, qq * nw:(qq + 1) * nw] += mat
            return
        entry = hops.setdefault(int(layer),
                                np.zeros((nw * nh, nw * nh), complex))
        entry[q * nw:(q + 1) * nw, qq * nw:(qq + 1) * nw] += mat
        return
    for offset in np.unique(layer):
        mask = layer == offset
        if offset == 0:
            h0[q * nw:(q + 1) * nw, qq * nw:(qq + 1) * nw] += mat * mask
            continue
        entry = hops.setdefault(int(offset),
                                np.zeros((nw * nh, nw * nh), complex))
        entry[q * nw:(q + 1) * nw, qq * nw:(qq + 1) * nw] += mat * mask


def build_chain(model, comps, k1, along, hw=0.0):
    """Chain Hamiltonian at 1D momentum ``k1`` (fractional, along ``along``).

    ``along`` is the **periodic** direction (``"a1"`` = keep k along a1,
    semi-infinite along a2).  Returns ``(h0, hops)``: ``hops`` maps the
    layer displacement to the coupling matrix (displacement 0 excluded),
    all of dimension ``nw * nh`` for photon chains.
    """
    along = (along or "a1").lower()
    if along not in ("a1", "a2"):
        raise TopologyError(f"edge.along must be a1/a2, got {along!r}")
    idx_k, idx_perp = (0, 1) if along == "a1" else (1, 0)
    lattice = np.asarray(model.lattice, float)
    tau = getattr(model, "tau", None)
    shift = None
    if tau is not None:
        shift = _layer_shift(tau, lattice[idx_perp])
    R = comps["R"]
    nw = model.nw
    photon = comps.get("kind") == "photon"
    nh = comps.get("n_harm", 1)
    h0 = np.zeros((nw * nh, nw * nh), complex)
    hops = {}
    for ir, rvec in enumerate(R):
        n1, n2 = int(rvec[idx_k]), int(rvec[idx_perp])
        if int(rvec[2]) != 0:
            continue
        phase = np.exp(2j * np.pi * k1 * n1)
        if shift is None:
            layer = n2
        else:
            layer = n2 + shift
        if photon:
            for p, hp in comps["comps"].items():
                if not np.any(hp[ir]):
                    continue
                for q in range(nh):
                    qq = q - p
                    if 0 <= qq < nh:
                        _add_block(h0, hops, layer, hp[ir] * phase,
                                   q, qq, nw, nh)
        else:
            _add_block(h0, hops, layer, comps["comps"][0][ir] * phase,
                       0, 0, nw, 1)
    if photon:
        for q in range(nh):
            m = q - nh // 2
            h0[q * nw:(q + 1) * nw, q * nw:(q + 1) * nw] += \
                m * hw * np.eye(nw)
    return h0, hops


# --------------------------------------------------------- reblock + GF
def prune_hops(h0, hops, rel_tol=1e-7):
    """Drop chain couplings below ``rel_tol`` of the largest matrix element.

    Wannier ``hr.dat`` R boxes carry long-range shells whose matrix elements
    are exponentially small; keeping them inflates the superlayer width
    (span x nw matrices) and the Sancho-Rubio cost by orders of magnitude
    with no measurable change in the edge spectral function.
    """
    scale = max(float(np.max(np.abs(h0))),
                max((float(np.max(np.abs(mat))) for mat in hops.values()),
                    default=0.0))
    cut = scale * rel_tol
    return {layer: mat for layer, mat in hops.items()
            if float(np.max(np.abs(mat))) > cut}, cut


def _reblock(h0, hops):
    """Group layers into superlayers so every coupling is nearest-neighbour.

    Returns ``(H0s, Ts)`` with ``Ts`` the coupling to the next superlayer.
    """
    span = max([0] + [abs(layer) for layer in hops])
    width = span + 1                       # superlayer covers layers 0..span
    n = h0.shape[0]
    count = width
    H0s = np.zeros((count * n, count * n), complex)
    for a in range(count):
        H0s[a * n:(a + 1) * n, a * n:(a + 1) * n] = h0
    for layer, mat in hops.items():
        for a in range(count):
            b = a + layer
            if 0 <= b < count:
                H0s[a * n:(a + 1) * n, b * n:(b + 1) * n] += mat
    Ts = np.zeros((count * n, count * n), complex)
    for layer, mat in hops.items():
        for a in range(count):
            b = a + layer - count
            if 0 <= b < count:
                Ts[a * n:(a + 1) * n, b * n:(b + 1) * n] += mat
    return H0s, Ts


def _surface_gf(h0s, ts, e, delta):
    """Sancho-Rubio surface Green's function ``g_s(E + i delta)``.

    Canonical decimation (Sancho et al., J. Phys. F 15, 851 (1985)): the
    bulk-renormalized ``eps_bulk`` drives the inverse ``g0`` at every step,
    the surface-renormalized ``eps_surf`` only accumulates ``alpha g0 beta``.
    """
    dim = h0s.shape[0]
    eye = np.eye(dim)
    z = e + 1j * delta
    eps_bulk = h0s.copy()
    eps_surf = h0s.copy()
    al = ts.copy()
    be = ts.conj().T.copy()
    for _ in range(N_ITER):
        ginv = np.linalg.inv(z * eye - eps_bulk)
        t1 = al @ ginv @ be
        t2 = be @ ginv @ al
        eps_surf = eps_surf + t1
        eps_bulk = eps_bulk + t1 + t2
        al = al @ ginv @ al
        be = be @ ginv @ be
        if np.max(np.abs(al)) + np.max(np.abs(be)) < TOL_GF:
            break
    return np.linalg.inv(z * eye - eps_surf)


def _surface_gf_batch(h0s, ts, e_grid, delta, surf, chunk=64):
    """Sancho-Rubio surface spectral function, batched over the energy grid.

    The per-energy decimation shares nothing between energies except the
    starting matrices, but batching turns the (nE, d, d) solves/matmuls into
    dense BLAS calls that are several times faster than the Python loop and
    leave no Python-level overhead.  ``chunk`` bounds the memory
    (nE x d x d complex blocks).
    """
    d = h0s.shape[0]
    eye = np.eye(d)
    A = np.zeros(len(e_grid))
    for start in range(0, len(e_grid), chunk):
        es = np.asarray(e_grid[start:start + chunk], float)
        z = (es + 1j * delta).reshape(-1, 1, 1)
        nE = len(es)
        eps_bulk = np.broadcast_to(h0s, (nE, d, d)).copy()
        eps_surf = eps_bulk.copy()
        al = np.broadcast_to(ts, (nE, d, d)).copy()
        be = np.broadcast_to(ts.conj().T, (nE, d, d)).copy()
        for _ in range(N_ITER):
            ginv = np.linalg.inv(z * eye - eps_bulk)
            t1 = al @ ginv @ be
            t2 = be @ ginv @ al
            eps_surf = eps_surf + t1
            eps_bulk = eps_bulk + t1 + t2
            al = al @ ginv @ al
            be = be @ ginv @ be
            if (np.abs(al).max() + np.abs(be).max()) < TOL_GF:
                break
        g = np.linalg.inv(z * eye - eps_surf)
        A[start:start + chunk] = -(1.0 / np.pi) * \
            np.imag(g[:, :surf, :surf].trace(axis1=1, axis2=2))
    return A


def edge_map(model, drive, solver, along, nk, emin, emax, nE, delta,
             n_harm=3, pmax=None):
    """Edge spectral function ``A(k1, E)`` of a semi-infinite nanoribbon.

    Returns dict ``k1`` (nk,), ``e`` (nE,), ``A`` (nk, nE), ``solver``,
    ``along``, ``block`` (surface block size) and the chain ``span``.
    """
    solver = (solver or "static").lower()
    if not hasattr(model, "HR") and not hasattr(model, "HR_full"):
        raise TopologyError(
            "edge states need a real-space model (wannier90 hr.dat); "
            "analytic models have no H(R)")
    comps = component_arrays(model, drive, solver, n_harm=n_harm,
                             pmax=pmax)
    nw = model.nw
    nh = comps.get("n_harm", 1)
    hw = getattr(drive, "hw", 0.0)
    k1 = np.linspace(0.0, 1.0, nk, endpoint=False)
    e_grid = np.linspace(emin, emax, nE)
    A = np.zeros((nk, nE))
    span = 0
    cut_log = 0.0
    for ik, kk in enumerate(k1):
        h0, hops = build_chain(model, comps, kk, along, hw=hw)
        hops, cut = prune_hops(h0, hops)
        cut_log = max(cut_log, cut)
        span = max([span] + [abs(layer) for layer in hops])
        h0s, ts = _reblock(h0, hops)
        surf = nw * nh
        A[ik, :] = _surface_gf_batch(h0s, ts, e_grid, delta, surf)
    return dict(k1=k1, e=e_grid, A=A, solver=solver, along=along,
                block=int(nw * nh), span=int(span), cut=cut_log)
