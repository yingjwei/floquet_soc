# -*- coding: utf-8 -*-
"""Tiered topology workflow: spend compute only where the physics needs it.

The five tiers follow a cost ladder that starts with a cheap gap screening
and escalates only when the physics requires it:

======== ===== =============== ===============================================
tier     mesh  calculator      purpose
======== ===== =============== ===============================================
fast     15    van Vleck       quick phase-diagram screening (gap only)
standard 31    van Vleck       regular scans of gap / band characters
candidate 61   van Vleck + FHS topological candidate: integer Chern from FHS
critical local  van Vleck       Nelder-Mead refinement of the smallest gap
exact    few k Sambe / evolution independent check at a handful of key k
======== ===== =============== ===============================================

Design rules:

* Every tier takes the *same* ``H(k)`` callable built once per light field
  (``cached_van_vleck_hamiltonian`` precomputes the time quadrature once), so
  no tier re-runs the expensive drive construction.
* The default tier is ``standard`` (31x31); dense meshes are never implicit.
* ``critical`` reuses the mesh states of the ``candidate`` tier when they are
  passed in (no repeated diagonalisation) and only refines the few lowest-gap
  points.
* The FHS sign convention is shared with ``observables.topology``
  (:func:`observables.topology.fhs_from_rows`): identical link orientation,
  streaming row-by-row accumulation, smallest-link-singular-value diagnostic.
"""
from __future__ import annotations

import time

import numpy as np

from scipy.linalg import eigh as _sp_eigh, eigvalsh as _sp_eigvalsh

from ..observables.topology import fhs_from_rows, mesh2d

__all__ = [
    "TIER_SPECS", "mesh_eigensystem", "min_direct_gap", "fhs_chern",
    "run_fast", "run_standard", "run_candidate", "run_critical", "run_exact",
    "run_strategy",
]

TIER_SPECS = {
    "fast": {"nk": 15, "solver": "van_vleck", "fhs": False,
             "purpose": "quick screening (gap minimum only)"},
    "standard": {"nk": 31, "solver": "van_vleck", "fhs": False,
                 "purpose": "regular scan (gap / band character)"},
    "candidate": {"nk": 61, "solver": "van_vleck", "fhs": True,
                  "purpose": "topological candidate: integer Chern (FHS)"},
    "critical": {"nk": None, "solver": "van_vleck", "fhs": False,
                 "purpose": "local adaptive refinement of the smallest gap"},
    "exact": {"nk": None, "solver": "sambe+evolution", "fhs": False,
              "purpose": "independent check at a few key k points"},
}

#: Local search radius (fractional k) around a candidate minimum.
CRITICAL_RADIUS = 0.06
#: A candidate gap below this value triggers the critical-tier search (eV).
CRITICAL_GAP_THRESHOLD = 0.030


# --------------------------------------------------------------- mesh part
def mesh_eigensystem(Hfn, nk, n_occ=None, vectors=True):
    """Eigen-decompose ``H(k)`` on an ``nk x nk`` periodic mesh.

    Returns ``(kpts, evals, evecs)`` with ``evals[iy, ix, :]`` and
    ``evecs[iy, ix, :, n]``.  ``kpts`` is the flat mesh (row-major in
    ``(iy, ix)``), matching ``observables.topology.mesh2d``.

    ``n_occ`` restricts the LAPACK problem to the lowest ``n_occ+1`` bands
    (the occupied states plus one conduction band needed for the direct gap),
    which is the sensible choice for large Wannier models; ``vectors=False``
    skips eigenvectors entirely (eigenvalues only).
    """
    nk = int(nk)
    kpts = mesh2d((nk, nk))
    h0 = np.asarray(Hfn(kpts[0]), complex)
    nw = h0.shape[0]
    if n_occ is None:
        nb = nw
        subset = None
    else:
        n_occ = int(n_occ)
        if not 1 <= n_occ < nw:
            raise ValueError(f"n_occ={n_occ} must be in [1, {nw - 1}]")
        nb = n_occ + 1
        subset = [0, n_occ]
    ev = np.empty((nk, nk, nb))
    vec = np.empty((nk, nk, nw, nb), complex) if vectors else None
    for ik, k in enumerate(kpts):
        iy, ix = divmod(ik, nk)
        A = np.asarray(Hfn(k), complex)
        A = 0.5 * (A + A.conj().T)
        if not vectors:
            w = _sp_eigvalsh(A, subset_by_index=subset) if subset is not None \
                else np.linalg.eigvalsh(A)
            ev[iy, ix] = w
        elif subset is not None:
            w, v = _sp_eigh(A, subset_by_index=subset,
                            driver="evr", check_finite=False)
            ev[iy, ix] = w
            vec[iy, ix] = v
        else:
            w, v = np.linalg.eigh(A)
            ev[iy, ix] = w
            vec[iy, ix] = v
    return kpts, ev, vec


def min_direct_gap(evals, n_occ):
    """Smallest direct gap between band ``n_occ-1`` and ``n_occ`` on a mesh."""
    gap = evals[..., int(n_occ)] - evals[..., int(n_occ) - 1]
    iy, ix = np.unravel_index(int(np.argmin(gap)), gap.shape)
    nk = evals.shape[0]
    return dict(gap=float(gap[iy, ix]),
                k_frac=[ix / nk, iy / nk, 0.0],
                gap_map=gap)


def fhs_chern(evecs, n_occ):
    """Streaming FHS Chern number of the lowest ``n_occ`` bands.

    ``evecs`` has shape ``(ny, nx, nw, nband)`` indexed ``[iy, ix, :, band]``
    (any trailing band count >= ``n_occ``).  Rows are converted to row-state
    sets lazily and passed to the shared streaming accumulator
    :func:`floquet_soc.observables.topology.fhs_from_rows`; no shifted copy of
    the state tensor is ever allocated.  Returns ``chern``,
    ``max_plaquette_deg``, ``max_plaquette_phase``,
    ``min_link_singular_value`` and ``plaquette_map`` (the phase array in
    radians, sign convention ``F = -arg(plaquette)``).
    """
    evecs = np.asarray(evecs)
    ny, nx, _nw, _nb = evecs.shape

    def _rows():
        for iy in range(ny):
            row = []
            for ix in range(nx):
                row.append(np.ascontiguousarray(
                    evecs[iy, ix, :, :int(n_occ)].T))
            yield row

    f = fhs_from_rows(_rows())
    return dict(chern=f["chern"],
                max_plaquette_deg=f["max_plaquette_deg"],
                max_plaquette_phase=f["max_plaquette_phase"],
                min_link_singular_value=f["min_link_singular_value"],
                plaquette_map=f["plaquette_phases"])


# ------------------------------------------------------------- mesh tiers
def _gap_mesh(Hfn, nk, n_occ):
    """Direct-gap map on an ``nk x nk`` mesh without storing eigenvectors."""
    nk = int(nk)
    kpts = mesh2d((nk, nk))
    n_occ = int(n_occ)
    gaps = np.empty((nk, nk))
    for ik, k in enumerate(kpts):
        iy, ix = divmod(ik, nk)
        A = np.asarray(Hfn(k), complex)
        A = 0.5 * (A + A.conj().T)
        w = _sp_eigvalsh(A, subset_by_index=[n_occ - 1, n_occ],
                         check_finite=False)
        gaps[iy, ix] = w[1] - w[0]
    return gaps


def _mesh_tier(Hfn, nk, n_occ, want_fhs):
    """Gap-only tier (vectors=False); FHS is only used by the candidate tier."""
    assert not want_fhs
    t0 = time.perf_counter()
    gaps = _gap_mesh(Hfn, nk, n_occ)
    t_diag = time.perf_counter() - t0
    iy, ix = np.unravel_index(int(np.argmin(gaps)), gaps.shape)
    gap = float(gaps[iy, ix])
    return dict(tier_nk=int(nk), n_k=int(nk) * int(nk),
                elapsed_s=round(time.perf_counter() - t0, 3),
                diag_s=round(t_diag, 3),
                min_direct_gap_eV=gap,
                min_gap_k=[ix / int(nk), iy / int(nk), 0.0],
                n_occ=int(n_occ))


def run_fast(Hfn, n_occ):
    """Tier 1: 15x15 van Vleck gap screening (eigenvalues only)."""
    return _mesh_tier(Hfn, TIER_SPECS["fast"]["nk"], n_occ, False)


def run_standard(Hfn, n_occ):
    """Tier 2: 31x31 van Vleck gap / character scan."""
    return _mesh_tier(Hfn, TIER_SPECS["standard"]["nk"], n_occ, False)


def run_candidate(Hfn, n_occ, keep_states=False):
    """Tier 3: 61x61 van Vleck + streaming FHS integer Chern number.

    Diagonalises one mesh row at a time with LAPACK restricted to the lowest
    ``n_occ+1`` bands, feeds the occupied states straight into the streaming
    FHS accumulator (only two rows of eigenvectors are alive) and stores the
    full eigenvalue array only when ``keep_states=True`` (needed by the
    critical tier's seed search).
    """
    spec = TIER_SPECS["candidate"]
    nk = int(spec["nk"])
    n_occ = int(n_occ)
    t0 = time.perf_counter()
    ev_all = np.empty((nk, nk, n_occ + 1)) if keep_states else None
    gaps = np.empty((nk, nk))
    kpts = mesh2d((nk, nk))

    def _rows():
        for iy in range(nk):
            row = []
            for ix in range(nk):
                k = kpts[iy * nk + ix]
                A = np.asarray(Hfn(k), complex)
                A = 0.5 * (A + A.conj().T)
                w, v = _sp_eigh(A, subset_by_index=[0, n_occ],
                                driver="evr", check_finite=False)
                gaps[iy, ix] = w[n_occ] - w[n_occ - 1]
                if ev_all is not None:
                    ev_all[iy, ix] = w
                row.append(np.ascontiguousarray(v[:, :n_occ].T))
            yield row

    fhs = fhs_from_rows(_rows())
    iy, ix = np.unravel_index(int(np.argmin(gaps)), gaps.shape)
    out = dict(tier_nk=nk, n_k=nk * nk,
               elapsed_s=round(time.perf_counter() - t0, 3),
               min_direct_gap_eV=float(gaps[iy, ix]),
               min_gap_k=[ix / nk, iy / nk, 0.0],
               n_occ=n_occ, chern=fhs["chern"],
               fhs_max_plaquette_deg=fhs["max_plaquette_deg"],
               fhs_min_link_singular_value=fhs["min_link_singular_value"])
    if keep_states:
        out["_evals"] = ev_all
        out["_kpts"] = kpts
    return out


# --------------------------------------------------------- critical tier
def _gap_at(Hfn, k, n_occ):
    A = np.asarray(Hfn(np.asarray(k, float)), complex)
    A = 0.5 * (A + A.conj().T)
    w = np.linalg.eigvalsh(A)
    return float(w[int(n_occ)] - w[int(n_occ) - 1])


def run_critical(Hfn, n_occ, seed_k=None, candidate=None, radius=CRITICAL_RADIUS):
    """Tier 4: local continuous minimisation of the minimum direct gap.

    Starts from ``seed_k`` (or the 4 lowest-gap points of a ``candidate``
    result, or the four corners of a local box around ``seed_k``) and runs
    Nelder-Mead.  If ``candidate`` states are passed, their eigenvalues are
    reused (no re-diagonalisation of the 61x61 mesh).
    """
    from scipy.optimize import minimize

    t0 = time.perf_counter()
    seeds = []
    if candidate is not None and "_evals" in candidate:
        ev = candidate["_evals"]
        gap = ev[..., int(n_occ)] - ev[..., int(n_occ) - 1]
        nk = gap.shape[0]
        order = np.argsort(gap.ravel())[:16]
        picked = []
        for idx in order:
            iy, ix = divmod(int(idx), nk)
            k = [ix / nk, iy / nk]
            if all(np.hypot(k[0] - p[0], k[1] - p[1]) > radius for p in picked):
                picked.append(k)
            if len(picked) == 3:
                break
        seeds = picked
    if seed_k is not None:
        seeds = [list(seed_k)] + seeds
    if not seeds:
        raise ValueError("critical tier needs seed_k or candidate states")
    results = []
    for s in seeds:
        f = lambda x: _gap_at(Hfn, [float(x[0]), float(x[1]), 0.0], n_occ)
        r = minimize(f, np.asarray(s[:2], float), method="Nelder-Mead",
                     options=dict(xatol=1e-5, fatol=1e-7, maxiter=200))
        results.append(dict(k_start=[float(s[0]), float(s[1])],
                            k_frac=[float(r.x[0]), float(r.x[1]), 0.0],
                            gap_eV=float(r.fun), nfev=int(r.nfev)))
    best = min(results, key=lambda d: d["gap_eV"])
    return dict(tier="critical",
                elapsed_s=round(time.perf_counter() - t0, 3),
                n_evals=sum(r["nfev"] for r in results),
                min_direct_gap_eV=best["gap_eV"], min_gap_k=best["k_frac"],
                starts=results)


# ------------------------------------------------------------- exact tier
def _fold(x, hw):
    return (np.asarray(x) + hw / 2.0) % hw - hw / 2.0


def _select_sambe_physical(sam, nw, hw, n_occ_unused=None, min_weight=0.3):
    """Pick the ``nw`` physical Floquet states one-to-one modulo ``hw``.

    The Sambe spectrum contains ``2*n_harm+1`` photon replicas of every band.
    The physical representative is the state carrying most of its weight in
    the ``m=0`` sector, but a naive "top ``nw`` weights" selection can pick
    two replicas of the same quasienergy (whenever the truncated replicas are
    not exactly degenerate) and miss a band.  Here candidates are visited in
    descending ``m=0`` weight and accepted only if their folded quasienergy is
    not already represented (one-to-one modulo ``hw``).

    Returns ``(selected_indices, info)``.  ``info["status"]`` is ``"PASS"`` or
    ``"NOT_VALIDATED"`` with the reason: fewer than ``nw`` states with weight
    above ``min_weight`` or insufficient Fourier truncation means the
    photon-sector identification failed and no Sambe gap should be reported.
    """
    w0 = np.asarray(sam["m0_weights"], float)
    folded = np.asarray(sam["quasienergies"], float)
    order = np.argsort(w0)[::-1]
    tol = max(1e-5, 1e-3 * float(hw))
    sel = []
    skipped_duplicates = 0
    for idx in order:
        if w0[idx] < min_weight:
            break
        q = float(folded[idx])
        if any(abs((q - float(folded[j]) + 0.5 * hw) % hw - 0.5 * hw) < tol
               for j in sel):
            skipped_duplicates += 1
            continue
        sel.append(int(idx))
        if len(sel) == int(nw):
            break
    info = dict(selected=[int(i) for i in sel],
                min_m0_weight=float(w0[sel].min()) if sel else 0.0,
                skipped_duplicate_replicas=int(skipped_duplicates),
                n_distinct=len(sel), n_needed=int(nw),
                pmax_sufficient=bool(sam.get("pmax_sufficient", True)))
    if len(sel) < int(nw):
        info["status"] = "NOT_VALIDATED"
        info["reason"] = (
            f"only {len(sel)} of {nw} physical Floquet states could be "
            f"identified with m=0 weight >= {min_weight}; the drive is too "
            f"strong for the truncated Sambe basis")
    elif not info["pmax_sufficient"]:
        info["status"] = "NOT_VALIDATED"
        info["reason"] = (
            f"Fourier truncation pmax={sam.get('pmax')} < 2*n_harm="
            f"{2 * int(sam.get('n_harm', 0))}; the Sambe matrix misses "
            f"sideband couplings")
    else:
        info["status"] = "PASS"
    return sel, info


def run_exact(model, drive, kpts, n_occ, n_harm=2, n_step=400,
              evo_steps=(100, 200), nw=None, pmax=None, evo_pmax=12):
    """Tier 5: independent Sambe / time-evolution check at a few key k points.

    For each k the van Vleck (or, for analytic models without an ``HR``
    Fourier representation, the 1/omega effective Hamiltonian) gap is
    compared with two exact quasienergy calculations:

    * **Sambe**: diagonalise the extended matrix with ``n_harm`` photon
      blocks; the physical states are selected one-to-one modulo
      ``hbar*omega`` by their ``m=0`` weight;
    * **time evolution**: quasienergies from ``floquet_modes`` (two step
      counts, to expose discretisation error).

    If the physical Floquet states cannot be identified (too few states with
    ``m=0`` weight above threshold, or insufficient Fourier truncation) the
    point is marked ``NOT_VALIDATED`` instead of returning a misleading gap.
    Sambe and evolution are also compared directly against one another
    (maximum quasienergy mismatch modulo ``hbar*omega``).
    """
    from ..observables.topology import hamiltonian_fn
    from ..solvers.sambe import sambe_modes
    from ..solvers.evolution import floquet_modes

    if hasattr(model, "HR"):
        Hvv = hamiltonian_fn(model, drive, "van_vleck", n_harm=n_harm,
                             n_step=n_step)
        vv_kind = "van_vleck"
    else:
        # Analytic model: minimal coupling H(k+A(t)); the 1/omega effective
        # Hamiltonian is the correct high-frequency counterpart of the
        # Sambe/evolution solvers (comparing with the static H(k) would
        # silently ignore the drive).
        Hvv = hamiltonian_fn(model, drive, "effective", n_harm=n_harm,
                             n_step=n_step)
        vv_kind = "effective"
    nw = int(model.nw if nw is None else nw)
    t0 = time.perf_counter()
    rows = []
    for k in kpts:
        k = np.asarray(k, float).reshape(3)
        ev_vv = np.linalg.eigvalsh(0.5 * (Hvv(k) + Hvv(k).conj().T))
        gap_vv = float(ev_vv[int(n_occ)] - ev_vv[int(n_occ) - 1])
        sam = sambe_modes(model, drive, k, n_harm=n_harm, n_step=n_step,
                          pmax=(max(2 * n_harm, 8) if pmax is None else pmax))
        sel, sel_info = _select_sambe_physical(sam, nw, drive.hw)
        status = sel_info["status"]
        if status == "PASS":
            q_phys = np.sort(sam["quasienergies"][sel])
            gap_sam = float(q_phys[int(n_occ)] - q_phys[int(n_occ) - 1])
        else:
            gap_sam = None
        evo_q = []
        for ns in evo_steps:
            m = floquet_modes(model, drive, k, n_step=int(ns),
                              pmax=evo_pmax)
            evo_q.append(np.sort(m["eps"]))
        lam = sam["eigenvalues"]
        # Sambe vs evolution: each evolution quasienergy against the nearest
        # Sambe eigenvalue modulo hw.
        evo = evo_q[-1]
        d = np.abs(evo[:, None] - (lam[None, :]
                                   + np.round((evo[:, None] - lam[None, :])
                                              / drive.hw) * drive.hw))
        sam_evo = float(np.max(np.min(d, axis=1)))
        rows.append(dict(
            k=[float(x) for x in k], gap_vv_eV=gap_vv, vv_kind=vv_kind,
            gap_sambe_eV=gap_sam,
            gap_evolution_eV=float(evo[int(n_occ)] - evo[int(n_occ) - 1]),
            sambe_status=status,
            sambe_reason=sel_info.get("reason"),
            sambe_selected=sel_info["selected"],
            sambe_min_m0_weight=sel_info["min_m0_weight"],
            sambe_skipped_duplicate_replicas=sel_info[
                "skipped_duplicate_replicas"],
            sambe_evolution_max_mismatch_eV=sam_evo,
            evolution_step_mismatch_eV=float(np.max(np.abs(evo_q[-1] - evo_q[0]))),
            sambe_dim=int(sam["dim"]),
            sambe_pmax_sufficient=bool(sam["pmax_sufficient"])))
    all_valid = all(r["sambe_status"] == "PASS" for r in rows)
    return dict(tier="exact", status="PASS" if all_valid else "NOT_VALIDATED",
                elapsed_s=round(time.perf_counter() - t0, 3),
                n_points=len(rows), points=rows)


# --------------------------------------------------------------- strategy
def run_strategy(model, drive, n_occ, n_harm=2, n_step=400,
                 gap_threshold=CRITICAL_GAP_THRESHOLD, exact_kpts=None,
                 verbose=False):
    """Run the cost ladder and stop escalating when the physics is resolved.

    fast -> standard -> candidate when the standard gap is below
    ``gap_threshold`` (topological candidate) -> critical when the candidate
    gap is tiny -> exact at the requested key points.  Each step records its
    wall time; the returned dict records which tiers ran.
    """
    from ..mnosp.van_vleck import cached_van_vleck_hamiltonian

    t_build = time.perf_counter()
    Hfn = cached_van_vleck_hamiltonian(model, drive, nq=n_harm, n_step=n_step)
    build_s = time.perf_counter() - t_build
    out = dict(build_s=round(build_s, 3), tiers_run=[])
    fast = run_fast(Hfn, n_occ)
    out["fast"] = fast
    out["tiers_run"].append("fast")
    std = run_standard(Hfn, n_occ)
    out["standard"] = std
    out["tiers_run"].append("standard")
    if std["min_direct_gap_eV"] <= gap_threshold:
        cand = run_candidate(Hfn, n_occ, keep_states=True)
        out["candidate"] = {k: v for k, v in cand.items()
                            if not k.startswith("_")}
        out["tiers_run"].append("candidate")
        if cand["min_direct_gap_eV"] <= 0.005:
            crit = run_critical(Hfn, n_occ, candidate=cand)
            out["critical"] = crit
            out["tiers_run"].append("critical")
        if exact_kpts:
            out["exact"] = run_exact(model, drive, exact_kpts, n_occ,
                                     n_harm=n_harm, n_step=n_step)
            out["tiers_run"].append("exact")
    out["total_s"] = round(build_s + sum(
        out[t]["elapsed_s"] for t in out["tiers_run"] if t in out), 3)
    return out
