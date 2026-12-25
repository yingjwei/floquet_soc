# -*- coding: utf-8 -*-
"""Tiered topology workflow: spend compute only where the physics needs it.

The five tiers follow the cost ladder used for the BiSb Floquet benchmark
(``docs/ROUND3_REPORT_2026-12-26.md``):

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
* The FHS sign convention is the one cross-checked against WannierTools
  ``wcc.dat`` winding on BiSb (C = +1 at A_F = 0.56, +2 at A_F = 0.60); it is
  algebraically identical to ``observables.topology.chern_plaq``.
"""
from __future__ import annotations

import time

import numpy as np

from ..observables.topology import mesh2d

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
def mesh_eigensystem(Hfn, nk):
    """Eigen-decompose ``H(k)`` on an ``nk x nk`` periodic mesh.

    Returns ``(kpts, evals, evecs)`` with ``evals[iy, ix, :]`` and
    ``evecs[iy, ix, :, n]``.  ``kpts`` is the flat mesh (row-major in
    ``(iy, ix)``), matching ``observables.topology.mesh2d``.
    """
    nk = int(nk)
    kpts = mesh2d((nk, nk))
    h0 = np.asarray(Hfn(kpts[0]), complex)
    nw = h0.shape[0]
    ev = np.empty((nk, nk, nw))
    vec = np.empty((nk, nk, nw, nw), complex)
    for ik, k in enumerate(kpts):
        iy, ix = divmod(ik, nk)
        A = np.asarray(Hfn(k), complex)
        A = 0.5 * (A + A.conj().T)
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
    """Vectorised Fukui-Hatsugai-Suzuki Chern number of the lowest ``n_occ`` bands.

    ``evecs`` has shape ``(nk, nk, nw, nw)`` indexed ``[iy, ix, :, band]``.
    """
    U = np.asarray(evecs)[..., :int(n_occ)]          # (ny, nx, nw, nocc)
    Ub = np.roll(U, -1, axis=1)                       # ix + 1
    Ud = np.roll(U, -1, axis=0)                       # iy + 1
    Uc = np.roll(Ud, -1, axis=1)                      # ix + 1, iy + 1
    L1 = np.einsum("ijkl,ijkm->ijlm", U.conj(), Ub)
    L2 = np.einsum("ijkl,ijkm->ijlm", Ub.conj(), Uc)
    L3 = np.einsum("ijkl,ijkm->ijlm", Uc.conj(), Ud)
    L4 = np.einsum("ijkl,ijkm->ijlm", Ud.conj(), U)
    detP = np.linalg.det(L1 @ L2 @ L3 @ L4)
    F = -np.angle(detP)
    return dict(chern=float(F.sum() / (2.0 * np.pi)),
                max_plaquette_deg=float(np.degrees(np.abs(F).max())),
                plaquette_map=F)


# ------------------------------------------------------------- mesh tiers
def _mesh_tier(Hfn, nk, n_occ, want_fhs):
    t0 = time.perf_counter()
    kpts, ev, vec = mesh_eigensystem(Hfn, nk)
    t_diag = time.perf_counter() - t0
    g = min_direct_gap(ev, n_occ)
    out = dict(tier_nk=int(nk), n_k=int(nk) * int(nk),
               elapsed_s=round(time.perf_counter() - t0, 3),
               diag_s=round(t_diag, 3),
               min_direct_gap_eV=g["gap"], min_gap_k=g["k_frac"],
               n_occ=int(n_occ))
    if want_fhs:
        t1 = time.perf_counter()
        f = fhs_chern(vec, n_occ)
        out.update(chern=f["chern"], fhs_max_plaquette_deg=f["max_plaquette_deg"],
                   fhs_s=round(time.perf_counter() - t1, 3))
    return out


def run_fast(Hfn, n_occ):
    """Tier 1: 15x15 van Vleck gap screening."""
    return _mesh_tier(Hfn, TIER_SPECS["fast"]["nk"], n_occ, False)


def run_standard(Hfn, n_occ):
    """Tier 2: 31x31 van Vleck gap / character scan."""
    return _mesh_tier(Hfn, TIER_SPECS["standard"]["nk"], n_occ, False)


def run_candidate(Hfn, n_occ, keep_states=False):
    """Tier 3: 61x61 van Vleck + FHS integer Chern number."""
    spec = TIER_SPECS["candidate"]
    t0 = time.perf_counter()
    kpts, ev, vec = mesh_eigensystem(Hfn, spec["nk"])
    g = min_direct_gap(ev, n_occ)
    f = fhs_chern(vec, n_occ)
    out = dict(tier_nk=spec["nk"], n_k=spec["nk"] ** 2,
               elapsed_s=round(time.perf_counter() - t0, 3),
               min_direct_gap_eV=g["gap"], min_gap_k=g["k_frac"],
               n_occ=int(n_occ), chern=f["chern"],
               fhs_max_plaquette_deg=f["max_plaquette_deg"])
    if keep_states:
        out["_evals"] = ev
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


def run_exact(model, drive, kpts, n_occ, n_harm=2, n_step=400,
              evo_steps=(100, 200), nw=None, pmax=None, evo_pmax=12):
    """Tier 5: independent Sambe / time-evolution check at a few key k points.

    For each k the van Vleck gap is compared with two exact quasienergy
    calculations:

    * **Sambe**: diagonalise the extended matrix with ``n_harm`` photon
      blocks; the physical states are the ``nw`` eigenstates with the largest
      m=0 weight (same rule as the Round-2 solver cross-check);
    * **time evolution**: quasienergies from ``floquet_modes`` (two step
      counts, to expose discretisation error).

    Sambe and evolution are also compared directly against one another
    (maximum quasienergy mismatch modulo ``hbar*omega``), which is a statement
    about the two exact solvers only and does not involve van Vleck.
    """
    from ..observables.topology import hamiltonian_fn
    from ..solvers.sambe import sambe_modes
    from ..solvers.evolution import floquet_modes

    if hasattr(model, "HR"):
        Hvv = hamiltonian_fn(model, drive, "van_vleck", n_harm=n_harm,
                             n_step=n_step)
    else:  # analytic model (no Wannier HR): compare against its static H(k)
        Hvv = lambda k: np.asarray(model.Hk(np.asarray(k, float)), complex)
    nw = int(model.nw if nw is None else nw)
    t0 = time.perf_counter()
    rows = []
    for k in kpts:
        k = np.asarray(k, float).reshape(3)
        ev_vv = np.linalg.eigvalsh(0.5 * (Hvv(k) + Hvv(k).conj().T))
        gap_vv = float(ev_vv[int(n_occ)] - ev_vv[int(n_occ) - 1])
        sam = sambe_modes(model, drive, k, n_harm=n_harm, n_step=n_step,
                          pmax=(max(2 * n_harm, 8) if pmax is None else pmax))
        w0 = sam["m0_weights"]
        sel = np.argsort(w0)[::-1][:nw]
        q_phys = np.sort(sam["quasienergies"][sel])
        gap_sam = float(q_phys[int(n_occ)] - q_phys[int(n_occ) - 1])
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
            k=[float(x) for x in k], gap_vv_eV=gap_vv,
            gap_sambe_eV=gap_sam,
            gap_evolution_eV=float(evo[int(n_occ)] - evo[int(n_occ) - 1]),
            sambe_min_m0_weight=float(w0[sel].min()),
            sambe_evolution_max_mismatch_eV=sam_evo,
            evolution_step_mismatch_eV=float(np.max(np.abs(evo_q[-1] - evo_q[0]))),
            sambe_dim=int(sam["dim"]),
            sambe_pmax_sufficient=bool(sam["pmax_sufficient"])))
    return dict(tier="exact", elapsed_s=round(time.perf_counter() - t0, 3),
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
