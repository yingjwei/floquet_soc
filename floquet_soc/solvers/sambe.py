# -*- coding: utf-8 -*-
"""Sambe Floquet Hamiltonian — independent cross-check of the
direct time-evolution solver.

Builds the extended-space Hamiltonian

    H_Sambe[m,n] = H_{m-n} + m hbar omega delta_{mn}

with the Fourier components H_p of H(k,t) obtained from
``evolution.hkt_components`` (Wannier: Bessel factorization; analytic:
numerical Fourier transform), then diagonalizes H_Sambe.  Its eigenvalues
folded into the first Floquet zone are the quasienergies (each physical value
appears once per photon replica).

This implementation deliberately shares only the H(k,t) definition with
``evolution.py`` and uses a completely different algorithm (extended-space
diagonalization instead of time-ordered evolution), so agreement between the
two is a meaningful numerical check.
"""
from __future__ import annotations

import numpy as np

from .evolution import hkt_components, floquet_modes, fold_quasienergy


def van_vleck_components(model, drive, k, pmax=3, n_step=400):
    """Fourier components H_p for first-order van Vleck, strictly at ``pmax``.

    ``pmax`` is the **sole** Bessel/Fourier truncation of H(k,t): the returned
    dictionary contains exactly ``p = -pmax..pmax`` (and the conjugate-symmetry
    diagnostics), with no coupling to ``m_sp`` / ``n_harm`` / ``n_step``.
    ``n_step`` is accepted for API compatibility; the components are computed
    exactly (Wannier Bessel) or on a dense internal grid (analytic).
    """
    p_max = max(0, int(pmax))
    comps = hkt_components(model, drive, k, pmax=p_max)
    Hp = {p: comps[p] for p in range(-p_max, p_max + 1) if p in comps}
    # Individual H_p (p != 0) are NOT Hermitian; the symmetry that must hold
    # by construction is H_p^dag = H_-p.  Measure that, not |H_p - H_p^dag|.
    herm = 0.0
    for p in range(0, p_max + 1):
        if p in Hp and -p in Hp:
            herm = max(herm, float(np.max(np.abs(Hp[p] - Hp[-p].conj().T))))
    Hp["conjugate_symmetry_max"] = herm
    Hp["herm_max"] = herm          # legacy key, now carries the real symmetry
    Hp["pmax"] = p_max
    return Hp


def fourier_components(model, drive, k, n_harm=3, n_step=400, pmax=None):
    """Fourier components H_p, p = -pmax..pmax, for the **Sambe** matrix.

    Sambe construction is deliberately independent of the van Vleck path:
    ``n_harm`` is the number of photon blocks in the extended Sambe space,
    ``sambe_matrix`` couples blocks with ``p = m-n`` up to ``2*n_harm``, so a
    converged Sambe matrix needs ``pmax >= 2*n_harm``.  This helper therefore
    keeps ``pmax = max(pmax, n_harm)`` (or ``2*n_harm`` from
    :func:`sambe_modes`) and must **not** be used for first-order van Vleck
    calculations; those call :func:`van_vleck_components` with the exact user
    ``pmax``.

    ``n_step`` is accepted for API compatibility; the components are computed
    exactly (Wannier Bessel) or on a dense internal grid (analytic).
    """
    p_eff = int(n_harm) if pmax is None else max(int(pmax), int(n_harm))
    return van_vleck_components(model, drive, k, pmax=p_eff, n_step=n_step)


def sambe_matrix(Hp, hw, n_harm):
    """Extended-space Sambe Hamiltonian, dimension nw*(2N+1)."""
    nw = Hp[0].shape[0]
    nh = 2 * n_harm + 1
    dim = nw * nh
    M = np.zeros((dim, dim), dtype=complex)
    for a in range(nh):
        m = a - n_harm
        for b in range(nh):
            n = b - n_harm
            p = m - n
            if p in Hp:
                M[a * nw:(a + 1) * nw, b * nw:(b + 1) * nw] = Hp[p]
        M[a * nw:(a + 1) * nw, a * nw:(a + 1) * nw] += m * hw * np.eye(nw)
    return M


def sambe_modes(model, drive, k, n_harm=3, n_step=400, pmax=None):
    """Diagonalize the Sambe Hamiltonian.

    Returns eigenvalues (unfolded), quasienergies folded to [-hw/2,hw/2),
    and the weight of each eigenvector in the m=0 photon sector.

    A complete Sambe matrix with ``m,n in [-M,M]`` contains blocks
    ``H_{m-n}`` with ``m-n`` up to ``2M``; the Fourier components are
    therefore evaluated to ``pmax = 2*n_harm`` by default (passing a smaller
    ``pmax`` is an explicit extra truncation and is reported in the result).
    """
    pmax_req = 2 * int(n_harm) if pmax is None else int(pmax)
    Hp = fourier_components(model, drive, k, n_harm=n_harm, n_step=n_step,
                            pmax=max(pmax_req, int(n_harm)))
    M = sambe_matrix(Hp, drive.hw, n_harm)
    from ..core.wannier import assert_hermitian
    assert_hermitian(M, rtol=1e-9, what="Sambe matrix")
    ev, vec = np.linalg.eigh(M)
    nw = model.nw
    folded = fold_quasienergy(ev, drive.hw)
    m0 = np.zeros(len(ev))
    m_edge = np.zeros(len(ev))
    nh = 2 * n_harm + 1
    c = n_harm * nw                       # m = 0 block offset
    for j in range(len(ev)):
        m0[j] = float(np.sum(np.abs(vec[c:c + nw, j]) ** 2))
    for a in (0, nh - 1):                 # outermost photon blocks
        sl = slice(a * nw, (a + 1) * nw)
        m_edge = np.maximum(
            m_edge, np.sum(np.abs(vec[sl, :]) ** 2, axis=0))
    return dict(eigenvalues=ev, quasienergies=folded, m0_weights=m0,
                edge_weights=m_edge, matrix=M, dim=len(ev), n_harm=n_harm,
                pmax=int(Hp.get("pmax", pmax_req)),
                pmax_requested=pmax_req,
                pmax_sufficient=bool(int(Hp.get("pmax", 0)) >= 2 * int(n_harm)),
                herm_max=Hp.get("herm_max", 0.0))


def _cluster_circular(eps, weights, hw, tol, edge_weights=None):
    """Cluster phases on the circle ``[-hw/2, hw/2)``.

    Returns a list of ``dict(center_ev, weight, spread_ev,
    edge_weight_mean)``; nearest-neighbour gaps ``<= tol`` are merged.
    """
    eps = np.asarray(eps, float)
    w = np.asarray(weights, float)
    edge = (np.zeros_like(w) if edge_weights is None
            else np.asarray(edge_weights, float))
    n = len(eps)
    if n == 0:
        return []
    folded = (eps + 0.5 * hw) % hw - 0.5 * hw
    order = np.argsort(folded)
    e = folded[order]
    w = w[order]
    edge = edge[order]
    gaps = np.diff(e)
    wrap_gap = (e[0] + hw) - e[-1]
    all_gaps = np.concatenate([gaps, [wrap_gap]])
    start = int(np.argmax(all_gaps)) + 1
    if start == n:
        start = 0
    idx = (np.arange(n) + start) % n
    groups, cur = [], [idx[0]]
    for j in range(1, n):
        a, b = idx[j - 1], idx[j]
        step = (e[b] - e[a]) % hw
        if step <= tol:
            cur.append(b)
        else:
            groups.append(cur)
            cur = [b]
    groups.append(cur)
    out = []
    for g in groups:
        ceps = e[g]
        cw = w[g]
        ang = 2.0 * np.pi * ceps / hw
        s = float(np.sum(cw * np.sin(ang)))
        c = float(np.sum(cw * np.cos(ang)))
        center = (np.arctan2(s, c) / (2.0 * np.pi) * hw + 0.5 * hw) % hw \
            - 0.5 * hw
        spread = float(np.max(_circular_dist(ceps, center, hw))) \
            if len(ceps) else 0.0
        wt = float(np.sum(cw))
        ew = (float(np.sum(cw * edge[g]) / wt) if wt > 0 else 0.0)
        out.append(dict(center_ev=float(center), weight=wt,
                        spread_ev=spread, edge_weight_mean=ew,
                        n_states=int(len(g))))
    return out


def _circular_dist(a, b, hw):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)) % hw
    return np.minimum(d, hw - d)


def match_sambe_quasienergies(ev_eps, sam, hw, *, n_phys=None,
                              tol=1.0e-3, cluster_tol=1.0e-3,
                              edge_weight_tol=0.05, weight_tol=0.05) -> dict:
    """Select physical Sambe branches and match them one-to-one to evolution.

    ``ev_eps`` are physical evolution quasienergies (``num_wann`` values) and
    ``sam`` is the result dict of :func:`sambe_modes` (extended space with
    photon replicas).  This helper reuses an already computed Sambe result --
    no extra diagonalization -- and:

    1. folds every Sambe eigenvalue into ``[-hw/2, hw/2)`` and clusters the
       values on the circle at ``cluster_tol`` (photon replicas of the same
       physical mode merge into one cluster);
    2. weights the Sambe clusters by the sum of their ``m = 0`` photon-sector
       weights, discarding dark clusters below ``1e-6`` and requiring each
       physical cluster weight to be an integer and the total weight to equal
       ``n_phys``;
    3. rejects the identification when physical weight sits on the outermost
       photon blocks (truncation ambiguity) or when distinct clusters are
       closer than ``cluster_tol``;
    4. matches the resulting physical-mode multisets to the evolution modes
       with a one-to-one optimal circular assignment (linear sum assignment,
       never a repeated nearest-neighbour lookup).

    ``status`` is ``MATCHED`` (reliable match, max mismatch <= ``tol``),
    ``MISMATCH`` (reliable one-to-one match, mismatch > ``tol``) or
    ``AMBIGUOUS_MODES`` (the physical-branch identification or mode count is
    unreliable; callers must treat the comparison as unverified).
    """
    ev_eps = np.asarray(ev_eps, float).ravel()
    hw = float(hw)
    if n_phys is None:
        n_phys = int(ev_eps.size)
    n_phys = int(n_phys)
    lam = np.asarray(sam["eigenvalues"], float)
    m0 = np.asarray(sam["m0_weights"], float)
    edge = np.asarray(sam.get("edge_weights", np.zeros_like(m0)), float)

    reasons = []
    ambiguous = False
    if not bool(sam.get("pmax_sufficient", True)):
        ambiguous = True
        reasons.append("Fourier truncation pmax < 2*n_harm")
    ev_clusters = _cluster_circular(ev_eps, np.ones(len(ev_eps)), hw,
                                    cluster_tol)
    sam_clusters_all = _cluster_circular(lam, m0, hw, cluster_tol,
                                         edge_weights=edge)
    # Clusters with numerically zero m=0 weight are edge/dark Sambe states
    # outside the physical subspace: they carry no physical spectral weight.
    negligible = 1.0e-6
    dark_clusters = [c for c in sam_clusters_all
                     if c["weight"] <= negligible]
    sam_clusters = [c for c in sam_clusters_all
                    if c["weight"] > negligible]
    for cl in sam_clusters:
        cl["edge_weight"] = float(cl.get("edge_weight_mean", 0.0))

    # Sambe cluster weights must be integer physical-mode multiplicities
    for cl in sam_clusters:
        wv = cl["weight"]
        nint = int(round(wv))
        if nint < 1 or abs(wv - nint) > weight_tol:
            ambiguous = True
            reasons.append(
                f"Sambe mode weight {wv:.3f} is not a positive integer "
                "(replica assignment ambiguous)")
        cl["multiplicity"] = max(1, nint)
        if cl["edge_weight"] > edge_weight_tol:
            ambiguous = True
            reasons.append(
                "physical Sambe weight reaches the outermost photon block "
                f"(edge weight {cl['edge_weight']:.3f} > {edge_weight_tol})")
    total_weight = float(np.sum([c["weight"] for c in sam_clusters]))
    if abs(total_weight - n_phys) > max(weight_tol * max(n_phys, 1), 1e-6):
        ambiguous = True
        reasons.append(f"Sambe physical weight sum {total_weight:.4f} does "
                       f"not equal num_wann={n_phys}")
    ev_modes = []
    for cl in ev_clusters:
        ev_modes.extend([cl["center_ev"]] * max(1, int(round(cl["weight"]))))
    sam_modes = []
    for cl in sam_clusters:
        sam_modes.extend([cl["center_ev"]] * int(cl["multiplicity"]))
    max_mismatch = float("inf")
    assignment = []
    if len(ev_modes) == len(sam_modes) == n_phys:
        from scipy.optimize import linear_sum_assignment
        a = np.asarray(ev_modes, float)
        b = np.asarray(sam_modes, float)
        dmat = _circular_dist(a[:, None], b[None, :], hw)
        rows, cols = linear_sum_assignment(dmat)
        max_mismatch = float(np.max(dmat[rows, cols])) if len(rows) else 0.0
        assignment = [dict(evolution_ev=float(a[r]), sambe_ev=float(b[c]),
                           distance_ev=float(dmat[r, c]))
                      for r, c in zip(rows, cols)]
    else:
        ambiguous = True
        reasons.append(f"mode count mismatch: evolution clusters yield "
                       f"{len(ev_modes)}, Sambe yields {len(sam_modes)}, "
                       f"expected {n_phys}")

    centers = [c["center_ev"] for c in sam_clusters]
    min_sep = float("inf")
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            min_sep = min(min_sep, float(_circular_dist(centers[i],
                                                       centers[j], hw)))
    if min_sep < cluster_tol:
        ambiguous = True
        reasons.append(f"distinct physical modes closer than cluster "
                       f"tolerance ({min_sep:.2e} eV)")

    if ambiguous:
        status = "AMBIGUOUS_MODES"
    elif max_mismatch <= tol:
        status = "MATCHED"
    else:
        status = "MISMATCH"
    return dict(
        status=status,
        validated=bool(status == "MATCHED" and not ambiguous),
        max_mismatch_ev=float(max_mismatch),
        match_tolerance_ev=float(tol),
        cluster_tolerance_ev=float(cluster_tol),
        n_modes_evolution=len(ev_modes), n_modes_sambe=len(sam_modes),
        expected_modes=int(n_phys),
        sambe_total_m0_weight=total_weight,
        min_cluster_separation_ev=(None if not np.isfinite(min_sep)
                                   else float(min_sep)),
        evolution_modes_ev=[float(x) for x in ev_modes],
        sambe_modes_ev=[float(x) for x in sam_modes],
        sambe_clusters=sam_clusters,
        sambe_dark_clusters=int(len(dark_clusters)),
        dark_cluster_weight=float(sum(c["weight"] for c in dark_clusters)),
        assignment=assignment,
        reasons=reasons,
        note=("quasienergy-spectrum agreement of two solvers is a numerical "
              "consistency check, not a validation of a physical gap"))


def compare_sambe_to_evolution(model, drive, k, *, n_harm=3,
                               n_step_sambe=400, n_step_evo=300,
                               pmax=None, pmax_components=None,
                               tol=1.0e-3, cluster_tol=1.0e-3,
                               edge_weight_tol=0.05,
                               weight_tol=0.05) -> dict:
    """Compare Sambe and time-evolution quasienergies modulo ``hbar*omega``.

    A naive one-sided nearest-quasienergy match ignores photon replicas,
    degeneracies and periodic wrapping, so it cannot certify that the same
    physical Floquet modes were found.  This routine runs both solvers and
    delegates to :func:`match_sambe_quasienergies`, which:

    1. folds every eigenvalue into ``[-hw/2, hw/2)`` and clusters values on
       the circle at ``cluster_tol``;
    2. weights Sambe eigenstates by their ``m = 0`` photon-sector weight (the
       sum of the replica weights of one physical mode is 1) and requires
       every cluster weight to be a near-integer with the right total;
    3. rejects the identification when physical weight sits on the outermost
       Sambe photon blocks (truncation ambiguity);
    4. matches the resulting physical-mode multisets with an optimal
       circular assignment and reports the maximum mismatch.

    ``status`` is ``"MATCHED"``, ``"MISMATCH"`` or ``"AMBIGUOUS_MODES"``.
    Even ``"MATCHED"`` only says that two independent solvers agree on the
    quasienergy spectrum; it is never taken as proof that a many-body gap is
    physically valid.
    """
    from .evolution import floquet_modes

    hw = float(drive.hw)
    evo = floquet_modes(model, drive, k, n_step=n_step_evo, pmax=pmax)
    ev_eps = np.asarray(evo["eps_u"], float)
    if pmax_components is None:
        pmax_components = max(int(pmax or 0), 2 * int(n_harm)) or None
    sam = sambe_modes(model, drive, k, n_harm=n_harm, n_step=n_step_sambe,
                      pmax=pmax_components)
    res = match_sambe_quasienergies(
        ev_eps, sam, hw, n_phys=int(model.nw), tol=tol,
        cluster_tol=cluster_tol, edge_weight_tol=edge_weight_tol,
        weight_tol=weight_tol)
    res.update(
        n_harm=int(n_harm), pmax=int(sam.get("pmax", 0)),
        pmax_sufficient=bool(sam.get("pmax_sufficient", True)),
        sambe=sam, evolution_eps=ev_eps)
    return res


def sambe_vs_evolution(model, drive, k, n_harm=3, n_step_sambe=400,
                       n_step_evo=300, pmax_evo=None, **kwargs):
    """Compare Sambe quasienergies with direct-evolution quasienergies.

    Thin wrapper around :func:`compare_sambe_to_evolution`; keeps the legacy
    ``max_mismatch`` / ``detail`` keys and adds the explicit ``status``.
    """
    res = compare_sambe_to_evolution(
        model, drive, k, n_harm=n_harm, n_step_sambe=n_step_sambe,
        n_step_evo=n_step_evo, pmax=pmax_evo, **kwargs)
    detail = [(a["evolution_ev"], a["sambe_ev"], a["distance_ev"])
              for a in res["assignment"]]
    return dict(max_mismatch=res["max_mismatch_ev"], detail=detail,
                status=res["status"], validated=res["validated"],
                comparison=res, sambe=res["sambe"],
                evolution_eps=np.sort(res["evolution_eps"]))
