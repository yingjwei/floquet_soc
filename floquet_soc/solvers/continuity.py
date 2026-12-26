# -*- coding: utf-8 -*-
"""Floquet state identity: overlap matching, tracking and diagnostics.

A solver returns, at each ``k`` (or each drive parameter), an **unordered** set
of Floquet modes: quasienergies are defined modulo ``hbar*omega`` and the
eigenvector columns come out in an arbitrary (Schur) order.  A physical band or
multiplet therefore exists only after two steps:

1. **identity** — follow each state across the parameter by the **global**
   eigenvector-overlap assignment ``|<psi_prev|psi_cur>|`` (Hungarian
   assignment with duplicate-match detection, or a greedy fallback that keeps
   an explicit used-column mask; never an independent per-band argmax);
2. **unfolding** — remove the ``+/- hbar*omega`` jumps caused by folding the
   quasienergy into the first Floquet zone.

For degenerate multiplets the individual basis inside the multiplet is
arbitrary; :func:`match_states` therefore matches the *subspace* and reports
the smallest singular value of the subspace overlap block as its confidence
instead of pretending individual vectors are meaningful.

Three layers live here:

``match_modes`` / ``match_states``
    One step-to-step assignment.  ``match_modes`` keeps the historical
    ``(perm, mean_overlap)`` return; ``match_states`` returns the full
    diagnostics (per-state overlap, assignment margin, subspace matches,
    duplicate-match repair, ``BAND_TRACKING_AMBIGUOUS`` flag).
``track_states``
    Follow states along an ordered sequence of ``floquet_modes`` outputs (e.g.
    a k path) using :func:`match_states`, carrying the diagnostics along.
``track_field_continuation``
    The physics-meaningful reference for a gapped material: start from the
    **zero-field** static eigenstates at ``k`` and turn the field on
    continuously (``gamma = 0 -> gamma_target``) so every Floquet state keeps
    the identity of one static band.  Photon replicas (dominant Fourier
    harmonic ``m != 0`` from ``wspec``) are labelled separately by
    :func:`classify_floquet_modes`.  Folded quasienergies are never sorted
    across parameter points to decide occupancy or gaps.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "match_modes",
    "match_states",
    "track_states",
    "track_field_continuation",
    "classify_floquet_modes",
    "unfold_quasienergies",
    "select_window_states",
]

_AMBIGUOUS = "BAND_TRACKING_AMBIGUOUS"


# --------------------------------------------------------------- assignment
def _greedy_perm(M: np.ndarray) -> np.ndarray:
    """Fallback bijection: row-order greedy argmax with a used-column mask.

    Every column can be taken at most once (the used entries are set to -1,
    below any overlap); duplicates are therefore impossible even though the
    assignment is not globally optimal.  Prefer the Hungarian path.
    """
    n = M.shape[0]
    perm = np.empty(n, dtype=int)
    taken = np.zeros(n, dtype=bool)
    for a in range(n):
        score = M[a].copy()
        score[taken] = -1.0
        b = int(np.argmax(score))
        perm[a] = b
        taken[b] = True
    return perm


def _hungarian_perm(M: np.ndarray) -> np.ndarray:
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-M)
    perm = np.empty(M.shape[0], dtype=int)
    perm[rows] = cols
    return perm


def _normalize_cols(V: np.ndarray) -> np.ndarray:
    V = np.asarray(V, complex)
    nrm = np.linalg.norm(V, axis=0)
    nrm = np.where(nrm > 0, nrm, 1.0)
    return V / nrm[None, :]


def _duplicate_entries(perm: np.ndarray, n: int) -> list:
    """Columns used more than once (or out of range) by ``perm``."""
    out = []
    seen = {}
    for a, b in enumerate(np.asarray(perm, int).tolist()):
        if b < 0 or b >= n:
            out.append(dict(state=int(a), column=int(b), reason="out_of_range"))
            continue
        if b in seen:
            out.append(dict(state=int(a), column=int(b),
                            also_state=int(seen[b]), reason="duplicate_column"))
        else:
            seen[b] = int(a)
    return out


def _repair_perm(perm: np.ndarray, M: np.ndarray, n: int) -> np.ndarray:
    """Repair a non-bijective assignment greedily (columns taken once)."""
    perm = np.asarray(perm, int).copy()
    used = {}
    for a in range(n):
        b = int(perm[a])
        if 0 <= b < n and b not in used:
            used[b] = a
        else:
            perm[a] = -1
    for a in range(n):
        if perm[a] >= 0:
            continue
        score = M[a].copy()
        for b in used:
            score[b] = -1.0
        b = int(np.argmax(score))
        perm[a] = b
        used[b] = a
    return perm


def _energy_clusters(eps, tol):
    """Index groups whose energies differ by <= ``tol`` (sorted linkage)."""
    eps = np.asarray(eps, float)
    n = len(eps)
    if n == 0:
        return []
    order = np.argsort(eps)
    groups, cur = [], [int(order[0])]
    for idx in order[1:]:
        if abs(float(eps[idx]) - float(eps[cur[-1]])) <= tol:
            cur.append(int(idx))
        else:
            groups.append(sorted(cur))
            cur = [int(idx)]
    groups.append(sorted(cur))
    return groups


def match_states(prev_evec, cur_evec, *, prev_eps=None, cur_eps=None,
                 method: str = "exact", min_overlap: float = 0.5,
                 margin: float = 0.05, degenerate_tol: float = 1e-3,
                 fold_period: float | None = None) -> dict:
    """Globally match current columns to previous states with diagnostics.

    Parameters
    ----------
    prev_evec, cur_evec : (n, n) complex arrays
        Orthonormal eigenvector columns at the previous / current parameter.
    prev_eps, cur_eps : (n,) energies, optional
        If given, states closer than ``degenerate_tol`` are grouped into
        multiplets and matched as subspaces (the individual basis inside a
        multiplet is arbitrary).  ``fold_period`` wraps the energy difference
        (pass ``hw`` for folded quasienergies).
    method : {"exact", "greedy"}
        ``exact`` = Hungarian global assignment; ``greedy`` = per-row argmax
        with used-column mask (O(n^2) fallback, flagged in the result).
    min_overlap : float
        Confidence threshold for the matched overlap (subspace singular value
        for multiplets).
    margin : float
        Required lead of the chosen partner over the second-best candidate.
        A state whose best two candidates differ by less than this is
        ambiguous (typically a near-degenerate or resonant pair).

    Returns
    -------
    dict with ``perm`` (``perm[a]`` = current column continuing previous state
    ``a``), ``overlap`` (matched |<prev_a|cur_perm[a]>|), ``mean_overlap``,
    ``min_overlap``, ``margin`` (per state; ``nan`` inside multiplets),
    ``confidence`` (overlap, or multiplet subspace singular value),
    ``ambiguous_mask``, ``ambiguous_states`` (1-based state indices),
    ``subspace_matches``, ``degenerate_states``, ``duplicate_matches``,
    ``duplicates_repaired``, ``algorithm`` and ``status``
    (``"OK"`` or ``"BAND_TRACKING_AMBIGUOUS"``).
    """
    P = _normalize_cols(prev_evec)
    C = _normalize_cols(cur_evec)
    n = P.shape[1]
    if C.shape != P.shape:
        raise ValueError(f"match_states: dimension mismatch "
                         f"{P.shape} vs {C.shape}")
    if n == 0:
        return dict(perm=np.zeros(0, int), overlap=np.zeros(0),
                    mean_overlap=1.0, min_overlap=1.0, margin=np.zeros(0),
                    confidence=np.zeros(0), ambiguous_mask=np.zeros(0, bool),
                    ambiguous_states=[], subspace_matches=[],
                    degenerate_states=[], duplicate_matches=[],
                    duplicates_repaired=False, algorithm=method,
                    status="OK")
    M = np.abs(P.conj().T @ C)
    M = np.clip(M, 0.0, 1.0)
    alg = "greedy" if (method == "greedy" or n == 1) else "exact"
    if alg == "greedy":
        perm = _greedy_perm(M)
    else:
        perm = _hungarian_perm(M)
    dups = _duplicate_entries(perm, n)
    repaired = False
    if dups:
        perm = _repair_perm(perm, M, n)
        repaired = True
        dups = _duplicate_entries(perm, n)

    overlap = M[np.arange(n), perm]
    confidence = overlap.copy()
    margin_arr = np.full(n, np.nan)
    is_deg = np.zeros(n, bool)
    subspace_matches = []
    ambiguous = np.zeros(n, bool)

    # second-best candidate per state, excluding the matched column
    M2 = M.copy()
    M2[np.arange(n), perm] = -1.0
    second = np.max(M2, axis=1) if n > 1 else np.zeros(n)
    margin_arr = overlap - second
    ambiguous |= (overlap < float(min_overlap)) | (margin_arr < float(margin))

    # degenerate multiplets: match subspaces, use singular values
    if prev_eps is not None and cur_eps is not None:
        pe = np.asarray(prev_eps, float)
        ce = np.asarray(cur_eps, float)
        if pe.shape == (n,) and ce.shape == (n,):
            pcl = _energy_clusters(pe, degenerate_tol)
            ccl = _energy_clusters(ce, degenerate_tol)

            def _label(groups):
                lab = np.full(n, -1, int)
                for gi, g in enumerate(groups):
                    for idx in g:
                        lab[idx] = gi
                return lab
            plab, clab = _label(pcl), _label(ccl)
            for gi, grp in enumerate(pcl):
                if len(grp) < 2:
                    continue
                partners = [int(perm[a]) for a in grp]
                tgt_clusters = {int(clab[b]) for b in partners}
                entry = dict(prev_cluster=[int(a) + 1 for a in grp],
                             cur_cluster=[int(b) + 1 for b in sorted(partners)],
                             n_states=len(grp))
                if len(tgt_clusters) == 1:
                    cg = ccl[int(next(iter(tgt_clusters)))]
                    entry["cur_cluster_size"] = len(cg)
                    A = P[:, grp]
                    B = C[:, sorted(partners)]
                    if A.shape == B.shape:
                        sv = np.linalg.svd(A.conj().T @ B,
                                           compute_uv=False)
                        conf = float(np.min(sv))
                        entry["subspace_min_singular_value"] = conf
                        entry["subspace_singular_values"] = [
                            float(x) for x in sv]
                        entry["dimension_match"] = True
                        for a in grp:
                            is_deg[a] = True
                            confidence[a] = conf
                            margin_arr[a] = np.nan
                            ambiguous[a] = conf < float(min_overlap)
                    else:
                        entry["dimension_match"] = False
                        ambiguous[grp] = True
                else:
                    entry["dimension_match"] = False
                    entry["split_across_multiplets"] = True
                    ambiguous[grp] = True
                subspace_matches.append(entry)

    amb_idx = np.where(ambiguous)[0]
    return dict(
        perm=perm, overlap=overlap, mean_overlap=float(np.mean(overlap)),
        min_overlap=float(np.min(overlap)), margin=margin_arr,
        confidence=confidence, ambiguous_mask=ambiguous,
        ambiguous_states=[int(a) + 1 for a in amb_idx],
        second_best=second, subspace_matches=subspace_matches,
        degenerate_states=[int(a) + 1 for a in np.where(is_deg)[0]],
        duplicate_matches=dups, duplicates_repaired=bool(repaired),
        algorithm=alg, status=(_AMBIGUOUS if amb_idx.size else "OK"),
    )


def match_modes(prev_evec, cur_evec, method: str = "exact"):
    """Match current eigenvector columns to previous ones by maximal overlap.

    Returns ``(perm, mean_overlap)`` where ``perm[a]`` is the current column
    matched to previous state ``a`` and ``mean_overlap`` is the mean of the
    matched ``|<prev_a|cur_perm[a]>|``.  This is a thin wrapper around
    :func:`match_states` (global Hungarian assignment, duplicate detection);
    use :func:`match_states` when per-state confidence is needed.
    """
    res = match_states(prev_evec, cur_evec, method=method)
    return res["perm"], res["mean_overlap"]


# ---------------------------------------------------------------- unfolding
def unfold_quasienergies(eps_tracked, hw):
    """Remove ``+/- hw`` jumps from folded, state-tracked quasienergies.

    ``eps_tracked`` has shape ``(n, nw)``: one row per parameter point and one
    column per tracked state.  Returns the same shape, continuous in the
    parameter (each column may leave the first Floquet zone).
    """
    eps = np.asarray(eps_tracked, float)
    out = np.empty_like(eps)
    out[0] = eps[0]
    # Per step, pick the representative of eps[i] closest to the previous
    # continuous value: out[i] = eps[i] + hw*round((out[i-1]-eps[i])/hw).
    # Do NOT accumulate an offset from eps[i]-out[i-1]: out already carries
    # the previous offset and the correction would be counted twice, making
    # the trace diverge after the first zone-boundary crossing.
    for i in range(1, len(eps)):
        out[i] = eps[i] + hw * np.rint((out[i - 1] - eps[i]) / hw)
    return out


# ------------------------------------------------------------------ tracking
def track_states(modes, hw, method: str = "exact", *,
                 min_overlap: float = 0.5, margin: float = 0.05,
                 degenerate_tol: float = 1e-3):
    """Track Floquet states along an ordered sequence of ``floquet_modes``.

    Parameters
    ----------
    modes : sequence of dict
        Output of :func:`floquet_soc.solvers.evolution.floquet_modes`, in the
        order of the parameter path (k path, gamma sweep, ...).
    hw : float
        Photon energy used for unfolding.
    method : {"exact", "greedy"}
        Passed to :func:`match_states`.
    min_overlap, margin, degenerate_tol
        Matching thresholds; :class:`~floquet_soc.solvers.validity.
        ValidityThresholds.tracking_min_overlap/margin` are the defaults used
        by callers.

    Returns
    -------
    dict with, for every row = parameter point and column = tracked state:
        ``eps`` (folded, first Floquet zone), ``eps_unwrapped`` (continuous),
        ``Ebar``, ``evec`` (shape ``(n, nw, nw)``), and per point
        ``overlap`` (mean matched overlap, 1.0 at the first point),
        ``min_overlap``, ``min_confidence``, ``ambiguous`` (bool),
        ``ambiguous_states`` (1-based per point), plus the full match
        diagnostics per step (``matches``), ``duplicate_matches`` merged,
        ``subspace_matches`` merged, ``reordered_states`` (tracked states
        whose energy rank changed relative to the previous point) and the
        overall ``status`` (``"OK"`` / ``"BAND_TRACKING_AMBIGUOUS"``).

    The initial column order is ``argsort(eps_u)`` at the first point; every
    later point is the continuation of that order.  Energy sorting is never
    used to re-identify a state after the first point.
    """
    modes = list(modes)
    if not modes:
        raise ValueError("track_states: empty mode sequence")
    nk = len(modes)
    nw = int(np.asarray(modes[0]["evec"]).shape[1])
    eps = np.empty((nk, nw))
    Ebar = np.empty((nk, nw))
    evec = np.empty((nk, nw, nw), complex)
    perm_hist = np.empty((nk, nw), dtype=int)
    overlap = np.ones(nk)
    min_ov = np.ones(nk)
    min_conf = np.ones(nk)
    ambiguous = np.zeros(nk, bool)
    ambiguous_states = [[] for _ in range(nk)]
    matches = [None] * nk
    reordered = [[] for _ in range(nk)]
    dup_all, sub_all = [], []
    prev = None
    prev_eps = None
    prev_eps_folded = None
    for i, fl in enumerate(modes):
        ev = _normalize_cols(fl["evec"])
        ep = np.asarray(fl["eps_u"], float)
        eb = np.asarray(fl["Ebar"], float)
        if prev is None:
            perm = np.argsort(ep)
            perm_hist[i] = perm
            ms = None
        else:
            ms = match_states(
                prev, ev, prev_eps=prev_eps, cur_eps=eb,
                method=method, min_overlap=min_overlap, margin=margin,
                degenerate_tol=degenerate_tol)
            perm = ms["perm"]
            perm_hist[i] = perm
            overlap[i] = ms["mean_overlap"]
            min_ov[i] = ms["min_overlap"]
            min_conf[i] = float(np.min(ms["confidence"]))
            ambiguous[i] = bool(ms["ambiguous_mask"].any())
            ambiguous_states[i] = list(ms["ambiguous_states"])
            dup_all.extend(ms["duplicate_matches"])
            sub_all.extend(ms["subspace_matches"])
            matches[i] = dict(
                algorithm=ms["algorithm"], status=ms["status"],
                duplicate_matches=ms["duplicate_matches"],
                duplicates_repaired=ms["duplicates_repaired"],
                mean_overlap=ms["mean_overlap"],
                min_overlap=ms["min_overlap"],
                min_confidence=float(np.min(ms["confidence"])),
                margin=[None if not np.isfinite(x) else float(x)
                        for x in ms["margin"]],
                ambiguous_states=list(ms["ambiguous_states"]),
                subspace_matches=ms["subspace_matches"],
                degenerate_states=list(ms["degenerate_states"]))
            # energy order of tracked states: record which tracked states
            # changed their energy rank relative to the previous point
            r_prev = np.argsort(prev_eps_folded, kind="stable")
            r_cur = np.argsort(ep[perm], kind="stable")
            rank_prev = np.empty(nw, int)
            rank_prev[r_prev] = np.arange(nw)
            rank_cur = np.empty(nw, int)
            rank_cur[r_cur] = np.arange(nw)
            reordered[i] = [int(a) + 1 for a in
                            np.where(rank_cur != rank_prev)[0]]
        eps[i] = ep[perm]
        Ebar[i] = eb[perm]
        evec[i] = ev[:, perm]
        prev = evec[i]
        prev_eps = Ebar[i]
        prev_eps_folded = eps[i]
        _ = ep
    status = _AMBIGUOUS if (ambiguous.any() or dup_all) else "OK"
    return dict(eps=eps, eps_unwrapped=unfold_quasienergies(eps, hw),
                Ebar=Ebar, evec=evec, perm=perm_hist, overlap=overlap,
                min_overlap=min_ov, min_confidence=min_conf,
                ambiguous=ambiguous, ambiguous_states=ambiguous_states,
                matches=matches, duplicate_matches=dup_all,
                subspace_matches=sub_all, reordered_states=reordered,
                status=status)


# ------------------------------------------------- photon replica labelling
def classify_floquet_modes(fl, perm=None, *, static_eps=None, hw=None,
                           wmain_min: float = 0.5,
                           w0_min: float = 0.25) -> dict:
    """Identify physical Floquet branches vs photon-shifted replicas.

    In the extended (Sambe) picture every Floquet mode has a harmonic ladder
    ``m``; the dominant harmonic ``m_dom`` of a state places its spectral
    weight at the extended energy ``E_dom = eps - m_dom * hbar*omega`` (the
    module convention ``E_bar = eps - hw * sum_m m w_m``).  A state that
    continues zero-field band ``E_static`` of the same index has the parent
    harmonic ``m_parent = round((eps - E_static)/hw)``.  It is labelled
    **physical** when its dominant harmonic equals the parent harmonic
    (``m_dom == m_parent``) and ``w_main >= wmain_min``; otherwise its
    dominant weight sits in a different harmonic sector and it is labelled
    ``photon_replica`` (a photon-shifted copy dominating the state).

    Without ``static_eps``/``hw`` the zero-energy reference is used
    (``physical iff m_dom == 0``); callers that know the zero-field parent
    energies should pass ``static_eps`` to make the label reference-free.
    ``mixed`` flags states with ``w_main >= wmain_min`` but ``w0 < w0_min``
    (weak weight in the naive m=0 component).
    """
    if "wspec" not in fl:
        raise ValueError("classify_floquet_modes needs floquet_modes(..., "
                         "want_wspec=True)")
    ws = fl["wspec"]
    order = np.arange(len(ws["w0"])) if perm is None else np.asarray(perm, int)
    m_dom = np.asarray(ws["m_dom"], int)[order]
    w0 = np.asarray(ws["w0"], float)[order]
    w_main = np.asarray(ws["w_main"], float)[order]
    w_sum = np.asarray(ws["w_sum"], float)[order]
    eps = np.asarray(fl["eps_u"], float)[order]
    if static_eps is not None and hw is not None:
        est = np.asarray(static_eps, float)
        m_parent = np.rint((eps - est) / float(hw)).astype(int)
        dom_energy = eps - m_dom * float(hw)
        physical = (m_dom == m_parent) & (w_main >= float(wmain_min))
        rule = ("physical iff dominant harmonic m_dom equals the parent "
                "harmonic round((eps - E_static)/hw) and w_main >= "
                "wmain_min; otherwise photon replica")
    else:
        m_parent = np.zeros_like(m_dom)
        dom_energy = eps - m_dom * (float(hw) if hw else 0.0)
        physical = (m_dom == 0) & (w_main >= float(wmain_min))
        rule = ("physical iff dominant harmonic m_dom == 0 and w_main >= "
                "wmain_min (zero-energy reference; pass static_eps for the "
                "parent-referenced definition)")
    mixed = (w_main >= float(wmain_min)) & (w0 < float(w0_min)) & physical
    labels = ["physical" if p else "photon_replica" for p in physical]
    return dict(
        physical_mask=physical, replica_mask=~physical, mixed_mask=mixed,
        labels=labels, m_dom=m_dom, m_parent_harmonic=m_parent,
        dominant_extended_energy_ev=dom_energy,
        w0=w0, w_main=w_main, w_sum=w_sum,
        n_physical=int(physical.sum()), n_replica=int((~physical).sum()),
        thresholds=dict(wmain_min=float(wmain_min), w0_min=float(w0_min)),
        rule=rule)


def _drive_with_gamma(drive, gamma: float):
    """Same drive parameters with a different amplitude ``gamma``."""
    from ..drives.peierls import Drive
    return Drive(hw=drive.hw, gamma=float(gamma), a_ref=drive.a_ref,
                 polarization=drive.polarization, e1=drive.e1, e2=drive.e2,
                 phi=drive.phi,
                 ellipticity=(drive.ratio if drive.polarization == "elliptical"
                               else None),
                 sign=drive.sign)


def track_field_continuation(model, drive, k, *, n_fields: int = 4,
                             field_schedule=None, n_step: int = 150,
                             m_sp: int = 16, pmax: int | None = None,
                             thresholds=None, method: str = "exact",
                             want_wspec: bool = True) -> dict:
    """Track Floquet states from zero field to the target field at one k.

    The reference states are the **static** eigenstates of ``model.Hk(k)``
    (zero drive, sorted by energy: static band identity 1..num_wann).  The
    field amplitude is then ramped ``gamma = 0 -> gamma_target`` in
    ``n_fields`` steps and each step is matched by eigenvector overlap
    (:func:`match_states`), so every Floquet state keeps the identity of the
    static band it evolves from — regardless of how the folded quasienergies
    reorder.  Degenerate multiplets are matched as subspaces; photon replicas
    are labelled by :func:`classify_floquet_modes`; any step that cannot be
    matched reliably flags ``BAND_TRACKING_AMBIGUOUS``.

    Returns
    -------
    dict with (all in tracked static-band order, index 0 = band 1):
        ``band_ids`` (1-based static band identity), ``static_eps``,
        ``eps`` (folded quasienergies at target), ``eps_unwrapped``
        (continuous from zero field), ``Ebar``, ``evec``, ``perm`` (target
        solver column per tracked band), ``overlaps`` and ``confidence`` per
        band (minimum over the field ramp), ``ambiguous_bands`` (1-based),
        ``status`` (``"OK"`` / ``"BAND_TRACKING_AMBIGUOUS"``), photon labels
        (``physical_mask``, ``replica_mask``, ``labels``, ``m_dom``, ``w0``,
        ``w_main``), per-step ``steps`` records, ``field_values``,
        ``duplicate_matches``, ``subspace_matches``, ``identity_swaps`` and
        the thresholds used.
    """
    from .evolution import floquet_modes, fold_quasienergy
    from .validity import ValidityThresholds

    th = thresholds or ValidityThresholds()
    min_ov = float(th.tracking_min_overlap)
    mg = float(th.tracking_margin)
    deg_tol = float(th.near_degenerate_ev)
    k = np.asarray(k, float).reshape(3)
    H0 = np.asarray(model.Hk(k), complex)
    H0 = 0.5 * (H0 + H0.conj().T)
    E_static, V_static = np.linalg.eigh(H0)
    nw = int(len(E_static))
    band_ids = np.arange(1, nw + 1)

    gamma_t = float(drive.gamma)
    if field_schedule is not None:
        gammas = [float(g) for g in field_schedule]
    elif int(n_fields) <= 0 or gamma_t == 0.0:
        gammas = [gamma_t]
    else:
        nf = int(n_fields)
        gammas = [gamma_t * i / nf for i in range(1, nf + 1)]
    n_steps_field = len(gammas)

    eps_hist = np.empty((n_steps_field + 1, nw))
    Ebar_hist = np.empty((n_steps_field + 1, nw))
    eps_hist[0] = fold_quasienergy(E_static, drive.hw)
    Ebar_hist[0] = E_static
    prev_evec = _normalize_cols(V_static)
    prev_eps = E_static
    eps_so_far = np.zeros(nw)
    ov_band = np.ones(nw)
    conf_band = np.ones(nw)
    amb_band = np.zeros(nw, bool)
    steps = []
    dup_all, sub_all = [], []
    last_perm = np.arange(nw)
    last_mode = None
    last_up = None
    identity_swaps = []
    rank_prev = np.arange(nw)

    for i, gamma in enumerate(gammas):
        is_last = (i == n_steps_field - 1)
        drv = drive if gamma == gamma_t else _drive_with_gamma(drive, gamma)
        fl = floquet_modes(
            model, drv, k, n_step=n_step,
            want_wspec=bool(want_wspec and is_last), m_sp=m_sp, pmax=pmax)
        ms = match_states(
            prev_evec, fl["evec"], prev_eps=prev_eps, cur_eps=fl["Ebar"],
            method=method, min_overlap=min_ov, margin=mg,
            degenerate_tol=deg_tol)
        perm = ms["perm"]
        eps_band = np.asarray(fl["eps_u"], float)[perm]
        eps_up = unfold_quasienergies(
            np.vstack([eps_so_far if i > 0 else eps_hist[0], eps_band]),
            drive.hw)[-1]
        eps_so_far = eps_up
        eps_hist[i + 1] = eps_band
        Ebar_hist[i + 1] = np.asarray(fl["Ebar"], float)[perm]
        amb_now = ms["ambiguous_mask"]
        ov_band = np.minimum(ov_band, ms["overlap"])
        conf_band = np.minimum(conf_band, ms["confidence"])
        amb_band |= amb_now
        # identity swaps: tracked states whose energy rank changed
        rank_cur = np.empty(nw, int)
        rank_cur[np.argsort(eps_band, kind="stable")] = np.arange(nw)
        swapped = [int(a) + 1 for a in np.where(rank_cur != rank_prev)[0]]
        if swapped:
            identity_swaps.append(dict(step=i + 1, gamma=float(gamma),
                                       tracked_bands=swapped,
                                       ambiguous=bool(amb_now.any())))
        rank_prev = rank_cur
        steps.append(dict(
            step=i + 1, gamma=float(gamma),
            mean_overlap=ms["mean_overlap"], min_overlap=ms["min_overlap"],
            min_confidence=float(np.min(ms["confidence"])),
            ambiguous_states=list(ms["ambiguous_states"]),
            duplicate_matches=ms["duplicate_matches"],
            duplicates_repaired=bool(ms["duplicates_repaired"]),
            subspace_matches=ms["subspace_matches"],
            degenerate_states=list(ms["degenerate_states"]),
            algorithm=ms["algorithm"], status=ms["status"]))
        dup_all.extend(ms["duplicate_matches"])
        sub_all.extend(ms["subspace_matches"])
        prev_evec = _normalize_cols(np.asarray(fl["evec"], complex)[:, perm])
        prev_eps = np.asarray(fl["Ebar"], float)[perm]
        last_perm = perm
        last_mode = fl
        last_up = eps_up

    label = None
    if want_wspec and last_mode is not None and "wspec" in last_mode:
        label = classify_floquet_modes(last_mode, perm=last_perm,
                                       static_eps=E_static,
                                       hw=drive.hw)
    status = _AMBIGUOUS if (amb_band.any() or dup_all) else "OK"
    return dict(
        band_ids=band_ids, static_eps=E_static,
        k=k.tolist(), n_fields=int(n_fields),
        field_values=[0.0] + [float(g) for g in gammas],
        eps=eps_hist[-1].copy(),
        eps_unwrapped=last_up if last_up is not None else eps_hist[-1],
        Ebar=Ebar_hist[-1].copy(),
        evec=(None if last_mode is None else
              np.asarray(last_mode["evec"], complex)[:, last_perm]),
        perm=last_perm,
        overlaps=ov_band, confidence=conf_band,
        ambiguous_bands=[int(a) + 1 for a in np.where(amb_band)[0]],
        status=status, steps=steps,
        duplicate_matches=dup_all, subspace_matches=sub_all,
        identity_swaps=identity_swaps,
        photon=(label if label is not None else
                dict(physical_mask=None, replica_mask=None, labels=None)),
        E_static=E_static,
        thresholds=dict(tracking_min_overlap=min_ov,
                        tracking_margin=mg,
                        near_degenerate_ev=deg_tol),
        eps_history=eps_hist, Ebar_history=Ebar_hist,
        note=("identity is tracked from the zero-field static eigenstates; "
              "folded quasienergies are never re-sorted across fields"))


# ------------------------------------------------------------ window select
def select_window_states(Ebar, window, tol=1e-3):
    """States inside ``window`` without splitting a (near-)degenerate set.

    A hard cut splits multiplets that straddle the window edge, so the
    selected set changes with the parameter point -- the origin of step-like
    artefacts in a (hw, gamma) map.  Group states whose energies differ by
    less than ``tol`` and take a multiplet iff its mean energy is inside.
    """
    E = np.asarray(Ebar, float)
    if E.size == 0:
        return np.zeros(0, dtype=int)
    order = np.argsort(E)
    groups, cur = [], [int(order[0])]
    for idx in order[1:]:
        if abs(E[idx] - E[cur[-1]]) <= tol:
            cur.append(int(idx))
        else:
            groups.append(cur)
            cur = [int(idx)]
    groups.append(cur)
    sel = [i for grp in groups
           if window[0] < float(np.mean(E[grp])) < window[1] for i in grp]
    return np.array(sorted(sel), dtype=int)
