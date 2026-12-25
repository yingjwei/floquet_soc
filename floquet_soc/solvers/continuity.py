# -*- coding: utf-8 -*-
"""Floquet state identity: overlap matching and quasienergy unfolding.

A solver returns, at each ``k`` (or each drive parameter), an **unordered** set
of Floquet modes: quasienergies are defined modulo ``hbar*omega`` and the
eigenvector columns come out in an arbitrary (Schur) order.  A physical band or
multiplet therefore exists only after two steps:

1. **identity** — follow each state across the parameter by eigenvector
   overlap ``|<psi_prev|psi_cur>|``;
2. **unfolding** — remove the ``+/- hbar*omega`` jumps caused by folding the
   quasienergy into the first Floquet zone.

Both steps used to be re-implemented in tool scripts (a greedy matcher in
``observables.floquet_bands`` and a Hungarian matcher in ``workflows.scan``).
This module is the single library implementation; use it instead of sorting by
quasienergy, which silently swaps state identity at a band crossing (all
diagnostics stay green while the answer is wrong).

Typical use::

    modes = [floquet_modes(model, drive, k, ...) for k in kpath]
    tr = track_states(modes, drive.hw)
    eps, eps_cont, Ebar = tr["eps"], tr["eps_unwrapped"], tr["Ebar"]
    # eps[i, a] is state a at k_i (folded); eps_cont is the same, continuous.
"""
from __future__ import annotations

import numpy as np

__all__ = ["match_modes", "track_states", "unfold_quasienergies",
           "select_window_states"]


def _greedy_perm(M: np.ndarray) -> np.ndarray:
    """Fallback bijection: greedy per-row argmax with used-column bookkeeping."""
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


def match_modes(prev_evec, cur_evec, method: str = "exact"):
    """Match current eigenvector columns to previous ones by maximal overlap.

    Returns ``(perm, mean_overlap)`` where ``perm[a]`` is the current column
    matched to previous state ``a`` and ``mean_overlap`` is the mean of the
    matched ``|<prev_a|cur_perm[a]>|`` (a cheap identity-confidence
    diagnostic: < 0.5 means the continuation is ambiguous).

    ``method="exact"`` uses the Hungarian assignment (a true bijection);
    ``"greedy"`` is the O(n^2) fallback for very large ``nw``.
    """
    M = np.abs(np.asarray(prev_evec).conj().T @ np.asarray(cur_evec))
    n = M.shape[0]
    if n == 0:
        return np.zeros(0, dtype=int), 1.0
    if method == "greedy" or n == 1:
        perm = _greedy_perm(M)
    else:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(-M)
        perm = np.empty(n, dtype=int)
        perm[rows] = cols
    return perm, float(M[np.arange(n), perm].mean())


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


def track_states(modes, hw, method: str = "exact"):
    """Track Floquet states along an ordered sequence of ``floquet_modes``.

    Parameters
    ----------
    modes : sequence of dict
        Output of :func:`floquet_soc.solvers.evolution.floquet_modes`, in the
        order of the parameter path (k path, gamma sweep, ...).
    hw : float
        Photon energy used for unfolding.
    method : {"exact", "greedy"}
        Passed to :func:`match_modes`.

    Returns
    -------
    dict with, for every row = parameter point and column = tracked state:
        ``eps`` (folded, first Floquet zone), ``eps_unwrapped`` (continuous),
        ``Ebar``, ``evec`` (shape ``(n, nw, nw)``), and ``overlap`` (n,)
        with the mean matched overlap per point (1.0 at the first point).

    The initial column order is ``argsort(eps_u)`` at the first point; every
    later point is the continuation of that order.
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
    prev = None
    for i, fl in enumerate(modes):
        ev = np.asarray(fl["evec"])
        ep = np.asarray(fl["eps_u"], float)
        eb = np.asarray(fl["Ebar"], float)
        if prev is None:
            perm = np.argsort(ep)
        else:
            perm, overlap[i] = match_modes(prev, ev, method=method)
        eps[i] = ep[perm]
        Ebar[i] = eb[perm]
        evec[i] = ev[:, perm]
        perm_hist[i] = perm
        prev = evec[i]
    return dict(eps=eps, eps_unwrapped=unfold_quasienergies(eps, hw),
                Ebar=Ebar, evec=evec, perm=perm_hist, overlap=overlap)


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
