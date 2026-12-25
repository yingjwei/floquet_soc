# -*- coding: utf-8 -*-
"""Stage D: generic parameter scans over drive parameters.

The scan runs a *cheap, well-defined* observable at one or a few k points:
sorted quasienergies (spread), periodic-average spin polarization |S_bar|, and
the photon-weight normalisation error. It is deliberately not a "bands vs hw"
plot: for each (hw, gamma) the Floquet spectrum at fixed k is compared with
itself and with the static spin texture, so no band tracking is involved.
"""
from __future__ import annotations

import numpy as np

from ..drives.peierls import Drive
from ..observables.floquet_spin import floquet_spin_observables
from ..solvers.continuity import match_modes, select_window_states


def run_scan(model, drive_cfg, hw_values, gamma_values, kpts, spin_ops,
             n_step=150, m_sp=16, window=(-2.0, 2.0), pmax=None):
    """Scan drive frequency and amplitude at fixed k points.

    Parameters
    ----------
    drive_cfg : dict passed to ``Drive.from_config`` minus hw/gamma
    hw_values, gamma_values : lists of floats (eV, A0*a_ref)
    kpts : (nk,3) fractional k points
    spin_ops : (3,nw,nw) spin operators (Pauli units) or a callable k->ops
    """
    kpts = np.atleast_2d(np.asarray(kpts, float))
    rows = []
    for hw in hw_values:
        for gamma in gamma_values:
            cfg = dict(drive_cfg)
            cfg.update(dict(hw=float(hw), gamma=float(gamma)))
            drive = Drive.from_config(cfg, a_ref=getattr(model, "a_ref", 1.0))
            for ik, k in enumerate(kpts):
                ops_k = spin_ops(k) if callable(spin_ops) else spin_ops
                obs = floquet_spin_observables(
                    model, drive, k, ops_k, n_step=n_step, m_sp=m_sp,
                    pmax=pmax)
                eps = np.sort(np.asarray(obs["eps"], float))
                Ebar = np.asarray(obs["Ebar"], float)
                S_bar = np.asarray(obs["S_bar"], float)
                wsum = np.asarray(obs["w_sum"], float)
                sel = (Ebar > window[0]) & (Ebar < window[1])
                if np.any(sel):
                    pol = np.linalg.norm(S_bar[sel], axis=1)
                    wsum_err = float(np.max(np.abs(wsum[sel] - 1.0)))
                    mean_sz = float(np.mean(S_bar[sel, 2]))
                    n_win = int(sel.sum())
                else:
                    pol = np.array([np.nan])
                    wsum_err = np.nan
                    mean_sz = np.nan
                    n_win = 0
                rows.append(dict(
                    hw=float(hw), gamma=float(gamma), ik=int(ik),
                    kpt=[float(x) for x in k],
                    eps_spread=float(eps.max() - eps.min()),
                    eps_min=float(eps.min()), eps_max=float(eps.max()),
                    mean_pol=float(np.mean(pol)),
                    max_pol=float(np.max(pol)),
                    mean_sz=float(mean_sz),
                    wsum_err=float(wsum_err),
                    n_states_in_window=n_win,
                    unitarity_error=float(obs["unitarity_error"]),
                ))
    return rows


def run_scan_tracked(model, drive_cfg, hw_values, gamma_values, kpts, spin_ops,
                     n_step=150, m_sp=16, window=(-2.0, 2.0), tol=1e-3,
                     pmax=None):
    """Same scan as :func:`run_scan`, but with a fixed, tracked state set.

    ``run_scan`` selects states by ``window[0] < Ebar < window[1]`` at every
    parameter point.  Whenever a Floquet state drifts across the window edge
    the membership changes by one state and every averaged observable jumps by
    O(1/N) -- a step that is *not* physics and that makes the map depend on how
    the grid is sampled.

    Here the state set is chosen once, at the smallest gamma (where the drive
    is off and Floquet modes coincide with the static eigenstates), and then
    continued adiabatically as gamma grows: at each step the new modes are
    matched to the previous ones by maximal overlap.  The set therefore keeps
    a fixed number of states and the reported averages vary smoothly, while
    ``n_states_in_window`` still reports how many of the tracked states remain
    inside the energy window (a drift diagnostic, not a selection rule).

    States are processed in ascending gamma order -- that is the continuation
    direction, so do not shuffle ``gamma_values``.
    """
    from ..observables.floquet_spin import floquet_spin_observables

    kpts = np.atleast_2d(np.asarray(kpts, float))
    gammas = sorted(float(g) for g in gamma_values)
    rows = []
    for hw in hw_values:
        for ik, k in enumerate(kpts):
            ops_k = spin_ops(k) if callable(spin_ops) else spin_ops
            prev_evec, keep = None, None
            for gamma in gammas:
                cfg = dict(drive_cfg)
                cfg.update(dict(hw=float(hw), gamma=float(gamma)))
                drive = Drive.from_config(cfg, a_ref=getattr(model, "a_ref", 1.0))
                obs = floquet_spin_observables(
                    model, drive, k, ops_k, n_step=n_step, m_sp=m_sp,
                    pmax=pmax)
                Ebar = np.asarray(obs["Ebar"], float)
                S_bar = np.asarray(obs["S_bar"], float)
                wsum = np.asarray(obs["w_sum"], float)
                evec = np.asarray(obs["evec"])
                overlap = 1.0
                if keep is None:
                    keep = select_window_states(Ebar, window, tol)
                else:
                    perm, overlap = match_modes(prev_evec, evec)
                    keep = perm[keep]
                prev_evec = evec
                eps = np.sort(np.asarray(obs["eps"], float))
                if keep.size:
                    pol = np.linalg.norm(S_bar[keep], axis=1)
                    mean_pol = float(np.mean(pol))
                    max_pol = float(np.max(pol))
                    mean_sz = float(np.mean(S_bar[keep, 2]))
                    wsum_err = float(np.max(np.abs(wsum[keep] - 1.0)))
                    n_in = int(np.sum((Ebar[keep] > window[0])
                                      & (Ebar[keep] < window[1])))
                    span = float(np.max(np.abs(Ebar[keep])))
                else:                                   # pragma: no cover
                    mean_pol = max_pol = mean_sz = wsum_err = float("nan")
                    n_in, span = 0, float("nan")
                rows.append(dict(
                    hw=float(hw), gamma=float(gamma), ik=int(ik),
                    kpt=[float(x) for x in k],
                    eps_spread=float(eps.max() - eps.min()),
                    eps_min=float(eps.min()), eps_max=float(eps.max()),
                    mean_pol=mean_pol, max_pol=max_pol, mean_sz=mean_sz,
                    wsum_err=wsum_err,
                    n_states_in_window=n_in,
                    n_tracked=int(keep.size),
                    tracked_span=span,
                    mode_overlap=float(overlap),
                    unitarity_error=float(obs["unitarity_error"]),
                ))
    return rows


def rows_to_arrays(rows):
    keys = ("hw", "gamma", "eps_spread", "mean_pol", "max_pol", "mean_sz",
            "wsum_err", "unitarity_error", "n_states_in_window", "n_tracked")
    return {k: np.array([r.get(k, np.nan) for r in rows], float) for k in keys}


def scan_grid(rows):
    hws = np.unique([r["hw"] for r in rows])
    gammas = np.unique([r["gamma"] for r in rows])
    return hws, gammas


def observable_map(rows, quantity="mean_pol", ik=0):
    """(ngamma, nhw) map of one observable for plotting (gamma rows, hw cols)."""
    hws, gammas = scan_grid(rows)
    Z = np.full((len(gammas), len(hws)), np.nan)
    for r in rows:
        if r["ik"] != ik:
            continue
        i = int(np.argmin(np.abs(gammas - r["gamma"])))
        j = int(np.argmin(np.abs(hws - r["hw"])))
        Z[i, j] = r[quantity]
    return hws, gammas, Z
