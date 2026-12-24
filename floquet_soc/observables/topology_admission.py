# -*- coding: utf-8 -*-
"""Topology admission checks on a fixed-rank occupied subspace.

Before trusting a Chern / AHC / SHC number from a discretised model we check
that the ``n_occ``-dimensional occupied bundle is actually gapped and
resolved on the k mesh:

* **direct gap** ``min_k (E[n_occ] - E[n_occ-1])`` -- the fixed-rank
  subspace is separated from its complement at every mesh point;
* **indirect gap** ``min_k E[n_occ] - max_k E[n_occ-1]`` -- no pocket
  overlap hiding a semimetallic state;
* **FHS link singular values** -- for nearest-neighbour k links the overlap
  matrix ``S = U(k)^dag U(k+dk)`` must have all singular values close to 1.
  A singular value falling towards 0 is the FHS breakdown signal (gauge
  discontinuity / too coarse mesh), and the resulting Berry phase is not
  trustworthy;
* **grid stability** -- the Chern number (and the gaps) recomputed on a
  finer mesh must agree to ``chern_tol``.

The module returns plain numbers plus a ``status`` token
(PASS / UNCONVERGED / FAIL / NEEDS_INPUT) following the project vocabulary.
It does not replace the existing topology observables; it only gates them.
"""
from __future__ import annotations

import numpy as np

from .topology import chern_plaq


class AdmissionError(RuntimeError):
    pass


def _mesh(nk):
    n1, n2 = int(nk[0]), int(nk[1])
    return n1, n2


def _overlap_states(Hfn, nk, n_occ):
    n1, n2 = _mesh(nk)
    U = [[None] * n1 for _ in range(n2)]
    ev_all = np.zeros((n1 * n2, int(np.asarray(Hfn([0.0, 0.0, 0.0])).shape[0])))
    ev_all[:] = np.nan
    for iy in range(n2):
        for ix in range(n1):
            k = np.array([ix / n1, iy / n2, 0.0])
            H = np.asarray(Hfn(k))
            ev, vec = np.linalg.eigh(0.5 * (H + H.conj().T))
            ev_all[iy * n1 + ix] = ev
            U[iy][ix] = vec[:, :n_occ]
    return U, ev_all


def _min_link_sv(U):
    n2, n1 = len(U), len(U[0])
    worst = np.inf
    for iy in range(n2):
        for ix in range(n1):
            u = U[iy][ix]
            # x link and y link (periodic)
            ux = U[iy][(ix + 1) % n1]
            uy = U[(iy + 1) % n2][ix]
            for v in (ux, uy):
                sv = np.linalg.svd(u.conj().T @ v, compute_uv=False)
                worst = min(worst, float(sv.min()))
    return worst


def _chern(U, nk):
    n1, n2 = _mesh(nk)
    states = [[None] * n1 for _ in range(n2)]
    for iy in range(n2):
        for ix in range(n1):
            states[iy][ix] = U[iy][ix].T
    return float(chern_plaq(states))


def mesh_metrics(Hfn, nk, n_occ):
    """Gap, FHS link singular values and Chern number on an ``nk`` mesh."""
    U, ev = _overlap_states(Hfn, nk, int(n_occ))
    n_occ = int(n_occ)
    direct = ev[:, n_occ] - ev[:, n_occ - 1]
    vbm = float(ev[:, n_occ - 1].max())
    cbm = float(ev[:, n_occ].min())
    return dict(
        nk=[int(nk[0]), int(nk[1])], n_occ=n_occ,
        direct_gap_ev=float(direct.min()),
        indirect_gap_ev=cbm - vbm,
        vbm_ev=vbm, cbm_ev=cbm,
        min_link_singular_value=_min_link_sv(U),
        chern=_chern(U, nk),
    )


def admission_check(Hfn, nk, n_occ, *, nk_fine=None, gap_tol=1e-5,
                    sv_tol=0.7, chern_tol=1e-3):
    """Gate a Chern computation; returns a dict with ``status`` token.

    Parameters
    ----------
    Hfn : callable
        ``H(k)`` -> (nw, nw) matrix (static, effective or van Vleck).
    nk : (int, int)
        Mesh size.
    n_occ : int
        Number of occupied bands (fixed-rank subspace).
    nk_fine : (int, int) or None
        Optional finer mesh for grid stability; defaults to 2*nk.
    """
    coarse = mesh_metrics(Hfn, nk, n_occ)
    fine_nk = (2 * int(nk[0]), 2 * int(nk[1])) if nk_fine is None \
        else (int(nk_fine[0]), int(nk_fine[1]))
    fine = mesh_metrics(Hfn, fine_nk, n_occ)
    checks = {
        "direct_gap_positive": coarse["direct_gap_ev"] > gap_tol,
        "indirect_gap_positive": coarse["indirect_gap_ev"] > gap_tol,
        "fhs_link_singular_values_ok": coarse["min_link_singular_value"]
        > sv_tol,
        "chern_close_to_integer": abs(coarse["chern"]
                                      - round(coarse["chern"])) < chern_tol,
        "grid_stable_chern": abs(coarse["chern"] - fine["chern"])
        < chern_tol,
        # a finer mesh may resolve a smaller gap; it must not collapse it
        "grid_stable_direct_gap": (
            fine["direct_gap_ev"] > gap_tol
            and fine["direct_gap_ev"] >= 0.5 * coarse["direct_gap_ev"]),
    }
    if all(checks.values()):
        status = "PASS"
    elif not checks["fhs_link_singular_values_ok"]:
        status = "UNCONVERGED"
    elif not (checks["direct_gap_positive"]
              and checks["indirect_gap_positive"]):
        status = "FAIL"
    else:
        status = "UNCONVERGED"
    return dict(status=status, checks=checks, coarse=coarse, fine=fine,
                thresholds=dict(gap_tol=gap_tol, sv_tol=sv_tol,
                                chern_tol=chern_tol))
