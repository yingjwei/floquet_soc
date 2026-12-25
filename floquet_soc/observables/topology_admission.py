# -*- coding: utf-8 -*-
"""Topology admission checks on a fixed-rank occupied subspace.

A Chern / AHC / SHC number computed from a discretised model is only
meaningful when four *independent* questions have clear answers:

1. **Subspace topology** -- is the ``n_occ``-dimensional occupied bundle
   separated from its complement at every mesh point (positive direct gap),
   and is the FHS link overlap well conditioned (smallest singular value of
   ``S = U(k)^dag U(k+dk)`` close to 1, plaquette phase well below ``pi``)?
   If yes the integer Chern number of the *subspace* is well defined even
   when the indirect gap is negative.
2. **Insulating gap** -- is the system actually an insulator
   (``min_k E[n_occ] - max_k E[n_occ-1] > gap_tol``)?  A positive direct gap
   with a negative indirect gap is a semimetal: its subspace Chern number
   may be reported as such, but it must NOT be called a Chern insulator.
3. **Numerical convergence** -- does the Chern number (and the direct gap)
   survive mesh refinement (``2*nk``)?
4. **Floquet approximation** -- is the solver that produced ``H(k)`` valid
   in the parameter regime used (static: not applicable; van Vleck: check
   the high-frequency diagnostic; Sambe: check photon-sector truncation)?
   This module records the status supplied by the caller; it does not guess.

The top-level ``status`` follows the project vocabulary
(``PASS`` / ``WARN`` / ``UNCONVERGED`` / ``FAIL``).
"""
from __future__ import annotations

import numpy as np

from .topology import fhs_from_rows


class AdmissionError(RuntimeError):
    pass


def _mesh(nk):
    return int(nk[0]), int(nk[1])


def mesh_metrics(Hfn, nk, n_occ, want_fhs=True):
    """Gaps, FHS link quality and Chern number on an ``nk`` mesh.

    The eigenvectors of the occupied subspace are generated row by row and
    streamed directly into the FHS accumulator, so the memory footprint is
    ``O(nx * nw * n_occ)`` for the states (plus ``O(nk * nw)`` eigenvalues)
    instead of storing the whole mesh of wavefunctions.
    """
    n1, n2 = _mesh(nk)
    n_occ = int(n_occ)
    if n_occ < 1:
        raise AdmissionError(f"n_occ must be >= 1, got {n_occ}")
    ev_rows = []

    def _state_rows():
        for iy in range(n2):
            row = []
            for ix in range(n1):
                k = np.array([ix / n1, iy / n2, 0.0])
                H = np.asarray(Hfn(k), complex)
                H = 0.5 * (H + H.conj().T)
                if want_fhs:
                    w, v = np.linalg.eigh(H)
                    row.append(np.ascontiguousarray(v[:, :n_occ].T))
                else:
                    w = np.linalg.eigvalsh(H)
                ev_rows.append(w)
            if want_fhs:
                yield row

    if want_fhs:
        fhs = fhs_from_rows(_state_rows())
        # _state_rows only advances when consumed; fhs_from_rows drains it
    else:
        for _ in _state_rows():
            pass
        fhs = dict(chern=float("nan"), max_plaquette_deg=float("nan"),
                   min_link_singular_value=float("nan"),
                   plaquette_phases=None)
    ev = np.asarray(ev_rows)
    if n_occ >= ev.shape[1]:
        raise AdmissionError(
            f"n_occ={n_occ} must be smaller than the number of bands "
            f"({ev.shape[1]}) to define a conduction band")
    direct = ev[:, n_occ] - ev[:, n_occ - 1]
    vbm = float(ev[:, n_occ - 1].max())
    cbm = float(ev[:, n_occ].min())
    return dict(
        nk=[int(nk[0]), int(nk[1])], n_occ=n_occ,
        direct_gap_ev=float(direct.min()),
        indirect_gap_ev=cbm - vbm,
        vbm_ev=vbm, cbm_ev=cbm,
        min_link_singular_value=float(fhs["min_link_singular_value"]),
        max_plaquette_phase_deg=float(fhs["max_plaquette_deg"]),
        chern=float(fhs["chern"]),
    )


def admission_check(Hfn, nk, n_occ, *, nk_fine=None, gap_tol=1e-5,
                    sv_tol=0.7, chern_tol=1e-3, plaquette_tol_deg=90.0,
                    floquet_approx_status=None, floquet_approx_note=None):
    """Gate a Chern computation; returns a dict with separated categories.

    Parameters
    ----------
    Hfn : callable
        ``H(k)`` -> (nw, nw) matrix (static, effective or van Vleck).
    nk : (int, int)
        Mesh size.
    n_occ : int
        Number of occupied bands (fixed-rank subspace).
    nk_fine : (int, int) or None
        Finer mesh for grid stability; defaults to ``2*nk``.
    floquet_approx_status : str or None
        Status of the Floquet approximation check (e.g. ``"PASS"`` from the
        high-frequency diagnostic, ``"UNCONVERGED"`` from photon-sector
        convergence, ``"NOT_APPLICABLE"`` for a static Hamiltonian).  It is
        recorded verbatim under ``categories["floquet_approximation"]``.

    Returns
    -------
    dict with ``status``, ``checks`` (flat booleans, backwards compatible),
    ``categories`` (``subspace_topology`` / ``insulator_gap`` /
    ``convergence`` / ``floquet_approximation``), ``classification``,
    ``is_chern_insulator``, ``subspace_chern_valid``, ``coarse``, ``fine``
    and ``thresholds``.
    """
    coarse = mesh_metrics(Hfn, nk, n_occ)
    fine_nk = (2 * int(nk[0]), 2 * int(nk[1])) if nk_fine is None \
        else (int(nk_fine[0]), int(nk_fine[1]))
    fine = mesh_metrics(Hfn, fine_nk, n_occ)

    direct_ok = coarse["direct_gap_ev"] > gap_tol
    indirect_ok = coarse["indirect_gap_ev"] > gap_tol
    sv_ok = coarse["min_link_singular_value"] > sv_tol
    phase_ok = (np.isfinite(coarse["max_plaquette_phase_deg"])
                and coarse["max_plaquette_phase_deg"] < plaquette_tol_deg)
    fhs_ok = bool(sv_ok and phase_ok)
    integer_ok = abs(coarse["chern"] - round(coarse["chern"])) < chern_tol
    grid_chern_ok = abs(coarse["chern"] - fine["chern"]) < chern_tol
    grid_gap_ok = (fine["direct_gap_ev"] > gap_tol
                   and fine["direct_gap_ev"] >= 0.5 * coarse["direct_gap_ev"])
    checks = {
        "direct_gap_positive": bool(direct_ok),
        "indirect_gap_positive": bool(indirect_ok),
        "fhs_link_singular_values_ok": bool(sv_ok),
        "fhs_plaquette_phase_ok": bool(phase_ok),
        "fhs_links_well_conditioned": fhs_ok,
        "chern_close_to_integer": bool(integer_ok),
        "grid_stable_chern": bool(grid_chern_ok),
        # a finer mesh may resolve a smaller gap; it must not collapse it
        "grid_stable_direct_gap": bool(grid_gap_ok),
    }

    # --- category 1: fixed-rank subspace topology -----------------------
    subspace_ok = bool(direct_ok and fhs_ok and integer_ok)
    if not direct_ok:
        subspace_status = "FAIL"
        subspace_note = ("direct gap <= gap_tol: the fixed-rank occupied "
                         "subspace is not separated from its complement")
    elif not fhs_ok:
        subspace_status = "UNCONVERGED"
        subspace_note = ("FHS link overlap is ill-conditioned (singular "
                         "value/plaquette phase): mesh too coarse or gauge "
                         "discontinuous")
    elif not integer_ok:
        subspace_status = "FAIL"
        subspace_note = "Chern number of the subspace is not an integer"
    else:
        subspace_status = "PASS"
        subspace_note = ("fixed-rank subspace is isolated at every mesh "
                         "point; its Chern number is well defined")

    # --- category 2: insulating (indirect) gap --------------------------
    if indirect_ok:
        gap_status = "PASS"
        gap_note = "indirect gap is open: the ground state is insulating"
    elif direct_ok:
        gap_status = "FAIL"
        gap_note = ("direct gap is open but the indirect gap is closed: "
                    "semimetal -- report the subspace Chern number, do NOT "
                    "call it a Chern insulator")
    else:
        gap_status = "FAIL"
        gap_note = "direct gap is closed: gapless"

    # --- category 3: numerical convergence -------------------------------
    conv_ok = bool(grid_chern_ok and grid_gap_ok)
    conv_status = "PASS" if conv_ok else "UNCONVERGED"

    # --- category 4: Floquet approximation status -----------------------
    if floquet_approx_status is None:
        floq_status = "NOT_EVALUATED"
        floq_note = ("caller did not supply a Floquet-approximation status; "
                     "static Hamiltonian or unchecked solver")
    else:
        floq_status = str(floquet_approx_status)
        floq_note = floquet_approx_note or "supplied by caller"

    categories = {
        "subspace_topology": dict(
            status=subspace_status, note=subspace_note,
            chern=coarse["chern"], direct_gap_ev=coarse["direct_gap_ev"],
            min_link_singular_value=coarse["min_link_singular_value"],
            max_plaquette_phase_deg=coarse["max_plaquette_phase_deg"]),
        "insulator_gap": dict(
            status=gap_status, note=gap_note,
            direct_gap_ev=coarse["direct_gap_ev"],
            indirect_gap_ev=coarse["indirect_gap_ev"],
            vbm_ev=coarse["vbm_ev"], cbm_ev=coarse["cbm_ev"]),
        "convergence": dict(
            status=conv_status, note=(
                "Chern/gap stable under mesh refinement" if conv_ok else
                "Chern number or direct gap changed on the refined mesh"),
            coarse_chern=coarse["chern"], fine_chern=fine["chern"],
            coarse_direct_gap_ev=coarse["direct_gap_ev"],
            fine_direct_gap_ev=fine["direct_gap_ev"],
            fine_nk=[fine_nk[0], fine_nk[1]]),
        "floquet_approximation": dict(
            status=floq_status, note=floq_note),
    }

    is_chern_insulator = bool(subspace_ok and indirect_ok and conv_ok
                              and floq_status in ("PASS", "NOT_APPLICABLE",
                                                  "NOT_EVALUATED"))
    if is_chern_insulator:
        classification = "Chern insulator"
    elif subspace_ok and not indirect_ok:
        classification = ("semimetal with gapped direct gap: subspace Chern "
                          "number only (not a Chern insulator)")
    elif subspace_ok:
        classification = "subspace Chern number (convergence/approximation not accepted as insulator)"
    else:
        classification = "not admitted"

    if subspace_status == "FAIL":
        status = "FAIL"
    elif floq_status in ("FAIL", "UNCONVERGED"):
        status = "UNCONVERGED"
    elif conv_status == "UNCONVERGED" or subspace_status == "UNCONVERGED":
        status = "UNCONVERGED"
    elif not indirect_ok:
        status = "WARN"
    else:
        status = "PASS"

    return dict(status=status, checks=checks, categories=categories,
                classification=classification,
                is_chern_insulator=is_chern_insulator,
                subspace_chern_valid=subspace_ok,
                subspace_chern=coarse["chern"] if subspace_ok else None,
                coarse=coarse, fine=fine,
                thresholds=dict(gap_tol=gap_tol, sv_tol=sv_tol,
                                chern_tol=chern_tol,
                                plaquette_tol_deg=plaquette_tol_deg))
