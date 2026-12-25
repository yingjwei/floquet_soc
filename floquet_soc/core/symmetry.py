# -*- coding: utf-8 -*-
"""Symmetry helpers: time-reversal k pairing, TRIM detection and the
T-Kramers conservation metric for spin matrices.

What lives here
---------------
``find_kpairs``
    Pair every k with its ``-k`` partner modulo a reciprocal lattice vector.
    Unchanged (signature and behaviour); ``core/spin_wannier.py`` and
    ``benchmarks/mat_c_spin.py`` import it.
``kramers_points``
    Detect the time-reversal invariant momenta (TRIM), i.e. the k points with
    ``k = -k (mod G)``, for an arbitrary k list (not only ``mp_grid`` meshes).
``trs_partner_deviation``
    Quantify how well a set of spin matrices satisfies the T-Kramers
    ("partner") conservation law.
``symmetry_breaking_report``
    PASS / WARN / NOT_VALIDATED summary of that metric for a report/JSON
    payload.

The criterion (do not "simplify" it)
------------------------------------
The time-reversal *quality criterion* for spin matrices is **not** an
element-wise ``E_i + E_j`` test -- that was the bug documented in
``README.md`` / STAGE_A_REPORT §11.  The correct condition is

    spec S(-k) = -spec S(k)   <=>   sorted(S(-k)) == -reverse(sorted(S(k)))

per spin component, which is exactly what the validated
``WannierSpinOperator.checks`` implementation in ``core/spin_wannier.py``
does; ``trs_partner_deviation`` reproduces that convention (same sorted /
reversed ordering, same max-abs deviation) so both report the same number, and
``observables/kramers.py`` provides the complementary Kramers *band* diagnostics
from energies.

When no ``-k`` partner exists the invariant is **not validated**: the deviation
is reported as ``inf`` (never as 0), so a naive ``dev <= tol`` comparison can
never turn into a false PASS.

Point-group / magnetic-symmetry constraints on effective SOC terms belong to
stage C (status: not implemented; see ``docs/REQUIREMENTS_GAP_MATRIX.md`` §5.4).
"""
from __future__ import annotations

import numpy as np

#: Sentinel used when a quantity is undefined because there is no -k partner.
UNDEFINED_DEV = float("inf")


def find_kpairs(kpts, tol=1e-8):
    """Pair each k with its -k partner (mod reciprocal lattice vector).

    Returns an integer array ``partner`` of length ``nk``: ``partner[i]`` is the
    index of ``-k_i`` in the list, or -1 when it is absent.
    """
    K = np.mod(np.atleast_2d(np.asarray(kpts, float)), 1.0)
    nk = len(K)
    partner = -np.ones(nk, dtype=int)
    for i in range(nk):
        target = np.mod(-K[i], 1.0)
        d = np.minimum(np.abs(K - target), 1.0 - np.abs(K - target))
        dist = d.sum(axis=1)
        j = int(np.argmin(dist))
        if dist[j] < tol:
            partner[i] = j
    return partner


def _as_kpts(kpts, name="kpts"):
    K = np.atleast_2d(np.asarray(kpts, float))
    if K.ndim != 2 or K.shape[1] != 3:
        raise ValueError(f"{name}: expected an (nk,3) array of fractional "
                         f"k points, got shape {K.shape}")
    return K


def _min_image(x):
    """Component-wise distance of every entry of ``x`` to the nearest integer."""
    x = np.asarray(x, float)
    return np.abs(np.mod(x + 0.5, 1.0) - 0.5)


def kramers_points(kpts, tol=1e-8):
    """Time-reversal invariant momenta (TRIM) in an arbitrary k list.

    A k point is time-reversal invariant when ``k = -k`` modulo a reciprocal
    lattice vector, i.e. ``2 k in Z^3``.  The test is the minimal-image distance
    of ``2k`` to the integer lattice, summed over the three components (the same
    metric ``find_kpairs`` uses), so an arbitrary list of fractional k points
    works -- no uniform mesh, no ``mp_grid``, no symmetry assumption.

    Parameters
    ----------
    kpts : (nk,3) array_like
        Fractional k points.
    tol : float
        Tolerance on the summed minimal-image distance (default 1e-8).

    Returns
    -------
    dict with

    ``mask``    : (nk,) bool array, True where the point is a TRIM;
    ``indices`` : int array of the TRIM positions in ``kpts``;
    ``frac``    : (n_trim,3) fractional coordinates wrapped into ``[0,1)``;
    ``labels``  : list of names, ``"Γ"`` for the zone centre and ``"TRIM#i"``
                  otherwise (the framework has no generic lattice-specific
                  naming for M/L/X, so it does not invent one);
    ``n``       : number of TRIM found.
    """
    K = _as_kpts(kpts)
    frac = np.mod(K, 1.0)
    dist = _min_image(2.0 * frac).sum(axis=1)
    mask = dist < tol
    indices = np.flatnonzero(mask)
    labels = []
    for n, ik in enumerate(indices):
        at_centre = _min_image(frac[ik]).sum() < tol
        labels.append("Γ" if at_centre else f"TRIM#{n}")
    return dict(mask=mask, indices=indices, frac=frac[indices],
                labels=labels, n=int(len(indices)))


def _sorted_spectra(S_mats):
    """Sorted eigenvalue spectra of (nk,3,nw,nw) spin matrices -> (nk,3,nw)."""
    S = np.asarray(S_mats, complex)
    if S.ndim != 4 or S.shape[1] != 3 or S.shape[2] != S.shape[3]:
        raise ValueError(f"spin matrices: expected (nk,3,nw,nw), got {S.shape}")
    nk, _, nw, _ = S.shape
    ev = np.linalg.eigvalsh(S.reshape(nk * 3, nw, nw))
    return np.sort(ev, axis=-1).reshape(nk, 3, nw)


def trs_partner_deviation(S_mats, kpts=None, tol=1e-8):
    """T-Kramers conservation deviation of spin matrices.

    For every k that has a ``-k`` partner in ``kpts`` the deviation is

        dev(k) = max_c max | sorted eig S_c(-k) + reverse(sorted eig S_c(k)) |

    (``c = x, y, z``), i.e. the distance between ``spec S(-k)`` and
    ``-spec S(k)``.  ``dev(k) = 0`` means the T-Kramers relation holds exactly;
    a symmetric TRIM (``k = -k``) is its own partner, and there the criterion
    reduces to "the spectrum is symmetric about zero", as it must be.

    Parameters
    ----------
    S_mats : (nk,3,nw,nw) array_like
        Spin matrices on the k list (same layout as
        ``WannierSpinOperator.spin_mats``).
    kpts : (nk,3) array_like or None
        Fractional k points.  ``None`` means "no pairing information": the
        invariant cannot be evaluated and ``n_pairs = 0`` is returned.
    tol : float
        Matching tolerance passed to :func:`find_kpairs`.

    Returns
    -------
    dict with ``per_k`` ({index: dev}), ``max_dev``, ``median_dev``,
    ``worst_k`` (the k point, or None), ``worst_index`` and ``n_pairs``
    (number of unordered ``{k, -k}`` pairs found; a TRIM counts as one
    self-pair).  With ``n_pairs = 0`` the three statistics are ``inf``/``inf``/
    ``inf`` -- "not validated", never "perfect".
    """
    ev = _sorted_spectra(S_mats)
    nk = ev.shape[0]
    empty = dict(per_k={}, max_dev=UNDEFINED_DEV, median_dev=UNDEFINED_DEV,
                 worst_k=None, worst_index=None, n_pairs=0)
    if kpts is None:
        return empty
    K = _as_kpts(kpts)
    if len(K) != nk:
        raise ValueError(f"kpts has {len(K)} points but S_mats has {nk}")
    partner = find_kpairs(K, tol=tol)

    per_k = {}
    pairs = set()
    for i in range(nk):
        j = int(partner[i])
        if j < 0:
            continue
        # spec(S(-k)) = -spec(S(k))  <=>  sorted(S(-k)) + reverse(sorted(S(k))) = 0
        per_k[i] = float(np.max(np.abs(ev[j] + ev[i][:, ::-1])))
        pairs.add((min(i, j), max(i, j)))
    if not per_k:
        return empty
    devs = np.array([per_k[i] for i in sorted(per_k)])
    worst_index = max(per_k, key=per_k.get)
    return dict(per_k=per_k,
                max_dev=float(devs.max()),
                median_dev=float(np.median(devs)),
                worst_k=K[worst_index].tolist(),
                worst_index=int(worst_index),
                n_pairs=int(len(pairs)))


def symmetry_breaking_report(S_mats, kpts=None, pass_tol=1e-2):
    """PASS / WARN / NOT_VALIDATED verdict for the T-Kramers invariant.

    ``PASS``           ``max_dev <= pass_tol`` **and** at least one ``-k`` pair;
    ``WARN``           pairs exist but ``max_dev > pass_tol`` (symmetry breaking
                       or inconsistent spin matrices);
    ``NOT_VALIDATED``  no ``-k`` pair at all -- the invariant was never tested,
                       so neither PASS nor FAIL is justified.

    Returns ``{"status", "kramers", "max_dev", "median_dev", "worst_k",
    "notes", "n_pairs"}``; ``kramers`` is the :func:`kramers_points` result (or
    ``None`` when ``kpts`` is None).
    """
    res = trs_partner_deviation(S_mats, kpts)
    kram = None if kpts is None else kramers_points(kpts)
    notes = []
    if kpts is None:
        notes.append("kpts not supplied: the spin matrices carry no -k "
                     "pairing information, so the T-Kramers invariant is "
                     "NOT_VALIDATED (never PASS)")
        status = "NOT_VALIDATED"
    elif res["n_pairs"] == 0:
        notes.append(f"none of the {len(_as_kpts(kpts))} k points has a -k "
                     f"partner in the list: the T-Kramers invariant could not "
                     f"be evaluated -> NOT_VALIDATED (never PASS)")
        status = "NOT_VALIDATED"
    elif res["max_dev"] > pass_tol:
        notes.append(f"max|sorted eig S(-k) + reverse sorted eig S(k)| = "
                     f"{res['max_dev']:.3e} > pass_tol {pass_tol:g}: the "
                     f"T-Kramers relation spec S(-k) = -spec S(k) does not "
                     f"hold at the worst k -> WARN")
        status = "WARN"
    else:
        notes.append(f"max|sorted eig S(-k) + reverse sorted eig S(k)| = "
                     f"{res['max_dev']:.3e} <= pass_tol {pass_tol:g} over "
                     f"{res['n_pairs']} {{k,-k}} pair(s) -> PASS")
        status = "PASS"
    if kram is not None:
        notes.append(f"kramers_points: {kram['n']} TRIM among "
                     f"{len(_as_kpts(kpts))} k points "
                     f"({', '.join(kram['labels']) if kram['labels'] else 'none'})")
    return dict(status=status, kramers=kram, max_dev=res["max_dev"],
                median_dev=res["median_dev"], worst_k=res["worst_k"],
                notes=notes, n_pairs=res["n_pairs"])
