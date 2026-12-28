# -*- coding: utf-8 -*-
"""Shared physics-validity and exact-solver diagnostics for v0.4.0/v0.4.1.

This module reuses the v0.3.2 validated diagnostics unchanged: the Parseval
Bessel tail from :func:`peierls_hr_components`, the ``pmax -> pmax+2``
eigenvalue check, the coarse/fine k-mesh gap comparison, the exported-HR
read-back residual, :func:`floquet_modes` (time evolution) and
:func:`sambe_modes` (Sambe Floquet matrix).  No physics formula is altered.

Every quantity that was not actually measured is passed as ``None`` to
:func:`build_validity_report`, so an unevaluated component becomes
``NOT_EVALUATED`` and can never produce a false ``VALIDATED_NONRESONANT``.
"""
from __future__ import annotations

import numpy as np

from ..drives.peierls import peierls_hr_components
from ..solvers.effective import effective_hamiltonian
from ..solvers.evolution import floquet_modes
from ..solvers.sambe import sambe_modes
from ..solvers.validity import ValidityThresholds, build_validity_report


class DiagnosticsError(RuntimeError):
    """A requested convergence or exact-solver check could not be completed."""


def _match_spectrum(a, b, hw):
    """One-to-one periodic matching of two physical quasienergy spectra.

    Equal-size finite spectra are matched with an optimal bijection
    (``linear_sum_assignment``) under the circular distance modulo ``hw``.
    Repeatedly matching several eigenvalues of one spectrum to the same
    eigenvalue of the other is impossible by construction.  If the two
    spectra have different dimensions or contain non-finite values, no
    reliable matching exists: ``max_diff_ev`` is ``None`` and the status says
    ``UNAVAILABLE`` instead of returning a misleading number.
    """
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    if a.size != b.size:
        return dict(status="UNAVAILABLE", max_diff_ev=None,
                    reason=(f"spectrum dimensions differ ({a.size} vs "
                            f"{b.size}); cannot form a one-to-one match"))
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return dict(status="UNAVAILABLE", max_diff_ev=None,
                    reason="non-finite quasienergy in spectrum")
    if a.size == 0:
        return dict(status="MATCHED", max_diff_ev=0.0, reason=None)
    hw = float(hw)
    d = np.abs(a[:, None] - b[None, :])
    d = d % hw
    d = np.minimum(d, hw - d)
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(d)
    return dict(status="MATCHED",
                max_diff_ev=float(np.max(d[rows, cols])), reason=None)


def _wrap_diff(a, b, hw):
    """Maximum one-to-one periodic distance between two physical spectra.

    Returns ``None`` when the spectra cannot be matched reliably (different
    dimension or non-finite values).  Never use this raw comparison for a
    Sambe extended space: select the physical branches with
    :func:`_match_sambe_branches` first.
    """
    return _match_spectrum(a, b, hw)["max_diff_ev"]


def _match_sambe_branches(evo_eps, sam, hw, n_phys):
    """Match physical Sambe branches (not photon replicas) one-to-one."""
    from ..solvers.sambe import match_sambe_quasienergies
    return match_sambe_quasienergies(evo_eps, sam, hw, n_phys=int(n_phys))


def _sample_kpoints(kpoints, limit=2):
    arr = np.atleast_2d(np.asarray(kpoints, float))
    if len(arr) <= limit:
        return arr
    idx = np.linspace(0, len(arr) - 1, limit).round().astype(int)
    return arr[np.unique(idx)]


def _heff_eigs(model, drive, k, pmax, m_sp, n_step):
    H = effective_hamiltonian(model, drive, k, vv_order=1,
                              n_harm=max(1, m_sp), n_step=n_step,
                              pmax=pmax, check_validity="warn")
    return np.linalg.eigvalsh(0.5 * (H + H.conj().T))


def compute_bessel_diagnostics(model, drive, pmax):
    """Parseval Bessel-tail diagnostics actually measured for this drive."""
    hr = peierls_hr_components(model, drive, pmax=int(pmax))
    return dict(
        truncation_residual=float(hr.get("truncation_residual", 0.0)),
        truncation_residual_actual=float(
            hr.get("truncation_residual_actual", 0.0)),
        truncation_tail_weight_actual=float(
            hr.get("truncation_tail_weight_actual", 0.0)),
        gmax=float(hr.get("gmax", 0.0)), pmax=int(pmax))


def compute_pmax_convergence(model, drive, kpoints, pmax, m_sp, n_step):
    """Measured ``pmax`` vs ``pmax+2`` eigenvalue difference (eV)."""
    worst = 0.0
    for k in _sample_kpoints(kpoints, 2):
        e1 = _heff_eigs(model, drive, k, pmax, m_sp, n_step)
        e2 = _heff_eigs(model, drive, k, int(pmax) + 2, m_sp, n_step)
        worst = max(worst, float(np.max(np.abs(e1 - e2))))
    return worst


def compute_exact_solvers(model, drive, kpoints, *, pmax, n_step,
                          m_sp, do_quasi=False, do_exact=False,
                          n_harm=3, max_points=2):
    """Actually invoke Sambe and/or time-evolution solvers when requested.

    Returns a structured record with explicit ``EXECUTED`` / ``NOT_REQUESTED``
    flags.  Any failure raises :class:`DiagnosticsError` instead of silently
    marking a requested solver as done.  The comparison itself uses one-to-one
    periodic matching for equal-dimension physical spectra and physical-branch
    (photon-replica-aware) matching for the Sambe extended space; when no
    reliable matching is possible the corresponding metric is omitted and the
    match status is ``UNVERIFIED``.
    """
    out = dict(
        do_quasi=bool(do_quasi), do_exact=bool(do_exact),
        quasi_status="EXECUTED" if do_quasi else "NOT_REQUESTED",
        exact_status="EXECUTED" if do_exact else "NOT_REQUESTED",
        n_kpoints=0, exact_kpoints=[], n_harm=int(n_harm),
        n_step=int(n_step), pmax=int(pmax))
    if not (do_quasi or do_exact):
        return out
    ks = _sample_kpoints(kpoints, max_points)
    out["exact_kpoints"] = [k.tolist() for k in ks]
    sambe_vs_evo = []
    sambe_statuses = []
    sambe_unverified = []
    exact_vs_vv = []
    exact_statuses = []
    exact_unverified = []
    for k in ks:
        evo = None
        if do_exact:
            try:
                evo = floquet_modes(model, drive, k, n_step=int(n_step),
                                    pmax=int(pmax))
            except Exception as exc:                       # noqa: BLE001
                raise DiagnosticsError(
                    "do_exact: time-evolution solver failed: "
                    f"{exc}") from exc
            e_vv = _heff_eigs(model, drive, k, pmax, m_sp, n_step)
            eps = np.asarray(evo["eps"], float)
            match = _match_spectrum(eps, e_vv, drive.hw)
            if match["max_diff_ev"] is None:
                exact_unverified.append(match["reason"])
            else:
                exact_vs_vv.append(float(match["max_diff_ev"]))
                exact_statuses.append("MATCHED")
        if do_quasi:
            try:
                sam = sambe_modes(model, drive, k, n_harm=int(n_harm),
                                  pmax=max(int(pmax), 2 * int(n_harm)))
            except Exception as exc:                       # noqa: BLE001
                raise DiagnosticsError(
                    "do_quasi: Sambe solver failed: "
                    f"{exc}") from exc
            if evo is None:
                try:
                    evo = floquet_modes(model, drive, k,
                                        n_step=int(n_step), pmax=int(pmax))
                except Exception as exc:                   # noqa: BLE001
                    raise DiagnosticsError(
                        "do_quasi: reference time-evolution solver failed: "
                        f"{exc}") from exc
            evo_eps = np.asarray(evo.get("eps_u", evo["eps"]), float)
            match = _match_sambe_branches(evo_eps, sam, drive.hw,
                                          int(model.nw))
            st = str(match.get("status", "AMBIGUOUS_MODES"))
            sambe_statuses.append(st)
            if st in ("MATCHED", "MISMATCH"):
                sambe_vs_evo.append(float(match["max_mismatch_ev"]))
            else:
                reason = "; ".join(match.get("reasons") or []) or st
                sambe_unverified.append(reason)
    out["n_kpoints"] = int(len(ks))
    if sambe_statuses:
        if sambe_unverified:
            out["sambe_match_status"] = "UNVERIFIED"
            out["sambe_unverified_reasons"] = sambe_unverified
        else:
            out["sambe_match_status"] = (
                "MISMATCH" if "MISMATCH" in sambe_statuses else "MATCHED")
            out["max_sambe_vs_evolution_quasienergy_diff_ev"] = max(
                sambe_vs_evo)
    if exact_statuses or exact_unverified:
        if exact_unverified:
            out["exact_match_status"] = "UNVERIFIED"
            out["exact_unverified_reasons"] = exact_unverified
        else:
            out["exact_match_status"] = "MATCHED"
            out["max_evolution_vs_van_vleck_diff_ev"] = max(exact_vs_vv)
    return out


def compute_rigorous_convergence(model, drive, kpoints, *, pmax, n_step,
                                 m_sp, n_harm=3):
    """Measured time-step and photon-sector convergence (v0.3.2 checks).

    Every spectrum comparison is one-to-one; Sambe extended-space spectra are
    first reduced to their physical photon branches.  Unreliable matches are
    reported as ``UNVERIFIED`` with no numeric value instead of guessing.
    """
    ks = _sample_kpoints(kpoints, 2)
    dt_worst = 0.0
    dt_unverified = []
    photon_unverified = []
    sambe_worst = {}
    evo_cache = []
    for k in ks:
        e1 = floquet_modes(model, drive, k, n_step=int(n_step),
                           pmax=int(pmax))["eps"]
        e2 = floquet_modes(model, drive, k, n_step=2 * int(n_step),
                           pmax=int(pmax))["eps"]
        match = _match_spectrum(e1, e2, drive.hw)
        if match["max_diff_ev"] is None:
            dt_unverified.append(match["reason"])
        else:
            dt_worst = max(dt_worst, float(match["max_diff_ev"]))
        evo_cache.append(e1)
    for M in (int(n_harm), int(n_harm) + 1):
        worst = 0.0
        unverified_M = False
        for k, evo in zip(ks, evo_cache):
            sam = sambe_modes(model, drive, k, n_harm=M,
                              pmax=max(int(pmax), 2 * M))
            match = _match_sambe_branches(np.asarray(evo, float), sam,
                                          drive.hw, int(model.nw))
            st = str(match.get("status", "AMBIGUOUS_MODES"))
            if st in ("MATCHED", "MISMATCH"):
                worst = max(worst, float(match["max_mismatch_ev"]))
            else:
                unverified_M = True
                reason = "; ".join(match.get("reasons") or []) or st
                photon_unverified.append(f"M={M}: {reason}")
        sambe_worst[str(M)] = None if unverified_M else worst
    if dt_unverified:
        dt_value, dt_status = None, "UNVERIFIED"
    else:
        dt_value = dt_worst
        dt_status = "PASS" if dt_worst <= 1e-4 else "UNCONVERGED"
    if photon_unverified:
        change, ph_status = None, "UNVERIFIED"
    else:
        change = abs(sambe_worst[str(int(n_harm) + 1)]
                     - sambe_worst[str(int(n_harm))])
        ph_status = "PASS" if change <= 1e-4 else "UNCONVERGED"
    return dict(
        time_step=dict(n_step=[int(n_step), 2 * int(n_step)],
                       max_quasienergy_diff_ev=dt_value,
                       match_status=("UNVERIFIED" if dt_unverified
                                     else "MATCHED"),
                       unverified_reasons=dt_unverified or None,
                       status=dt_status),
        photon_sectors=dict(
            n_harm=[int(n_harm), int(n_harm) + 1],
            max_mismatch_vs_evolution_ev=sambe_worst,
            change_ev=change,
            match_status=("UNVERIFIED" if photon_unverified else "MATCHED"),
            unverified_reasons=photon_unverified or None,
            status=ph_status))


def evaluate_validity(*, model, drive, kpoints, n_occ, params, cfg=None,
                      mode="standard", export_validation=None,
                      kgrid_gap_diff_ev=None, kgrid_details=None,
                      wannier_notes=None, wannier_diff_ev=None,
                      exact_solvers=None, exact_kpoints=None) -> dict:
    """Assemble an honest ``build_validity_report`` result plus diagnostics.

    Unevaluated errors are ``None``; ``fast`` is explicitly a preliminary
    screen and never claims ``VALIDATED_NONRESONANT``.
    """
    th = ValidityThresholds.from_dict((cfg or {}).get("validity"))
    fs = dict((cfg or {}).get("field_scan") or {})
    pmax = int(params["pmax"])
    ksample = _sample_kpoints(kpoints, 8)
    diag = dict(mode=mode, bessel=None, pmax_eigen_diff_ev=None,
                kgrid_gap_diff_ev=kgrid_gap_diff_ev,
                kgrid_details=kgrid_details,
                wannier_diff_ev=(None if wannier_diff_ev is None
                                 else float(wannier_diff_ev)),
                hr_readback=None, exact_solvers=None, exact_kpoints=None,
                rigorous_convergence=None)
    try:
        diag["bessel"] = compute_bessel_diagnostics(model, drive, pmax)
    except Exception as exc:                               # noqa: BLE001
        diag["bessel_error"] = str(exc)
        diag["bessel"] = None

    if mode != "fast":
        try:
            diag["pmax_eigen_diff_ev"] = compute_pmax_convergence(
                model, drive, ksample, pmax, params["m_sp"],
                params["n_step"])
        except Exception as exc:                           # noqa: BLE001
            diag["pmax_error"] = str(exc)

    if export_validation:
        # Format/read-back residual of the exported wannier90_hr.dat.  This is
        # deliberately NOT stored as wannier_diff_ev (DFT-to-Wannier fit error).
        diag["hr_readback"] = dict(
            status=export_validation.get("status"),
            max_matrix_abs_diff_ev=export_validation.get(
                "max_matrix_abs_diff_ev"),
            max_spectral_abs_diff_ev=export_validation.get(
                "max_spectral_abs_diff_ev"),
            max_hermiticity_ev=export_validation.get("max_hermiticity_ev"),
            note=("HR export read-back error (file format check); not a "
                  "DFT-to-Wannier fitting error"))
    diag["wannier_notes"] = (list(wannier_notes)
                             if wannier_notes is not None else None)

    do_quasi = bool(fs.get("do_quasi", False))
    do_exact = bool(fs.get("do_exact", False))
    if exact_solvers is not None:
        diag["exact_solvers"] = exact_solvers
        if exact_kpoints is not None:
            diag["exact_kpoints"] = np.atleast_2d(
                np.asarray(exact_kpoints, float)).tolist()
    elif do_quasi or do_exact:
        ks = (np.atleast_2d(np.asarray(exact_kpoints, float))
              if exact_kpoints is not None else ksample)
        diag["exact_kpoints"] = np.asarray(ks, float).tolist()
        try:
            diag["exact_solvers"] = compute_exact_solvers(
                model, drive, ks, pmax=pmax,
                n_step=int(params["n_step"]), m_sp=int(params["m_sp"]),
                do_quasi=do_quasi, do_exact=do_exact,
                n_harm=int(fs.get("exact_n_harm", params["m_sp"])))
        except DiagnosticsError as exc:
            diag["exact_solvers_error"] = str(exc)
            raise

    if mode == "rigorous":
        try:
            diag["rigorous_convergence"] = compute_rigorous_convergence(
                model, drive, ksample, pmax=pmax,
                n_step=int(params["n_step"]), m_sp=int(params["m_sp"]),
                n_harm=int(fs.get("exact_n_harm", 3)))
        except Exception as exc:                           # noqa: BLE001
            diag["rigorous_convergence_error"] = str(exc)

    try:
        rep = build_validity_report(
            model=model, drive=drive, kpoints=ksample, n_occ=n_occ,
            thresholds=th, pmax=pmax, bessel=diag["bessel"],
            pmax_eigen_diff_ev=diag["pmax_eigen_diff_ev"],
            kgrid_gap_diff_ev=diag["kgrid_gap_diff_ev"],
            kgrid_details=diag["kgrid_details"],
            wannier_diff_ev=diag["wannier_diff_ev"],
            wannier_notes=diag["wannier_notes"],
            exact_solvers=diag["exact_solvers"])
    except Exception as exc:                               # noqa: BLE001
        rep = dict(schema="floquet_soc.physics_validity/1",
                   physics_status="NOT_VALIDATED",
                   physics_valid=False,
                   description=f"validity evaluation failed: {exc}",
                   components={}, failed_or_warning=["evaluation_error"],
                   not_evaluated=[], thresholds=th.to_dict(),
                   topology_status="NOT_EVALUATED", error=str(exc))

    if mode == "fast":
        rep["physics_status"] = "NOT_VALIDATED"
        rep["physics_valid"] = False
        rep["description"] = (
            "fast mode is a preliminary screen only; convergence checks "
            "were not evaluated")
        rep["mode_note"] = ("fast: pmax+2, k-grid and Wannier diagnostics "
                            "are NOT_EVALUATED")
    elif diag.get("bessel_error") or diag.get("pmax_error") or \
            diag.get("rigorous_convergence_error"):
        rep["physics_status"] = "NOT_VALIDATED"
        rep["physics_valid"] = False
    return dict(report=rep, diagnostics=diag)
