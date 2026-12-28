# -*- coding: utf-8 -*-
"""Physics-validity diagnostics for the first-order van Vleck Hamiltonian.

Independent error/validity sources are reported separately and are never
collapsed into a single "harmonic convergence" flag:

``harmonic_truncation``
    Bessel/Fourier truncation of ``H(k,t)`` (``pmax``): matrix-weighted tail
    weight plus an explicit ``pmax -> pmax+2`` eigenvalue check.
``k_mesh_discretization``
    Brillouin-zone sampling error of band edges / gaps (supplied measurement).
``high_frequency_expansion``
    Smallness of the 1/omega correction relative to ``hbar*omega`` and to the
    smallest **non-degenerate** level spacing.  Intrinsic near-degenerate
    subspaces (splittings ``<= near_degenerate_ev``, e.g. a Dirac/Kramers
    point or the target two-level subspace) are excluded from the gap
    denominator: the van Vleck correction is what splits such a subspace, so
    its internal zero/eigen-small splitting is not a failure criterion; the
    expansion parameter there is ``||corr||/(hbar*omega)``.  Harmonic
    convergence alone does **not** imply that the 1/omega expansion is
    valid; this component is separate.
``photon_resonance``
    Genuine one-/multi-photon resonance channels evaluated with eigenstates
    of the **time-averaged** Hamiltonian ``H_0(k)``, with detuning
    ``Delta = E_m + p*hw - E_n`` and coupling ``V = |<m|H_p(k)|n>|``.
    Near-degenerate pairs are recorded for diagnostics but only significant
    resonant couplings/ratios decide the status.
``wannier_interpolation``
    Measured DFT-to-Wannier fit/interpolation error supplied by the caller.
    The exported-HR read-back residual is a format check and is reported
    separately (``export_validation`` / ``validity_diagnostics.hr_readback``);
    when no fit error is supplied this component stays ``NOT_EVALUATED``.
``exact_solver_check``
    Optional time-evolution / Sambe vs van Vleck cross-check at the listed
    ``exact_kpoints`` (``do_quasi`` / ``do_exact``); ``NOT_REQUESTED`` when
    not run.  This is a local verification at those k points only, never a
    whole-Brillouin-zone PASS.

Shared status vocabulary (used by JSON and ``gap_report.csv`` alike):
``NOT_REQUESTED`` (option off), ``NOT_EVALUATED`` (requested but no metric
computed), ``EXECUTED`` (solver actually ran; execution flag, not a verdict),
``PASS``, ``FAIL``, ``UNVERIFIED`` (matching/grading inconclusive), and
``NOT_VALIDATED`` (overall physics validity not established).

All thresholds live in :class:`ValidityThresholds` and can be overridden from
the config ``validity`` block.  :func:`build_validity_report` returns an
overall ``physics_status`` that is ``VALIDATED_NONRESONANT`` only when every
component passes *and* no strong resonance is present; otherwise it is
``NOT_VALIDATED``.  Software/format correctness is deliberately kept out of
this status (see ``implementation_status`` in the export validation report).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import numpy as np

__all__ = [
    "ValidityThresholds",
    "photon_resonance_diagnostics",
    "build_validity_report",
    "STATUS_VOCABULARY",
    "normalize_status",
]

#: Canonical status vocabulary shared by result.json and gap_report.csv.
STATUS_VOCABULARY = (
    "NOT_REQUESTED", "NOT_EVALUATED", "EXECUTED", "PASS", "FAIL",
    "UNVERIFIED", "NOT_VALIDATED",
)


def normalize_status(value):
    """Map a component/match status into :data:`STATUS_VOCABULARY`.

    ``WARN`` and unrecognized inconclusive verdicts become ``UNVERIFIED``;
    ``NOT_EVALUATED`` / ``NOT_REQUESTED`` / ``PASS`` / ``FAIL`` /
    ``NOT_VALIDATED`` are preserved.  ``VALIDATED_NONRESONANT`` (the legacy
    overall physics_status) is kept verbatim so existing consumers remain
    compatible; use ``validity_status`` for the normalized PASS/NOT_VALIDATED
    verdict.
    """
    if value is None:
        return "NOT_EVALUATED"
    s = str(value).split(":")[0].strip().upper()
    if s in STATUS_VOCABULARY or s == "VALIDATED_NONRESONANT":
        return s
    if s == "WARN":
        return "UNVERIFIED"
    return "UNVERIFIED"


@dataclass(frozen=True)
class ValidityThresholds:
    # harmonic / Bessel truncation
    bessel_tail_warn: float = 1e-3
    bessel_tail_fail: float = 1e-2
    pmax_eig_warn_ev: float = 1e-4
    pmax_eig_fail_ev: float = 1e-3
    # high-frequency 1/omega expansion
    hf_ratio_warn: float = 0.10
    hf_ratio_fail: float = 0.50
    hf_gap_ratio_warn: float = 0.10
    hf_gap_ratio_fail: float = 0.50
    # photon resonance
    resonance_detuning_ev: float = 0.05
    resonance_coupling_ev: float = 0.01
    resonance_floor_ev: float = 0.02
    resonance_ratio_warn: float = 0.10
    resonance_ratio_fail: float = 0.50
    near_degenerate_ev: float = 1e-3
    # k-mesh sampling
    kgrid_gap_warn_ev: float = 5e-4
    kgrid_gap_fail_ev: float = 2e-3
    # Wannier interpolation / input consistency (DFT-to-Wannier fit error)
    wannier_warn_ev: float = 1e-3
    wannier_fail_ev: float = 1e-2
    # Exact Floquet solver cross-check (time evolution / Sambe vs van Vleck)
    exact_solver_warn_ev: float = 5e-4
    exact_solver_fail_ev: float = 2e-3
    # Floquet tracking
    tracking_min_overlap: float = 0.5
    tracking_margin: float = 0.05

    @classmethod
    def from_dict(cls, data=None, base: "ValidityThresholds | None" = None):
        """Build thresholds from a config dict (unknown keys are refused)."""
        obj = base if base is not None else cls()
        if not data:
            return obj
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown validity threshold(s): {', '.join(unknown)}; "
                f"known: {', '.join(sorted(known))}")
        vals = {f.name: getattr(obj, f.name) for f in fields(cls)}
        for k, v in data.items():
            vals[k] = float(v)
        return cls(**vals)

    def to_dict(self):
        return asdict(self)


def _grade(value, warn, fail, higher_is_better=False):
    """Return PASS/WARN/FAIL for a scalar threshold comparison."""
    if value is None:
        return "NOT_EVALUATED"
    v = float(value)
    if higher_is_better:
        if v >= fail:
            return "PASS"
        return "FAIL" if v < warn else "WARN"
    if v <= warn:
        return "PASS"
    return "FAIL" if v > fail else "WARN"


def _herm_residual(H):
    return float(np.max(np.abs(np.asarray(H) - np.asarray(H).conj().T)))


def photon_resonance_diagnostics(model, drive, k, n_occ=None, target_bands=None,
                                 thresholds: ValidityThresholds | None = None,
                                 p_max: int = 3, pmax: int | None = None,
                                 top_channels: int = 5) -> dict:
    """Near-degenerate and photon-resonance diagnostics at one k point.

    The reference basis is the eigenbasis of the *time-averaged* Hamiltonian
    ``H_0(k) = (1/T) int H(k,t) dt`` (not the static Hamiltonian), because the
    high-frequency expansion is built around ``H_0``.
    """
    th = thresholds or ValidityThresholds()
    from .evolution import hkt_components
    nw = int(model.nw)
    p_use = max(int(p_max), 2) if pmax is None else max(int(pmax), int(p_max))
    Hp = hkt_components(model, drive, k, pmax=p_use)
    H0 = np.asarray(Hp[0], complex)
    H0 = 0.5 * (H0 + H0.conj().T)
    ev, vec = np.linalg.eigh(H0)
    if target_bands is None:
        if n_occ is not None:
            lo = max(0, int(n_occ) - 4)
            hi = min(nw, int(n_occ) + 4)
            target = list(range(lo, hi))
        else:
            target = list(range(nw))
    else:
        target = [int(b) for b in target_bands]
    target = [b for b in target if 0 <= b < nw]

    # near-degenerate pairs inside the target window
    near_pairs = []
    for i in range(len(target)):
        for j in range(i + 1, len(target)):
            a, b = target[i], target[j]
            sp = float(abs(ev[a] - ev[b]))
            if sp <= th.near_degenerate_ev:
                near_pairs.append(dict(bands_1based=[a + 1, b + 1],
                                       splitting_ev=sp))

    channels = []
    per_band = {}
    weak_near = 0
    for p in list(range(-int(p_max), 0)) + list(range(1, int(p_max) + 1)):
        if p not in Hp:
            continue
        Vp = np.abs(vec.conj().T @ Hp[p] @ vec)           # (m, n)
        # Delta[m,n] = E_m + p*hw - E_n.  p<0: absorption; p>0: emission.
        delta = np.abs(ev[:, None] + p * drive.hw - ev[None, :])
        mask_sig = Vp >= th.resonance_coupling_ev
        mask_strong = mask_sig & (delta <= th.resonance_detuning_ev)
        mask_weak = (~mask_sig) & (delta <= th.resonance_detuning_ev)
        for n in target:
            weak_near += int(np.sum(mask_weak[:, n]))
            rows = np.where(mask_sig[:, n])[0]
            if rows.size == 0:
                continue
            for m in rows:
                ratio = float(Vp[m, n] / max(float(delta[m, n]),
                                             th.resonance_floor_ev))
                ch = dict(
                    target_band_1based=int(n + 1), partner_band_1based=int(m + 1),
                    p=int(p), detuning_ev=float(ev[m] + p * drive.hw - ev[n]),
                    matrix_element_ev=float(Vp[m, n]),
                    ratio=ratio,
                    strong_resonance=bool(delta[m, n] <=
                                          th.resonance_detuning_ev),
                )
                channels.append(ch)
                per_band.setdefault(str(n + 1), []).append(ch)
        del Vp, delta

    sig = channels
    strong = [c for c in sig if c["strong_resonance"]]
    max_ratio = float(max((c["ratio"] for c in sig), default=0.0))
    min_det = float(min((abs(c["detuning_ev"]) for c in strong), default=None)) \
        if strong else None
    # sort channels per band for compact output
    top = sorted(sig, key=lambda c: (-c["ratio"], abs(c["detuning_ev"])))
    for key, lst in per_band.items():
        lst.sort(key=lambda c: (-c["ratio"], abs(c["detuning_ev"])))
        per_band[key] = lst[:top_channels]
    status = ("STRONG_RESONANCE" if strong else
              ("NEAR_DEGENERATE" if near_pairs else "NO_STRONG_RESONANCE"))
    valid = (len(strong) == 0 and max_ratio <= th.resonance_ratio_warn)
    return dict(
        k=[float(x) for x in np.asarray(k, float).reshape(3)],
        drive_hw_ev=float(drive.hw),
        p_range=[-int(p_max), int(p_max)],
        reference_basis="eigenbasis of time-averaged H_0(k)",
        target_bands_1based=[int(b + 1) for b in target],
        n_target_bands=len(target),
        n_significant_channels=int(len(sig)),
        n_strong_resonance_channels=int(len(strong)),
        n_near_resonant_insignificant_channels=int(weak_near),
        n_near_degenerate_pairs=int(len(near_pairs)),
        near_degenerate_pairs=near_pairs,
        max_matrix_element_ev=float(max((c["matrix_element_ev"] for c in sig),
                                        default=0.0)),
        min_abs_detuning_strong_ev=min_det,
        max_ratio_significant=max_ratio,
        status=status,
        resonance_valid=bool(valid),
        thresholds_used=dict(detuning_ev=th.resonance_detuning_ev,
                             coupling_ev=th.resonance_coupling_ev,
                             ratio_warn=th.resonance_ratio_warn,
                             floor_ev=th.resonance_floor_ev,
                             near_degenerate_ev=th.near_degenerate_ev),
        mean_energy_ev=float(np.mean(ev[target])) if target else None,
        min_energy_gap_ev=float(np.min(np.diff(np.sort(ev)))) if nw > 1 else None,
        top_channels=top[:top_channels],
        channels_by_band=per_band,
    )


# ------------------------------------------------------------------ report
def build_validity_report(*, model=None, drive=None, kpoints=None, n_occ=None,
                          thresholds: ValidityThresholds | None = None,
                          pmax: int | None = None,
                          bessel: dict | None = None,
                          pmax_eigen_diff_ev: float | None = None,
                          kgrid_gap_diff_ev: float | None = None,
                          kgrid_details: dict | None = None,
                          wannier_diff_ev: float | None = None,
                          wannier_notes: list | None = None,
                          exact_solvers: dict | None = None,
                          max_resonance_points: int = 8) -> dict:
    """Assemble the component-wise physics-validity report.

    Parameters that cannot be computed inside this function (k-mesh error,
    Wannier wsvec comparison) are passed in as measured numbers; ``None``
    leaves that component ``NOT_EVALUATED`` and therefore blocks an overall
    ``VALIDATED_NONRESONANT`` label (honest, never a silent pass).
    """
    th = thresholds or ValidityThresholds()
    comps = {}
    notes = []

    # 1) harmonic / Bessel truncation
    if bessel is not None:
        tail = bessel.get("truncation_residual_actual",
                          bessel.get("truncation_residual"))
        st = _grade(tail, th.bessel_tail_warn, th.bessel_tail_fail)
        if pmax_eigen_diff_ev is not None:
            st2 = _grade(pmax_eigen_diff_ev, th.pmax_eig_warn_ev,
                         th.pmax_eig_fail_ev)
            st = "FAIL" if "FAIL" in (st, st2) else _worst_warn(st, st2)
        else:
            st2 = "NOT_EVALUATED"
        comps["harmonic_truncation"] = dict(
            status=st, bessel_tail_at_gmax=bessel.get("truncation_residual"),
            bessel_tail_actual_bonds=tail,
            bessel_tail_weight_actual=bessel.get("truncation_tail_weight_actual"),
            gmax=bessel.get("gmax"), pmax=pmax,
            pmax_eigen_diff_ev=pmax_eigen_diff_ev,
            pmax_check_status=st2,
            thresholds=dict(tail_warn=th.bessel_tail_warn,
                            tail_fail=th.bessel_tail_fail,
                            pmax_eig_warn_ev=th.pmax_eig_warn_ev,
                            pmax_eig_fail_ev=th.pmax_eig_fail_ev),
            note=("harmonic convergence of the Fourier/Bessel series is NOT "
                  "by itself evidence that the 1/omega expansion is valid"))
    else:
        comps["harmonic_truncation"] = dict(
            status="NOT_EVALUATED", reason="no Bessel tail diagnostics supplied")
    notes.append("harmonic convergence is checked separately from the "
                 "high-frequency expansion validity")

    # 4) photon resonance + 3) high-frequency expansion
    res_list = []
    hf_list = []
    if model is not None and drive is not None and kpoints is not None:
        import warnings
        from .effective import effective_hamiltonian
        kp = np.atleast_2d(np.asarray(kpoints, float))
        if len(kp) > max_resonance_points:
            idx = np.linspace(0, len(kp) - 1, max_resonance_points).round().astype(int)
            kp = kp[np.unique(idx)]
        for k in kp:
            res_list.append(photon_resonance_diagnostics(
                model, drive, k, n_occ=n_occ, thresholds=th, pmax=pmax))
            Hp0, corr = _hf_components(model, drive, k, pmax=pmax)
            hf_list.append(_hf_diag(Hp0, corr, drive.hw, th))
        n_strong = int(sum(r["n_strong_resonance_channels"] for r in res_list))
        n_near = int(sum(r["n_near_degenerate_pairs"] for r in res_list))
        max_ratio = float(max((r["max_ratio_significant"] for r in res_list),
                              default=0.0))
        worst_res = "STRONG_RESONANCE" if n_strong else (
            "NEAR_DEGENERATE" if n_near else "NO_STRONG_RESONANCE")
        if n_strong:
            rst = "FAIL"
        elif max_ratio > th.resonance_ratio_fail:
            rst = "FAIL"
        elif max_ratio > th.resonance_ratio_warn:
            rst = "WARN"
        else:
            rst = "PASS"
        comps["photon_resonance"] = dict(
            status=rst, worst_status=worst_res,
            resonance_valid=bool(not n_strong and
                                 max_ratio <= th.resonance_ratio_warn),
            n_strong_resonance_channels=n_strong,
            n_near_degenerate_pairs=n_near,
            max_ratio_significant=max_ratio,
            resonance_points_checked=int(len(res_list)),
            reference="eigenbasis of time-averaged H_0(k)",
            near_degenerate_note=(
                "near-degenerate pairs are reported separately as a "
                "degenerate-subspace diagnostic; only strong or "
                "significant resonant channels affect this status"),
            thresholds=dict(detuning_ev=th.resonance_detuning_ev,
                            coupling_ev=th.resonance_coupling_ev,
                            ratio_warn=th.resonance_ratio_warn,
                            ratio_fail=th.resonance_ratio_fail),
            details=res_list)
        hf_fail = sum(1 for h in hf_list if h["status"] == "FAIL")
        hf_warn = sum(1 for h in hf_list if h["status"] == "WARN")
        hf_ratio = float(max(h["ratio_hw"] for h in hf_list))
        hf_gap_ratio = float(max(h["ratio_gap"] if h["ratio_gap"] is not None
                                 else 0.0 for h in hf_list))
        st = ("FAIL" if hf_fail else ("WARN" if hf_warn else "PASS"))
        comps["high_frequency_expansion"] = dict(
            status=st, correction_size_ev=float(max(h["correction_ev"]
                                                    for h in hf_list)),
            max_corr_over_hw=hf_ratio, max_corr_over_gap=hf_gap_ratio,
            n_points_near_degenerate_subspace=int(sum(
                1 for h in hf_list if h.get("near_degenerate_subspace"))),
            thresholds=dict(ratio_hw_warn=th.hf_ratio_warn,
                            ratio_hw_fail=th.hf_ratio_fail,
                            ratio_gap_warn=th.hf_gap_ratio_warn,
                            ratio_gap_fail=th.hf_gap_ratio_fail,
                            near_degenerate_ev=th.near_degenerate_ev),
            details=hf_list,
            note=("||H_eff - H_0|| must be small compared with hbar*omega and "
                  "with the smallest non-degenerate level spacing; zero or "
                  "near-degenerate splittings inside a target subspace "
                  "(<= near_degenerate_ev) are excluded from the gap "
                  "criterion and treated as a degenerate-subspace diagnostic, "
                  "not as a high-frequency failure; a converged harmonic "
                  "truncation does not test this"))
    else:
        comps["photon_resonance"] = dict(
            status="NOT_EVALUATED",
            reason="model/drive/kpoints not supplied")
        comps["high_frequency_expansion"] = dict(
            status="NOT_EVALUATED",
            reason="model/drive/kpoints not supplied")

    # 2) k-mesh discretisation
    if kgrid_gap_diff_ev is not None:
        st = _grade(kgrid_gap_diff_ev, th.kgrid_gap_warn_ev,
                    th.kgrid_gap_fail_ev)
        comps["k_mesh_discretization"] = dict(
            status=st, gap_diff_ev=float(kgrid_gap_diff_ev),
            thresholds=dict(warn_ev=th.kgrid_gap_warn_ev,
                            fail_ev=th.kgrid_gap_fail_ev),
            details=kgrid_details or {})
    else:
        comps["k_mesh_discretization"] = dict(
            status="NOT_EVALUATED",
            reason="no coarse/fine grid gap comparison supplied")

    # 5) Wannier interpolation / input fit (DFT-to-Wannier fit error only;
    #    the exported-HR read-back residual is a format check and is reported
    #    separately under export_validation, never as this component)
    if wannier_diff_ev is not None:
        st = _grade(wannier_diff_ev, th.wannier_warn_ev, th.wannier_fail_ev)
        if any("unconverged" in str(w).lower()
               or "not converge" in str(w).lower()
               or "no gamma" in str(w).lower()
               or "no_gamma" in str(w).lower()
               for w in (wannier_notes or [])):
            st = "WARN" if st == "PASS" else st
        comps["wannier_interpolation"] = dict(
            status=st, static_or_effective_diff_ev=wannier_diff_ev,
            thresholds=dict(warn_ev=th.wannier_warn_ev,
                            fail_ev=th.wannier_fail_ev),
            notes=list(wannier_notes or []))
    else:
        comps["wannier_interpolation"] = dict(
            status="NOT_EVALUATED",
            reason=("DFT-to-Wannier fit error was not supplied; the "
                    "exported-HR read-back residual is a separate format "
                    "check in export_validation and is not a fit error"),
            static_or_effective_diff_ev=None,
            notes=list(wannier_notes or []))

    # 6) exact Floquet solver cross-check (only when requested/executed)
    if exact_solvers is not None and (exact_solvers.get("do_quasi")
                                      or exact_solvers.get("do_exact")):
        metrics = {}
        match_status = {}
        unverified_reasons = {}
        if exact_solvers.get("do_quasi"):
            val = exact_solvers.get(
                "max_sambe_vs_evolution_quasienergy_diff_ev")
            metrics["solver_consistency_ev"] = (
                None if val is None else float(val))
            match_status["sambe_vs_evolution"] = exact_solvers.get(
                "sambe_match_status", "MATCHED" if val is not None
                else "UNVERIFIED")
            if exact_solvers.get("sambe_unverified_reasons"):
                unverified_reasons["sambe_vs_evolution"] = list(
                    exact_solvers["sambe_unverified_reasons"])
        if exact_solvers.get("do_exact"):
            val = exact_solvers.get("max_evolution_vs_van_vleck_diff_ev")
            metrics["van_vleck_error_ev"] = (
                None if val is None else float(val))
            match_status["evolution_vs_van_vleck"] = exact_solvers.get(
                "exact_match_status", "MATCHED" if val is not None
                else "UNVERIFIED")
            if exact_solvers.get("exact_unverified_reasons"):
                unverified_reasons["evolution_vs_van_vleck"] = list(
                    exact_solvers["exact_unverified_reasons"])
        statuses = []
        for val in metrics.values():
            statuses.append(_grade(val, th.exact_solver_warn_ev,
                                   th.exact_solver_fail_ev))
        unverified_match = any(str(x).startswith("UNVERIFIED")
                               for x in match_status.values())
        if not statuses or any(x == "NOT_EVALUATED" for x in statuses):
            st_exact = "NOT_EVALUATED"
        elif unverified_match or any(x == "WARN" for x in statuses):
            st_exact = "UNVERIFIED"
        elif any(x == "FAIL" for x in statuses):
            st_exact = "FAIL"
        else:
            st_exact = "PASS"
        comps["exact_solver_check"] = dict(
            status=st_exact,
            metrics=metrics,
            match_status=match_status,
            unverified_reasons=unverified_reasons,
            n_kpoints=exact_solvers.get("n_kpoints"),
            exact_kpoints=exact_solvers.get("exact_kpoints") or [],
            thresholds=dict(warn_ev=th.exact_solver_warn_ev,
                            fail_ev=th.exact_solver_fail_ev),
            note=("exact time-evolution/Sambe cross-check at the listed "
                  "exact_kpoints only (local verification, never a whole "
                  "Brillouin-zone PASS); evaluated only when do_quasi/"
                  "do_exact is enabled; unreliable spectrum matches stay "
                  "NOT_EVALUATED/UNVERIFIED"))
    else:
        comps["exact_solver_check"] = dict(
            status="NOT_REQUESTED",
            metrics={}, match_status={}, unverified_reasons={},
            n_kpoints=0, exact_kpoints=[],
            thresholds=dict(warn_ev=th.exact_solver_warn_ev,
                            fail_ev=th.exact_solver_fail_ev),
            note="do_quasi/do_exact was not requested")

    bad = [k for k, v in comps.items() if v["status"] in ("FAIL", "WARN")]
    not_eval = [k for k, v in comps.items() if v["status"] == "NOT_EVALUATED"]
    evaluated = {k: v for k, v in comps.items()
                 if v["status"] != "NOT_REQUESTED"}
    all_pass = bool(evaluated) and all(
        v["status"] == "PASS" for v in evaluated.values())
    physics_valid = bool(all_pass and
                         comps["photon_resonance"].get("resonance_valid", True))
    if physics_valid:
        overall = "VALIDATED_NONRESONANT"
        description = ("all evaluated error/validity components pass; the "
                       "first-order van Vleck result is reliable in the "
                       "non-resonant regime for the sampled points")
    elif not_eval:
        overall = "NOT_VALIDATED"
        description = ("not all error sources were evaluated ("
                       + ", ".join(not_eval) + "); cannot claim validity")
    elif any(v["status"] == "FAIL" for v in comps.values()):
        overall = "NOT_VALIDATED"
        description = ("at least one physics-validity component failed; "
                       "first-order van Vleck result is not reliable here")
    else:
        overall = "NOT_VALIDATED"
        description = ("approximation is borderline (WARN components: "
                       + ", ".join(bad) + "); not claimed as validated")
    return dict(
        schema="floquet_soc.physics_validity/1",
        physics_status=overall,
        physics_valid=physics_valid,
        description=description,
        components=comps,
        failed_or_warning=bad,
        not_evaluated=not_eval,
        thresholds=th.to_dict(),
        notes=notes,
        topology_status=("NOT_EVALUATED: topology is not computed by "
                         "this package"),
    )


def _worst_warn(a, b):
    if a == "FAIL" or b == "FAIL":
        return "FAIL"
    if a == "WARN" or b == "WARN":
        return "WARN"
    if a == "NOT_EVALUATED" or b == "NOT_EVALUATED":
        return "NOT_EVALUATED"
    return "PASS"


def _hf_components(model, drive, k, pmax=None):
    """Time-averaged ``H_0`` and first 1/omega correction at one k point.

    Uses the shared Fourier-component route (:func:`hkt_components`) so both
    Wannier/Peierls models and analytic continuum models (rotating-field
    two-level benchmark) are supported consistently with the solvers.
    """
    from .evolution import hkt_components
    p = 6 if pmax is None else max(int(pmax), 2)
    Hp = hkt_components(model, drive, k, pmax=p)
    H0 = np.asarray(Hp[0], complex)
    H0 = 0.5 * (H0 + H0.conj().T)
    corr = np.zeros_like(H0)
    for q in range(1, p + 1):
        if q in Hp and -q in Hp:
            corr += (Hp[q] @ Hp[-q] - Hp[-q] @ Hp[q]) / (q * drive.hw)
    return H0, corr


def _hf_diag(H0, corr, hw, th: ValidityThresholds):
    """Grade the 1/omega correction; separate near-degenerate subspaces.

    The gap denominator uses only splittings strictly greater than
    ``th.near_degenerate_ev`` (separated levels).  Near-degenerate clusters
    are recorded separately; their internal splitting is not a high-frequency
    failure.  Higher-order risk is still graded by ``ratio_hw`` and by
    ``ratio_gap`` for genuinely separated levels with the unchanged
    thresholds.
    """
    size = float(np.max(np.abs(corr))) if np.asarray(corr).size else 0.0
    ratio_hw = size / max(abs(float(hw)), 1e-12)
    eig = np.linalg.eigvalsh(0.5 * (np.asarray(H0, complex)
                                    + np.asarray(H0, complex).conj().T))
    sp = np.diff(np.sort(eig))
    near = sp[sp <= float(th.near_degenerate_ev)]
    sep = sp[sp > float(th.near_degenerate_ev)]
    scale = float(sep.min()) if sep.size else None
    ratio_gap = size / scale if scale is not None else None
    st_hw = _grade(ratio_hw, th.hf_ratio_warn, th.hf_ratio_fail)
    st_gap = (_grade(ratio_gap, th.hf_gap_ratio_warn, th.hf_gap_ratio_fail)
              if ratio_gap is not None else "NOT_EVALUATED")
    status = "FAIL" if "FAIL" in (st_hw, st_gap) else (
        "WARN" if "WARN" in (st_hw, st_gap) else "PASS")
    return dict(
        correction_ev=size, correction_norm_over_hw=ratio_hw,
        ratio_hw=ratio_hw, hw_ev=float(hw),
        hw_ratio_status=st_hw,
        level_spacing_min_ev=scale, ratio_gap=ratio_gap,
        gap_ratio_status=st_gap,
        gap_criterion=("checked" if ratio_gap is not None
                       else "not_applicable"),
        near_degenerate_subspace=bool(near.size),
        near_degenerate_splittings_ev=[float(x) for x in near],
        hermiticity_residual_ev=_herm_residual(corr), status=status)
