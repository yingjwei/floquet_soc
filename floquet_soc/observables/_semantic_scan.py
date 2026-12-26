# -*- coding: utf-8 -*-
"""Semantic layer for < 5 meV materials: what each number may be used for.

Why this module exists
----------------------
For a material whose gap-edge pairs are degenerate to within a few meV the
single-band vocabulary (VBM/CBM/...) stops being meaningful.  The historical
reaction was to delete the affected results; this layer replaces that: the
numbers stay, and every one of them is tagged with the level at which it may be
cited.  Nothing here deletes, moves or hides a file.

Three independent dimensions (they must not be collapsed into one boolean)
--------------------------------------------------------------------------
``matching_quality``   overlap / w_main / w_sum / unitarity of the Floquet
                       matching.  This is about the **solver**: a perfect match
                       says the numerics are fine, nothing about the physics.
``label_determinacy``  static_gap / tol.  This is about the **label**: below 1
                       the band cannot be called "the VBM" at all.
``subspace_validity``  projection completeness and the internal splitting
                       spectrum of the degenerate block.  This is about the
                       **subspace**: the only language still available.

The separation exists because degenerate targets can have
``reliable=False`` yet ``overlap=1.0`` and ``w_main=1.0``.  The matching is
ideal; only the single-band *label* is undecidable.

Five label classes
------------------
``single_band_valid``         ``static_gap >= tol``
``symmetry_forced_exact``     a Kramers-forcing symmetry holds and
                              ``static_gap < 1e-8 eV`` (exact Kramers
                              degeneracy, e.g. a PT-symmetric crystal)
``symmetry_forced_residual``  the same symmetry holds and
                              ``1e-8 <= gap < tol`` (interpolation residual)
``near_degenerate_subspace``  not a TRIM (or TRS unknown), ``gap < tol``
``insufficient_evidence``     non-finite gap, missing spin operator, missing
                              ``num_electrons`` or missing band window

Why TRIM matters
----------------
At a time-reversal invariant momentum (``k = -k`` modulo a reciprocal lattice
vector) time-reversal symmetry forces every band to be (at least) twofold
degenerate.  A splitting measured there is therefore symmetry-forbidden: it is a
Fourier-interpolation / numerical residual, never SOC splitting.  A PT-symmetric
crystal gives exactly ``0.0`` on its mesh; a 4x4x4 Fourier-interpolated SOC model gives
0.1-0.4 meV residuals.  Real SOC splittings must be measured away from the
TRIM, e.g. midway along Gamma->K.

``reliable`` (``static_gap >= floquet_match_tol`` inside ``run_points``) is
reported but never used as a classifier: it thresholds the very gap whose
meaning this module qualifies.  The Markdown report lives in ``_semantic_report``.
"""
from __future__ import annotations

import numpy as np

from ._decomp_utils import _finite, _is_trim, _stats, _worst, to_plain
from .floquet_points import make_drive
from .floquet_spin import floquet_spin_observables

#: gap below which a single-band label stops being a meaningful object (eV)
SEMANTIC_GAP_TOL = 5e-3
#: |gap| below which a TRIM is treated as *exactly* degenerate (eV)
SEMANTIC_TRIM_TOL = 1e-8
#: photon weight / overlap thresholds for the matching-quality dimension
SEMANTIC_WMAIN_MIN = 0.5
SEMANTIC_OVERLAP_GOOD = 0.9
#: subspace projection thresholds (see SUBSPACE_CRITERION)
SUBSPACE_COMPLETENESS_MIN = 0.5
SUBSPACE_COMPLETENESS_GOOD = 0.9
SUBSPACE_OVERLAP_GOOD = 0.9
SUBSPACE_UNITARITY_MAX = 1e-8

CLASS_SINGLE = "single_band_valid"
CLASS_TRIM_EXACT = "symmetry_forced_exact"
CLASS_TRIM_RESIDUAL = "symmetry_forced_residual"
CLASS_NEAR = "near_degenerate_subspace"
CLASS_NO_EVIDENCE = "insufficient_evidence"
CLASSES = (CLASS_SINGLE, CLASS_TRIM_EXACT, CLASS_TRIM_RESIDUAL, CLASS_NEAR,
           CLASS_NO_EVIDENCE)

#: which availability level each class permits (usable / subspace-only / not)
AVAILABILITY = {
    CLASS_SINGLE: "usable",
    CLASS_TRIM_EXACT: "subspace_only",
    CLASS_TRIM_RESIDUAL: "subspace_only",
    CLASS_NEAR: "subspace_only",
    CLASS_NO_EVIDENCE: "not_usable",
}
AVAILABILITY_LABEL = {"usable": "usable", "subspace_only": "subspace only",
                      "not_usable": "not usable"}

SEMANTIC_CRITERION = "\n".join([
    "1) insufficient_evidence: static_gap non-finite, or has_spin=False, or "
    "num_electrons/bands absent, or band_window=False",
    "2) single_band_valid: static_gap >= tol",
    "3) symmetry_forced_exact: a Kramers-forcing symmetry holds - (k is a TRIM "
    "and time_reversal) or (time_reversal and inversion, i.e. PT, which forces "
    "the degeneracy at every k) - and 0 <= static_gap < 1e-8 eV",
    "4) symmetry_forced_residual: the same symmetry condition with "
    "1e-8 <= static_gap < tol (interpolation residual)",
    "5) near_degenerate_subspace: everything else with static_gap < tol "
    "(no Kramers-forcing symmetry, or its flags are unknown)",
    "reliable (static_gap >= floquet_match_tol) is reported but never used as "
    "a classifier; overlap/w_main/unitarity are reported as matching_quality, "
    "not as label evidence",
])
SEMANTIC_SOURCE = (
    "floquet_soc/observables/_semantic_scan.py: sub-5 meV gap-edge pairs make "
    "single-band labels invalid (5 meV = floquet_match_tol default in "
    "tests/cases/soc_material/README.md); a residual of 0.43/4.54 meV is a "
    "Fourier-interpolation residual, not SOC splitting, and PT symmetry makes "
    "the SOC splitting NOT_APPLICABLE")
SUBSPACE_CRITERION = (
    "completeness = sum_i w_i / len(group) with w_i = ||P evec_i||^2 "
    "(1.0 = the subspace is spanned exactly by len(group) Floquet modes); "
    "NOT_VALIDATED if completeness < 0.5 or a value is non-finite; WARN if "
    "completeness < 0.9, min overlap < 0.9, unitarity error > 1e-8, the static "
    "group spread exceeds floquet_match_tol, or the degeneracy is "
    "symmetry-forced; PASS otherwise")


# --------------------------------------------------------------- small utils
def _cfg_time_reversal(cfg):
    if not isinstance(cfg, dict):
        return None
    value = (cfg.get("system") or {}).get("time_reversal")
    return None if value is None else bool(value)


def _cfg_has_spin(cfg):
    if not isinstance(cfg, dict):
        return None
    if (cfg.get("spin") or {}).get("source"):
        return True
    return True if cfg.get("kind") == "analytic" else None


def _cfg_num_electrons(cfg):
    return None if not isinstance(cfg, dict) else cfg.get("num_electrons")


def _cfg_inversion(cfg):
    if not isinstance(cfg, dict):
        return None
    value = (cfg.get("system") or {}).get("inversion")
    return None if value is None else bool(value)


def _kramers_forcing(trim, trs, inversion):
    """Which symmetry forces a twofold degeneracy here (``None`` if none does).

    ``trim+trs``: k is a time-reversal invariant momentum and the system is
    time-reversal symmetric.  ``pt``: the system has both inversion and time
    reversal, so ``(PT)^2 = -1`` forces a Kramers pair at *every* k (the
    reason a PT-symmetric crystal is degenerate at W as well as at Gamma).
    """
    if trs is True and trim is True:
        return "trim+trs"
    if trs is True and inversion is True:
        return "pt"
    return None


# -------------------------------------------------------- 1) label classes
def semantic_precision(targets, tol=SEMANTIC_GAP_TOL, k=None, cfg=None,
                       time_reversal=None, has_spin=None, band_window=None,
                       trim_tol=SEMANTIC_TRIM_TOL, inversion=None):
    """Classify every gap-edge target: what may be said about this number.

    ``targets`` is the ``name -> entry`` dict of
    :func:`floquet_points.run_points` (``static_gap`` / ``reliable`` /
    ``w_main`` / ``overlap`` / ``w_sum``).  The label class needs the k point:
    pass ``k`` (fractional) so a TRIM can be recognised; ``cfg`` supplies
    ``system.time_reversal`` / ``system.inversion`` / ``num_electrons`` /
    ``spin.source`` when not given explicitly.  The five classes and their
    thresholds are returned in ``criterion``.

    Returns counts, ratios, gap statistics, the three independent dimensions
    (``matching_quality`` / ``label_determinacy`` / ``subspace_validity``) and
    one row per target.  ``subspace_validity`` is filled in by
    :func:`subspace_detail`; here it only states where it comes from.
    """
    tol = float(tol)
    trim_tol = float(trim_tol)
    targets = targets or {}
    trs = time_reversal if time_reversal is not None else _cfg_time_reversal(cfg)
    inv = inversion if inversion is not None else _cfg_inversion(cfg)
    spin_ok = has_spin if has_spin is not None else _cfg_has_spin(cfg)
    ne = _cfg_num_electrons(cfg)
    trim = None if k is None else _is_trim(k, tol=trim_tol)
    forcing = _kramers_forcing(trim, trs, inv)
    missing = []
    if spin_ok is False:
        missing.append("no spin operator available (spin-resolved quantities "
                       "undefined)")
    if isinstance(cfg, dict) and not ne:
        missing.append("num_electrons missing (target bands are band0..band3, "
                       "not gap edges)")
    if band_window is False:
        missing.append("no band window (the gap-edge quadruple is not "
                       "localised)")

    entries = []
    for name in targets:
        entry = targets.get(name) or {}
        gap = _finite(entry.get("static_gap"))
        overlap = _finite(entry.get("overlap"))
        wmain = _finite(entry.get("w_main"))
        wsum = _finite(entry.get("w_sum"))
        reasons = list(missing)
        if gap is None:
            reasons.append("static_gap missing or non-finite")
        if reasons:
            cls = CLASS_NO_EVIDENCE
        elif gap >= tol:
            cls = CLASS_SINGLE
        elif forcing is not None:
            cls = (CLASS_TRIM_EXACT if gap < trim_tol
                   else CLASS_TRIM_RESIDUAL)
        else:
            cls = CLASS_NEAR
            if trim is None:
                reasons.append("k not given: the TRIM test could not run")
            elif trs is not True:
                reasons.append("time_reversal is not True/known: a "
                               "degeneracy cannot be attributed to symmetry")
            elif gap >= trim_tol:
                reasons.append(f"k is a TRIM but the residual {gap * 1e3:.4g} "
                               f"meV is too large to be called exact")
        if cls in (CLASS_TRIM_EXACT, CLASS_TRIM_RESIDUAL):
            where = ("k is a TRIM and time_reversal is True: Kramers "
                     "degeneracy is forced here"
                     if forcing == "trim+trs" else
                     "the system has both inversion and time reversal (PT), so "
                     "Kramers degeneracy is forced at every k")
            reasons.append(
                f"{where}: the pair is degenerate by symmetry, {gap * 1e3:.4g} "
                f"meV is a numerical/interpolation residual, not an SOC "
                f"splitting")
        if cls == CLASS_SINGLE:
            reasons.append(f"static_gap {gap * 1e3:.4g} meV >= "
                           f"{tol * 1e3:.4g} meV")
        if gap is not None and gap < tol and cls == CLASS_NEAR:
            reasons.append(f"static_gap {gap * 1e3:.4g} meV < "
                           f"{tol * 1e3:.4g} meV without a Kramers-forcing "
                           f"symmetry: only subspace quantities are defined")
        entries.append(dict(
            name=str(name),
            classification=cls,
            availability=AVAILABILITY[cls],
            static_gap=gap,
            static_gap_meV=(None if gap is None else gap * 1e3),
            gap_over_tol=(None if gap is None else gap / tol),
            band=entry.get("band"),
            reliable=bool(entry.get("reliable") is True),
            overlap=overlap, w_main=wmain, w_sum=wsum,
            trim=trim, time_reversal=trs, inversion=inv,
            symmetry_forcing=forcing,
            residual_is_numerical=(cls == CLASS_TRIM_RESIDUAL),
            residual_meV=(gap * 1e3 if cls in (CLASS_TRIM_EXACT,
                                               CLASS_TRIM_RESIDUAL) else None),
            splitting_interpretation={
                CLASS_SINGLE: "physical_splitting_possible",
                CLASS_TRIM_EXACT: "exactly_degenerate",
                CLASS_TRIM_RESIDUAL: "numerical_residual",
                CLASS_NEAR: "subspace_only",
                CLASS_NO_EVIDENCE: "not_available"}[cls],
            reasons=reasons))

    counts = {c: 0 for c in CLASSES}
    for e in entries:
        counts[e["classification"]] += 1
    n_total = len(entries)
    ratios = {c: (counts[c] / n_total if n_total else None) for c in CLASSES}
    matching = _matching_quality(entries)
    determinacy = _label_determinacy(entries, tol)
    if n_total == 0:
        status, reason = "NEEDS_INPUT", "no gap-edge target was supplied"
    elif counts[CLASS_SINGLE] == n_total:
        status = "PASS"
        reason = ("every target is single-band-valid at this tolerance: the "
                  "single-band language is usable")
    else:
        status = "WARN"
        parts = [f"{counts[c]} {c}" for c in CLASSES if counts[c]]
        reason = (f"{n_total - counts[CLASS_SINGLE]}/{n_total} target(s) are not "
                  f"single-band-valid at {tol * 1e3:.4g} meV "
                  f"({', '.join(parts)}); matching_quality is reported "
                  f"separately and is {matching['status']}")
    return dict(
        tol_ev=tol, tol_meV=tol * 1e3, trim_tol_ev=trim_tol, k=(
            None if k is None else np.asarray(k, float).reshape(3).tolist()),
        trim=trim, time_reversal=trs, inversion=inv,
        symmetry_forcing=forcing, status=status, reason=reason,
        n_total=n_total, counts=counts, ratios=ratios,
        n_single_band_valid=counts[CLASS_SINGLE],
        n_symmetry_forced_exact=counts[CLASS_TRIM_EXACT],
        n_symmetry_forced_residual=counts[CLASS_TRIM_RESIDUAL],
        n_near_degenerate_subspace=counts[CLASS_NEAR],
        n_insufficient_evidence=counts[CLASS_NO_EVIDENCE],
        ratio_single_band_valid=ratios[CLASS_SINGLE],
        ratio_subspace_only=(1.0 - ratios[CLASS_SINGLE] if n_total else None),
        gap_stats=_stats([e["static_gap"] for e in entries]),
        gap_over_tol_stats=_stats([e["gap_over_tol"] for e in entries]),
        dimensions=dict(matching_quality=matching,
                        label_determinacy=determinacy,
                        subspace_validity=dict(
                            status=None, criterion=SUBSPACE_CRITERION,
                            reason="filled in by subspace_detail for each "
                                   "gap-edge subspace, not by the label "
                                   "classifier")),
        entries=entries, criterion=SEMANTIC_CRITERION,
        criterion_source=SEMANTIC_SOURCE)


def _matching_quality(entries):
    """Solver / matching dimension: overlap, w_main, w_sum (never the label)."""
    ov = [e["overlap"] for e in entries if e["overlap"] is not None]
    wm = [e["w_main"] for e in entries if e["w_main"] is not None]
    ws = [e["w_sum"] for e in entries if e["w_sum"] is not None]
    criterion = (f"PASS iff min overlap >= {SEMANTIC_OVERLAP_GOOD:g} and "
                 f"min w_main >= {SEMANTIC_WMAIN_MIN:g} over the targets that "
                 f"carry those fields; NEEDS_INPUT when none does")
    out = dict(criterion=criterion, n_overlap=len(ov), n_w_main=len(wm),
               overlap_min=(min(ov) if ov else None),
               w_main_min=(min(wm) if wm else None),
               w_sum_min=(min(ws) if ws else None))
    if not ov and not wm:
        out.update(status="NEEDS_INPUT",
                   reason="no overlap/w_main field on the targets: the "
                          "matching quality cannot be judged")
        return out
    bad = []
    if ov and min(ov) < SEMANTIC_OVERLAP_GOOD:
        bad.append(f"min overlap {min(ov):.4g} < {SEMANTIC_OVERLAP_GOOD:g}")
    if wm and min(wm) < SEMANTIC_WMAIN_MIN:
        bad.append(f"min w_main {min(wm):.4g} < {SEMANTIC_WMAIN_MIN:g}")
    if bad:
        out.update(status="WARN", reason="; ".join(bad))
    else:
        out.update(status="PASS",
                   reason="overlaps and dominant photon weights are clean: the "
                          "matching itself is not the problem")
    return out


def _label_determinacy(entries, tol):
    """Label dimension: static_gap / tol."""
    ratios = [e["gap_over_tol"] for e in entries
              if e["gap_over_tol"] is not None]
    n_det = sum(1 for e in entries
                if e["gap_over_tol"] is not None and e["gap_over_tol"] >= 1.0)
    n = len(entries)
    out = dict(criterion=("determinate iff static_gap / tol >= 1; the value "
                          "below 1 already means the band cannot be called "
                          "'the VBM/CBM'"),
               tol_ev=tol, gap_over_tol_stats=_stats(ratios),
               n_determinate=int(n_det), n_total=n)
    if n == 0:
        out.update(status="NEEDS_INPUT", reason="no target")
    elif n_det == n:
        out.update(status="PASS", reason="every gap is above the label tolerance")
    else:
        out.update(status="WARN",
                   reason=(f"{n - n_det}/{n} target(s) have static_gap < "
                           f"{tol * 1e3:.4g} meV: the single-band label is not "
                           f"determinate"))
    return out


# --------------------------------------------------------- 2) subspace detail
def subspace_detail(model, spin_at, cfg, k_frac, hw, gamma, pol, group,
                    n_step=150, m_sp=16, time_reversal=None, inversion=None):
    """Analyse one (nearly) degenerate gap-edge subspace at a single k point.

    Replaces the invalid single-band statement by quantities that stay defined
    when the target bands are degenerate:

    * ``Ebar_weighted`` / ``Ebar_unweighted``: period-averaged subspace energy,
      projected with the Floquet weights and as a plain mean;
    * ``spin_trace``: ``0.5 * Tr(P sigma_c)`` of the *static* subspace
      projector ``P`` - gauge invariant inside the subspace (rotating the basis
      of the degenerate block does not change it);
    * ``splittings``: every pairwise ``|Ebar_i - Ebar_j|`` inside the subspace;
    * ``overlap_min`` / ``completeness`` of the Floquet-mode projection;
    * ``w_main_mean`` / ``w_sum_mean`` (photon weights, weight-averaged).

    At a TRIM of a time-reversal symmetric system the degeneracy is forced, so
    ``symmetry_forced_degeneracy`` and ``residual_is_numerical`` are set and the
    status drops to ``WARN`` with an explicit note: the measured splitting there
    is a numerical residual, not an SOC splitting.  ``PASS`` is only returned
    for a complete, clean projection whose internal splitting is physically
    interpretable.
    """
    k = np.asarray(k_frac, float).reshape(3)
    nw = int(getattr(model, "nw", 0) or 0)
    bands = [int(b) for b in group if 0 <= int(b) < nw]
    match_tol = float(cfg.get("floquet_match_tol", SEMANTIC_GAP_TOL))
    trs = time_reversal if time_reversal is not None else _cfg_time_reversal(cfg)
    inv = inversion if inversion is not None else _cfg_inversion(cfg)
    trim = _is_trim(k, tol=SEMANTIC_TRIM_TOL)
    forcing = _kramers_forcing(trim, trs, inv)
    out = dict(k=k.tolist(), group=bands, gamma=float(gamma), pol=str(pol),
               hw=float(hw), n_step=int(n_step), m_sp=int(m_sp),
               n_bands_requested=int(len(list(group))), trim=trim,
               time_reversal=trs, inversion=inv, symmetry_forcing=forcing,
               symmetry_forced_degeneracy=False,
               residual_is_numerical=False, residual_meV=None,
               splitting_interpretation="not_available",
               criterion=SUBSPACE_CRITERION, tolerance_ev=match_tol,
               notes=[])
    if len(bands) < 2:
        out.update(status="NOT_APPLICABLE",
                   reason=(f"subspace analysis needs at least 2 bands inside "
                           f"the model (got {bands} of num_wann={nw})"))
        return out
    E, U = np.linalg.eigh(np.asarray(model.Hk(k), complex))
    S = np.asarray(spin_at(k), complex)
    P = U[:, bands] @ U[:, bands].conj().T
    out["static_energies"] = [float(E[b]) for b in bands]
    out["static_spread_ev"] = float(max(out["static_energies"])
                                    - min(out["static_energies"]))
    out["spin_trace"] = [0.5 * float(np.real(np.trace(P @ S[c])))
                         for c in range(3)]
    out["spin_trace_norm"] = float(np.linalg.norm(out["spin_trace"]))
    out["spin_trace_criterion"] = ("|0.5*Tr(P sigma_c)| <= |sigma|/2 "
                                   "(gauge invariant inside the subspace)")
    forced = bool(forcing is not None
                  and out["static_spread_ev"] <= match_tol)
    out["symmetry_forced_degeneracy"] = forced
    out["residual_is_numerical"] = forced
    out["residual_meV"] = out["static_spread_ev"] * 1e3
    out["splitting_interpretation"] = (
        "numerical_residual" if forced else "physical_splitting_possible")
    if forced:
        where = ("k is a TRIM and time_reversal=true (TRS-forced)"
                 if forcing == "trim+trs" else
                 "the system has both inversion and time reversal (PT, "
                 "(PT)^2=-1 forces Kramers degeneracy at every k)")
        out["notes"].append(
            f"k={np.round(k, 6).tolist()}: {where}; the twofold degeneracy of "
            f"bands {bands} is symmetry-forced and {out['residual_meV']:.4g} "
            f"meV is a Fourier-interpolation/numerical residual, not an SOC "
            f"splitting; a real SOC splitting has to be measured where the "
            f"symmetry is lost (e.g. midway along Gamma->K, or in a "
            f"non-centrosymmetric structure)")
    drive = make_drive(hw, gamma, pol, getattr(model, "a_ref", 1.0))
    obs = floquet_spin_observables(model, drive, k, S, n_step=n_step,
                                   m_sp=m_sp)
    evec = np.asarray(obs["evec"], complex)
    w = np.array([float(np.linalg.norm(P @ evec[:, j])) ** 2
                  for j in range(evec.shape[1])])
    order = np.argsort(w)[::-1][:len(bands)]
    ws = float(w[order].sum())
    completeness = ws / float(len(bands))
    out.update(mode_indices=[int(j) for j in order],
               weights=[float(x) for x in w[order]],
               completeness=float(completeness),
               overlap_min=float(np.min(np.sqrt(np.maximum(w[order], 0.0)))),
               overlap_mean=float(np.mean(np.sqrt(np.maximum(w[order], 0.0)))),
               unitarity_error=float(obs["unitarity_error"]))
    if not np.isfinite(ws) or ws <= 1e-14:
        out.update(status="NOT_VALIDATED",
                   reason=("the requested subspace carries no Floquet weight "
                           "(sum ||P evec||^2 <= 1e-14): no subspace statement "
                           "can be made"))
        return out
    eb = np.asarray(obs["Ebar"], float)[order]
    wm = np.asarray(obs["w_main"], float)[order]
    wsu = np.asarray(obs["w_sum"], float)[order]
    out.update(
        Ebar_weighted=float(np.dot(w[order], eb) / ws),
        Ebar_unweighted=float(np.mean(eb)),
        Ebar_ev=[float(x) for x in eb],
        w_main_mean=float(np.dot(w[order], wm) / ws),
        w_sum_mean=float(np.dot(w[order], wsu) / ws),
        micromotion_mean=float(np.mean(
            np.asarray(obs["micromotion_norm"], float)[order])))
    ordered = np.argsort(eb)
    splittings = []
    for a in range(len(ordered)):
        for b in range(a + 1, len(ordered)):
            d = abs(float(eb[ordered[b]] - eb[ordered[a]]))
            splittings.append(dict(i=int(ordered[a]), j=int(ordered[b]),
                                   dEbar_ev=d, dEbar_meV=d * 1e3))
    out["splittings"] = splittings
    out["splitting_max_meV"] = (max(s["dEbar_meV"] for s in splittings)
                                if splittings else None)
    finite = all(v is not None and np.isfinite(v) for v in (
        out["Ebar_weighted"], out["Ebar_unweighted"], out["w_main_mean"],
        out["w_sum_mean"], out["overlap_min"], out["completeness"]))
    warns = []
    if out["completeness"] < SUBSPACE_COMPLETENESS_GOOD:
        warns.append(f"completeness {out['completeness']:.3f} < "
                     f"{SUBSPACE_COMPLETENESS_GOOD:g}")
    if out["overlap_min"] < SUBSPACE_OVERLAP_GOOD:
        warns.append(f"min projection overlap {out['overlap_min']:.3f} < "
                     f"{SUBSPACE_OVERLAP_GOOD:g}")
    if out["unitarity_error"] > SUBSPACE_UNITARITY_MAX:
        warns.append(f"Floquet unitarity error {out['unitarity_error']:.2e} > "
                     f"{SUBSPACE_UNITARITY_MAX:g}")
    if out["static_spread_ev"] > match_tol:
        warns.append(f"the static group is not degenerate "
                     f"({out['static_spread_ev'] * 1e3:.4g} meV > "
                     f"{match_tol * 1e3:.4g} meV): it is not a subspace in the "
                     f"sense of the band-gap edge")
    if forced:
        warns.append(
            f"symmetry-forced degeneracy at a TRIM: the internal splitting "
            f"({out['residual_meV']:.4g} meV) is a numerical residual, not an "
            f"SOC splitting; only the subspace averages may be quoted")
    if not finite:
        out.update(status="NOT_VALIDATED",
                   reason="non-finite subspace quantity (Ebar/overlap/photon "
                          "weight): the projection failed")
    elif out["completeness"] < SUBSPACE_COMPLETENESS_MIN:
        out.update(status="NOT_VALIDATED",
                   reason=(f"subspace completeness {out['completeness']:.3f} < "
                           f"{SUBSPACE_COMPLETENESS_MIN:g}: the requested "
                           f"bands are not spanned by {len(bands)} Floquet "
                           f"modes; nothing may be concluded"))
    elif warns:
        out.update(status="WARN", reason="; ".join(warns))
    else:
        out.update(status="PASS",
                   reason=("projection complete, overlaps clean and Floquet "
                           "modes unitary: the subspace quantities are usable"))
    out["notes"].append(
        "spin_trace uses the static subspace projector, so it is invariant "
        "under basis rotations inside the degenerate block; it is not a "
        "band-resolved spin")
    return out
