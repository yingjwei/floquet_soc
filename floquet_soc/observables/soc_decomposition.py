# -*- coding: utf-8 -*-
"""SOC-on/off decomposition  H(k, lambda) = H_off(k) + lambda * H_SOC(k).

Definitions (kept explicit so the numbers cannot be over-read):

* ``H_SOC(k) = H_on(k) - H_off(k)`` is meaningful **only** when both runs share
  the same Wannier basis *and* gauge.  :func:`basis_guard` proves what the model
  objects can (``num_wann``, lattice, ``Rlist``/``ndegen``, ``H(k)`` shape) and
  reports the Wannier gauge as ``gauge_check`` = ``OK`` / ``NOT_VERIFIED`` /
  ``NOT_APPLICABLE``.  The authoritative file-level rule stays
  :func:`floquet_soc.observables.soc_splitting.soc_off_difference`; the high-level
  :func:`decompose` calls it whenever both configs are available, so there is
  exactly one rule for "may these two be subtracted".
* ``Delta_v(lambda)`` / ``Delta_c(lambda)`` are gap-edge pair splittings of the
  interpolated Hamiltonian: a spin-related spectral splitting that is linear in
  lambda *by construction*, **not** an independently measured SOC strength.
  ``fit``/``soc_fraction`` quantify how much of ``Delta(lambda_max)`` is carried
  by the lambda-linear term; ``Delta(lambda=0) = 0`` is checked because a SOC-off
  run without a degenerate gap-edge pair makes the interpolation meaningless.
* Without SOC-off data, :func:`spin_projected_split` re-splits the SOC-on
  Hamiltonian in the spin operator's eigenbasis (``H_scalar = P+ H P+ + P- H P-``,
  ``H_SOC = H - H_scalar``).  The algebra is exact but only *interpretable* when
  the spin operator resolves the states cleanly; otherwise the status is
  ``NOT_VALIDATED``/``WARN`` and never ``OK``.
* At a time-reversal invariant momentum a time-reversal symmetric system has
  Kramers-degenerate bands, so any splitting measured there (SOC on *or* off) is
  symmetry-forbidden and can only be a numerical residual; see
  ``floquet_soc.observables.soc_scan.semantic_precision`` for the classification
  that keeps this distinction explicit.
Status vocabulary is the repository one (``OK``/``WARN``/``NEEDS_INPUT``/
``NOT_VALIDATED``/``NOT_APPLICABLE``); ``PASS`` is unused because a lambda
decomposition is a construction, not an independent validation.  Pure helpers
live in ``_decomp_utils``.
"""
from __future__ import annotations

import numpy as np

from ._decomp_utils import (
    FIT_CRITERION,
    ZERO_LAMBDA_TOL,
    _as_hermitian,
    _cfg_file_check,
    _content_digest,
    _kpts_array,
    _lattice_check,
    _linear_fit,
    _max_abs,
    _merge_guard,
    _model_nw,
    _named_pairs,
    _pair_row,
    _resolve_axis,
    _rlist_check,
    _spin_stack,
    to_plain,
)
from .soc_splitting import edge_pair_splitting

#: eigenvalue grouping tolerance for the P+/P- split of a spin operator
SPIN_GROUP_TOL = 1e-2
#: projector completeness/orthogonality tolerance
PROJECTOR_TOL = 1e-8
#: spin-operator check rule, quoted verbatim in the returned dict
SPIN_CRITERION = (
    "status='OK' iff no spin-operator eigenvalue has |s| <= 1e-2, both + and - "
    "groups are non-empty, projection/idempotency/orthogonality errors <= 1e-8, "
    "reconstruction error <= 1e-10 and input H is Hermitian; 'WARN' for a "
    "degenerate or spin-incomplete operator; 'NOT_VALIDATED' otherwise")

_OK, _WARN, _NEEDS = "OK", "WARN", "NEEDS_INPUT"
_NOT_VALIDATED, _NOT_APPLICABLE = "NOT_VALIDATED", "NOT_APPLICABLE"


# ------------------------------------------------------------- 1) basis guard
def basis_guard(model_on, model_off):
    """Can ``H_on - H_off`` be formed at all?

    Checks ``num_wann`` equality, lattice agreement (when both models expose
    one), ``Rlist``/``ndegen`` set-by-element agreement, and ``H(k)`` shape.
    Returns ``{status: "OK"|"NEEDS_INPUT", reason, details}``.

    A passing guard is a *necessary* condition, not a proof of a common Wannier
    gauge: only the file-level check ``soc_off_difference(win/hr/centres)`` can
    prove that.  ``details['gauge_check']`` therefore reports
    ``OK`` (identical real-space content), ``NOT_VERIFIED`` (H(R)/lattice differ
    or are absent, so the gauge must be verified from the runs themselves) or
    ``NOT_APPLICABLE`` (analytic model: the basis is fixed by the model
    definition, there is no Wannier gauge freedom).
    """
    details = {}
    fails = []
    if model_on is None or model_off is None:
        return dict(status=_NEEDS,
                    reason="provide both the SOC-on and SOC-off model: a single "
                           "model cannot be split by subtraction",
                    details=details)
    nw_on, nw_off = _model_nw(model_on), _model_nw(model_off)
    details["num_wann"] = {"SOC-on": nw_on, "SOC-off": nw_off}
    if nw_on != nw_off:
        fails.append(f"num_wann differs (SOC-on {nw_on} vs SOC-off {nw_off}): "
                     f"the two Wannier bases have different dimension")

    _, detail, fail = _lattice_check(model_on, model_off)
    details["lattice"] = detail
    if fail:
        fails.append(fail)

    _, detail, fail = _rlist_check(model_on, model_off)
    details["Rlist"] = detail
    if fail:
        fails.append(fail)

    probe = np.zeros(3)
    shapes = {}
    for tag, mod, nw in (("SOC-on", model_on, nw_on),
                         ("SOC-off", model_off, nw_off)):
        H = np.asarray(mod.Hk(probe), complex)
        shapes[tag] = list(H.shape)
        if H.shape != (nw, nw):
            fails.append(f"{tag} H(k) has shape {H.shape} but num_wann={nw}")
    details["H_shape"] = shapes
    if shapes["SOC-on"] != shapes["SOC-off"]:
        fails.append(f"H(k) shapes differ ({shapes['SOC-on']} vs "
                     f"{shapes['SOC-off']})")

    d_on, d_off = _content_digest(model_on), _content_digest(model_off)
    if d_on is None and d_off is None:
        details["gauge_check"] = dict(
            status=_NOT_APPLICABLE,
            reason="analytic model: H(k) is defined directly in the same "
                   "spinor basis, so the structural checks above are the whole "
                   "condition")
    elif d_on is not None and d_off is not None and d_on == d_off:
        details["gauge_check"] = dict(
            status=_OK,
            reason="identical real-space content (lattice/R/ndegen/H): the two "
                   "models are the same representation")
    else:
        details["gauge_check"] = dict(
            status="NOT_VERIFIED",
            reason="H(R)/lattice content differs (expected for an SOC-on/off "
                   "pair) but Wannier gauge equivalence cannot be proven from "
                   "the model objects alone; run "
                   "soc_off_difference(cfg_on, cfg_off) or pass cfg_on/cfg_off "
                   "to decompose() for the win/hr/centres hash check")

    if fails:
        return dict(status=_NEEDS, reason="; ".join(fails), details=details)
    return dict(status=_OK,
                reason=("num_wann, lattice, Rlist/ndegen and H(k) shape agree; "
                        "H_SOC = H_on - H_off may be constructed"),
                details=details)


# ------------------------------------------------------------- 2) H_SOC(k)
def soc_matrix(model_on, model_off, kpts, hermiticity_tol=1e-8):
    """``H_SOC(k) = H_on(k) - H_off(k)``, hermitized, with a hard check.

    Raises ``ValueError`` when :func:`basis_guard` fails (no subtraction across
    different bases) or when the raw difference is not Hermitian beyond
    ``hermiticity_tol`` (max|D - D^dagger|).  The returned matrices are
    ``0.5*(D + D^dagger)``.
    """
    guard = basis_guard(model_on, model_off)
    if guard["status"] != _OK:
        raise ValueError("SOC-on/off subtraction refused: " + guard["reason"])
    kk = _kpts_array(kpts)
    nw = _model_nw(model_on)
    mats = np.zeros((len(kk), nw, nw), complex)
    asym = np.zeros(len(kk))
    asym_on = np.zeros(len(kk))
    asym_off = np.zeros(len(kk))
    for i, k in enumerate(kk):
        H_on = np.asarray(model_on.Hk(k), complex)
        H_off = np.asarray(model_off.Hk(k), complex)
        D = H_on - H_off
        asym[i] = _max_abs(D - D.conj().T)
        asym_on[i] = _max_abs(H_on - H_on.conj().T)
        asym_off[i] = _max_abs(H_off - H_off.conj().T)
        mats[i] = _as_hermitian(D)
    max_asym = float(np.max(asym)) if len(asym) else 0.0
    if not np.isfinite(max_asym) or max_asym > float(hermiticity_tol):
        raise ValueError(
            f"H_SOC is not Hermitian: max|H-H^dag| = {max_asym:.3e} exceeds "
            f"tol {float(hermiticity_tol):.1e}; check that both models return "
            f"their own Hermitian H(k)")
    return dict(matrices=mats, max_asym=max_asym, kpts=kk, n_k=int(len(kk)),
                nw=int(nw), hermiticity_tol=float(hermiticity_tol),
                max_asym_inputs=dict(on=float(np.max(asym_on)),
                                     off=float(np.max(asym_off))),
                max_abs_soc=_max_abs(mats),
                basis=guard)


# ----------------------------------------------------------- 3) lambda scan
def lambda_scan(model_on, model_off, kpts, lambdas, num_electrons,
                hermiticity_tol=1e-8):
    """``H(lambda) = H_off + lambda * H_SOC``: gap-edge splittings + linear fit.

    For every lambda the eigenvalues of the interpolated Hamiltonian are sorted
    and the repository gap-edge pairs (:func:`soc_splitting.gap_edge_pairs`) are
    evaluated, so ``Delta_v`` is the ``(ne-2, ne-1)`` pair and ``Delta_c`` the
    ``(ne, ne+1)`` pair, aggregated over k by the median (per-k values are
    reported too).  ``soc_fraction = slope*lambda_max / Delta(lambda_max)``.

    Returns a JSON-serialisable dict (see the module docstring for what the
    numbers do and do not mean).
    """
    kk = _kpts_array(kpts)
    lam = np.asarray(lambdas, float).ravel()
    if lam.size < 1:
        raise ValueError("lambda_scan needs at least one lambda value")
    nw = _model_nw(model_on)
    ne = int(num_electrons)
    named = _named_pairs(ne, nw)
    out = dict(num_electrons=ne, nw=int(nw), kpts=kk.tolist(),
               lambdas=[float(x) for x in lam],
               pairs=[dict(group=g, i=p[0], j=p[1]) for g, p in named],
               lambda_table=[], fit={}, soc_fraction={}, zero_lambda=None,
               soc_matrix_metrics=None,
               criteria=dict(fit=FIT_CRITERION,
                             zero_lambda="|Delta(lambda=0)| <= 1e-12 eV: the "
                                         "SOC-off model must give a degenerate "
                                         "gap-edge pair"),
               notes=[])
    if not named:
        out.update(status=_NEEDS,
                   reason=(f"num_electrons={ne} with num_wann={nw} gives no "
                           f"gap-edge pair; there is nothing to decompose"))
        return out
    guard = basis_guard(model_on, model_off)
    out["basis"] = guard
    if guard["status"] != _OK:
        out.update(status=_NEEDS, reason=guard["reason"])
        return out
    soc = soc_matrix(model_on, model_off, kk, hermiticity_tol=hermiticity_tol)
    H_soc = np.asarray(soc["matrices"], complex)
    H_off = np.stack([_as_hermitian(model_off.Hk(k)) for k in kk])
    out["soc_matrix_metrics"] = dict(
        max_asym=soc["max_asym"], max_abs_soc=soc["max_abs_soc"],
        max_asym_inputs=soc["max_asym_inputs"],
        hermiticity_tol=soc["hermiticity_tol"], n_k=soc["n_k"])
    pair_list = [p for _, p in named]

    def _row(lv):
        E = np.linalg.eigvalsh(H_off + float(lv) * H_soc)
        rows = edge_pair_splitting(E, pair_list)
        rec = {"lambda": float(lv)}
        for g, p in named:
            r = _pair_row(rows, p)
            if r is None:
                rec[g] = None
                rec[g + "_per_k"] = None
            else:
                rec[g] = float(np.median(r["gap"]))
                rec[g + "_per_k"] = [float(x) for x in np.asarray(r["gap"])]
        return rec

    out["lambda_table"] = [_row(x) for x in lam]
    rows0 = edge_pair_splitting(np.linalg.eigvalsh(H_off), pair_list)
    zero = {}
    for g, p in named:
        r = _pair_row(rows0, p)
        zero[g] = None if r is None else float(np.median(r["gap"]))
    finite = [abs(v) for v in zero.values() if v is not None]
    max_abs0 = float(max(finite)) if finite else float("nan")
    out["zero_lambda"] = dict(
        delta=zero, max_abs=max_abs0, tol=ZERO_LAMBDA_TOL,
        passed=bool(np.isfinite(max_abs0) and max_abs0 <= ZERO_LAMBDA_TOL))

    xs = np.array([r["lambda"] for r in out["lambda_table"]], float)
    lmax_idx = int(np.argmax(xs))
    worst = "LINEAR"
    for g, _pair in named:
        ys = np.array([np.nan if r[g] is None else r[g]
                       for r in out["lambda_table"]], float)
        fit = _linear_fit(xs, ys)
        out["fit"][g] = fit
        dmax = out["lambda_table"][lmax_idx].get(g)
        frac = None
        if (fit["slope"] is not None and dmax is not None
                and abs(dmax) >= ZERO_LAMBDA_TOL):
            frac = float(fit["slope"] * xs[lmax_idx] / dmax)
        out["soc_fraction"][g] = frac
        if fit["quality"] == "NONLINEAR":
            worst = "NONLINEAR"
        elif fit["quality"] == "UNDETERMINED" and worst == "LINEAR":
            worst = "UNDETERMINED"

    warns = []
    if worst == "NONLINEAR":
        warns.append("Delta(lambda) is not lambda-linear for at least one "
                     "gap-edge pair (see fit[*].r2 / max_resid)")
    elif worst == "UNDETERMINED":
        warns.append("no usable lambda dependence for at least one gap-edge "
                     "pair (fewer than two finite points, or zero variance - "
                     "see fit[*].note): linearity is untested")
    if not out["zero_lambda"]["passed"]:
        warns.append(f"Delta(lambda=0) does not vanish (max {max_abs0:.3e} eV > "
                     f"{ZERO_LAMBDA_TOL:.0e} eV): the SOC-off model is not the "
                     f"spin-degenerate limit of the gap-edge pair")
    gauge = (guard.get("details", {}).get("gauge_check") or {}).get("status")
    if gauge == "NOT_VERIFIED":
        out["notes"].append(
            "basis: structural match only - Wannier gauge equivalence was not "
            "hash-verified; keep the configs next to the numbers")
    out["notes"].extend([
        "Delta(lambda) is a spin-related spectral splitting of "
        "H_off + lambda*H_SOC; it is not an independently measured SOC "
        "strength",
        "soc_fraction = slope*lambda_max / Delta(lambda_max) equals 1 when the "
        "splitting is purely lambda-linear; a lambda-independent intercept "
        "lowers it",
        "at a TRIM of a time-reversal symmetric system the gap-edge pair is "
        "Kramers degenerate by symmetry, so the same numbers there are "
        "numerical residuals, not SOC splittings",
    ])
    if warns:
        out.update(status=_WARN, reason="; ".join(warns))
    else:
        out.update(status=_OK,
                   reason=("H_SOC built on an accepted common basis; "
                           "Delta(lambda) is lambda-linear for every available "
                           "gap-edge pair and Delta(0) vanishes"))
    return out


# --------------------------------------------- 4) single-model spin projection
def spin_projected_split(model, spin_ops, k, axis=2):
    """Split one SOC-on Hamiltonian in the spin operator's eigenbasis.

    ``P+``/``P-`` project on the eigenvalues ``> +1e-2`` / ``< -1e-2`` of
    ``spin_ops[axis]``; ``H_scalar = P+ H P+ + P- H P-`` and
    ``H_SOC = H - H_scalar``.  The algebra is exact; the *status* only claims
    what the spin operator can resolve.  ``NOT_VALIDATED`` is returned whenever
    the P+/P- grouping is ill-defined (ambiguous eigenvalues, empty group,
    non-orthogonal projectors, non-Hermitian input); ``WARN`` for a degenerate
    or spin-incomplete operator.  ``OK`` never means "the SOC strength is
    known" - only that this decomposition is well defined.
    """
    kk = np.asarray(k, float).reshape(3)
    nw = _model_nw(model)
    ax = _resolve_axis(axis)
    H_raw = np.asarray(model.Hk(kk), complex)
    asym = _max_abs(H_raw - H_raw.conj().T)
    H = _as_hermitian(H_raw)
    A = _spin_stack(spin_ops, kk, nw)
    if A.ndim == 3:
        S = _as_hermitian(A[ax])
        full = np.stack([_as_hermitian(A[c]) for c in range(3)])
    else:
        S = _as_hermitian(A)
        full = None
    ev, V = np.linalg.eigh(S)
    plus = ev > SPIN_GROUP_TOL
    minus = ev < -SPIN_GROUP_TOL
    n_amb = int(nw - int(np.sum(plus)) - int(np.sum(minus)))
    Wp, Wm = V[:, plus], V[:, minus]
    Pp = Wp @ Wp.conj().T
    Pm = Wm @ Wm.conj().T
    H_scalar = Pp @ H @ Pp + Pm @ H @ Pm
    H_soc = H - H_scalar

    proj_err = _max_abs(Pp + Pm - np.eye(nw))
    idem_err = max(_max_abs(Pp @ Pp - Pp), _max_abs(Pm @ Pm - Pm))
    orth_err = _max_abs(Pp @ Pm)
    comm = _max_abs(H_scalar @ H_soc - H_soc @ H_scalar)
    recon = _max_abs(H - (H_scalar + H_soc))
    soc_mixing = _max_abs(Pm @ H @ Pp)
    margin = None
    if np.any(plus) or np.any(minus):
        sel = np.concatenate([ev[plus], ev[minus]])
        if sel.size:
            margin = float(np.min(np.abs(sel)))
    # Spin completeness: a spin-complete basis saturates
    # Tr(S_c^2) = num_wann * bound^2 for *every* Cartesian axis, with ``bound``
    # the largest |eigenvalue| of the operators.  The reference must be
    # normalisation aware: the analytic Pauli operators S=sigma/2 (bound 1/2)
    # and a Pauli-normalised Wannier spin operator (bound 1) both give 1.0,
    # whereas a fixed 3*num_wann/4 reference would call the latter 4x complete.
    sum_rule = None
    sum_rule_expected = None
    sum_rule_ratio = None
    bound = None
    if full is not None:
        tr = [float(np.real(np.trace(f @ f))) for f in full]
        evs = np.concatenate([np.linalg.eigvalsh(f) for f in full])
        bound = float(np.max(np.abs(evs))) if evs.size else None
        sum_rule = tr
        if bound is not None and bound > 0.0:
            sum_rule_expected = float(nw) * bound * bound
            sum_rule_ratio = float(min(t / sum_rule_expected for t in tr))

    def _block_gap(W):
        if W.shape[1] < 2:
            return None
        e = np.linalg.eigvalsh(W.conj().T @ H @ W)
        return float(np.min(np.diff(e)))

    gaps = dict(plus=_block_gap(Wp), minus=_block_gap(Wm))
    completeness = dict(
        projection_error=proj_err, idempotency_error=idem_err,
        orthogonality_error=orth_err, commutator_norm=comm,
        reconstruction_error=recon, soc_mixing=soc_mixing,
        spin_margin=margin, spin_sum_rule=sum_rule,
        spin_sum_rule_expected=sum_rule_expected,
        spin_sum_rule_ratio=sum_rule_ratio,
        spin_sum_rule_reference=("Tr(S_c^2) / (num_wann * bound^2) per axis; a "
                                 "spin-complete basis saturates every axis"),
        spin_completeness_ratio=sum_rule_ratio,
        eigenvalue_bound=bound,
        block_dimensions=dict(plus=int(np.sum(plus)),
                              minus=int(np.sum(minus)),
                              ambiguous=n_amb),
        block_spectral_gap=gaps,
        criteria=SPIN_CRITERION)

    reasons = []
    if not np.isfinite(asym) or asym > 1e-8:
        reasons.append(f"input H(k) is not Hermitian (max|H-H^dag| = "
                       f"{asym:.2e} > 1e-8)")
    if n_amb > 0:
        reasons.append(f"{n_amb} spin-operator eigenvalue(s) fall inside "
                       f"|s| <= {SPIN_GROUP_TOL:g}: the P+/P- grouping is not "
                       f"defined for them")
    if int(np.sum(plus)) == 0 or int(np.sum(minus)) == 0:
        reasons.append("one of the two spin groups is empty (all states have "
                       "the same spin sign): H_scalar/H_SOC is not a split")
    status = _OK
    if reasons:
        status = _NOT_VALIDATED
    elif (proj_err > PROJECTOR_TOL or idem_err > PROJECTOR_TOL
          or orth_err > PROJECTOR_TOL):
        status = _NOT_VALIDATED
        reasons.append(f"projectors incomplete/non-orthogonal (max errors "
                       f"{proj_err:.2e}/{idem_err:.2e}/{orth_err:.2e})")
    elif recon > 1e-10:
        status = _NOT_VALIDATED
        reasons.append(f"reconstruction error {recon:.2e} > 1e-10")
    else:
        warns = []
        if sum_rule_ratio is not None and sum_rule_ratio < 0.5:
            warns.append(f"spin operator is not spin-complete "
                         f"(min_c Tr(S_c^2)/(num_wann*bound^2) = "
                         f"{sum_rule_ratio:.3f} < 0.5, bound={bound:.3g}): the "
                         f"+/- grouping captures only part of spin space")
        if margin is not None and margin < 0.1:
            warns.append(f"small spin-eigenvalue margin {margin:.3g} above the "
                         f"{SPIN_GROUP_TOL:g} grouping tolerance")
        for tag, g in gaps.items():
            if g is not None and g < 1e-6:
                warns.append(f"{tag} block contains a near-degeneracy "
                             f"({g * 1e3:.3e} meV): its internal splitting is "
                             f"not resolvable")
        if warns:
            status = _WARN
            reasons = warns
    if status == _OK:
        reasons = ["spin operator resolves both signs cleanly; H_scalar and "
                   "H_SOC are well defined (this is an algebraic split, not a "
                   "measured SOC strength)"]

    return dict(status=status, reason="; ".join(reasons), k=kk, axis=ax,
                nw=int(nw), n_plus=int(np.sum(plus)),
                n_minus=int(np.sum(minus)), n_ambiguous=n_amb,
                spin_eigenvalues=[float(x) for x in ev],
                spin_completeness=completeness,
                metrics=dict(max_asym=asym, max_abs_scalar=_max_abs(H_scalar),
                             max_abs_soc=_max_abs(H_soc),
                             max_abs_H=_max_abs(H),
                             reconstruction_error=recon,
                             soc_mixing=soc_mixing,
                             commutator_norm=comm),
                matrices=dict(H=H, H_scalar=H_scalar, H_soc=H_soc,
                              P_plus=Pp, P_minus=Pm),
                basis=dict(status=_NOT_APPLICABLE,
                           reason="single model: no SOC-off run is available, "
                                  "so no lambda decomposition exists; the "
                                  "split is taken in the spin operator basis",
                           details=dict(nw=int(nw), axis=ax,
                                        grouping_tol=SPIN_GROUP_TOL)),
                criteria=SPIN_CRITERION)


# ---------------------------------------------------------------- 5) entry
def _build_model(cfg):
    from ..core.model_factory import build_model
    return build_model(cfg)


def decompose(cfg_on=None, cfg_off=None, model_on=None, model_off=None,
              kpts=None, lambdas=None, num_electrons=None, spin_ops=None,
              axis=2, k=None, hermiticity_tol=1e-8):
    """High-level SOC decomposition.

    With SOC-off data (``cfg_off`` and/or ``model_off``) the lambda path runs:
    :func:`basis_guard` -> :func:`soc_matrix` -> :func:`lambda_scan`.
    Without it, the spin-projected path runs and is labelled
    ``method="spin_projected"``.  Both return the same keys
    ``status / method / basis / lambda_table / fit / soc_matrix_metrics /
    notes``; the result is JSON-serialisable.
    """
    notes = []
    m_on = model_on
    if m_on is None:
        if not isinstance(cfg_on, dict):
            raise ValueError("decompose needs cfg_on (a material config) or "
                             "model_on")
        m_on = _build_model(cfg_on)
        notes.append("model_on built from cfg_on with build_model")
    ne = num_electrons
    if ne is None and isinstance(cfg_on, dict):
        ne = cfg_on.get("num_electrons")
    if not (model_off is not None or cfg_off is not None):
        return _decompose_spin(m_on, spin_ops, k, kpts, axis, notes)

    m_off = model_off
    if m_off is None:
        m_off = _build_model(cfg_off)
        notes.append("model_off built from cfg_off with build_model")
    guard = _merge_guard(basis_guard(m_on, m_off),
                         _cfg_file_check(cfg_on, cfg_off))
    out = dict(status=_NEEDS, method="lambda_decomposition", basis=guard,
               lambda_table=None, fit=None, soc_matrix_metrics=None,
               notes=notes)
    if guard["status"] != _OK:
        out["notes"] = notes + ["subtraction refused: no lambda decomposition "
                                "was attempted"]
        return to_plain(out)
    if ne is None:
        out["notes"] = notes + ["num_electrons is required to locate the "
                                "gap-edge pairs (num_electrons missing)"]
        out["reason"] = "num_electrons missing"
        return to_plain(out)
    if kpts is None:
        kpts = np.zeros((1, 3))
        notes.append("kpts not given: evaluated at Gamma only")
    if lambdas is None:
        lambdas = np.linspace(0.0, 1.0, 5)
        notes.append("lambdas not given: default 0..1 in 5 steps")
    scan = lambda_scan(m_on, m_off, kpts, lambdas, ne,
                       hermiticity_tol=hermiticity_tol)
    out.update(status=scan.get("status"),
               lambda_table=scan.get("lambda_table"), fit=scan.get("fit"),
               soc_matrix_metrics=scan.get("soc_matrix_metrics"),
               reason=scan.get("reason"),
               soc_fraction=scan.get("soc_fraction"),
               zero_lambda=scan.get("zero_lambda"),
               pairs=scan.get("pairs"), num_electrons=ne,
               lambdas=scan.get("lambdas"), kpts=scan.get("kpts"))
    out["notes"] = notes + list(scan.get("notes") or [])
    return to_plain(out)


def _decompose_spin(model, spin_ops, k, kpts, axis, notes):
    if spin_ops is None:
        getter = getattr(model, "spin_ops", None)
        if callable(getter):
            spin_ops = getter()
            notes.append("spin_ops taken from model.spin_ops()")
    if spin_ops is None:
        raise ValueError("spin_ops is required when no SOC-off data is given")
    if k is not None:
        kk = np.asarray(k, float).reshape(3)
    elif kpts is not None:
        kk = _kpts_array(kpts)[0]
        notes.append("k taken as the first entry of kpts")
    else:
        kk = np.zeros(3)
        notes.append("no k given: evaluated at Gamma")
    res = spin_projected_split(model, spin_ops, kk, axis=axis)
    metrics = dict(res["metrics"])
    out = dict(
        status=res["status"], method="spin_projected", basis=res["basis"],
        lambda_table=None, fit=None,
        soc_matrix_metrics=dict(metrics, method="spin_projected",
                                basis="spin operator eigenbasis",
                                axis=res["axis"],
                                n_plus=res["n_plus"],
                                n_minus=res["n_minus"],
                                n_ambiguous=res["n_ambiguous"]),
        reason=res["reason"], k=res["k"],
        spin_projected=dict(status=res["status"], reason=res["reason"],
                            axis=res["axis"],
                            n_plus=res["n_plus"], n_minus=res["n_minus"],
                            n_ambiguous=res["n_ambiguous"],
                            spin_eigenvalues=res["spin_eigenvalues"],
                            spin_completeness=res["spin_completeness"],
                            criteria=res["criteria"]),
        notes=list(notes) + [
            "no SOC-off run: H = H_scalar + lambda*H_SOC cannot be built, so "
            "this is the spin-projected split (exact algebra, no lambda scan)",
            "the split is only interpretable where the spin operator resolves "
            "both signs cleanly; see spin_projected.spin_completeness",
        ])
    if res["status"] != _OK:
        out["notes"].append("status is not OK: do not use these numbers as an "
                            "SOC strength")
    return to_plain(out)
