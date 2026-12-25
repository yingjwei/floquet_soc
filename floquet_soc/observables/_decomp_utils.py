# -*- coding: utf-8 -*-
"""Private helpers shared by ``soc_decomposition`` and the semantic scan layer.

These are pure utility functions with no physics claims of their own; they live
here only so that the public modules stay readable and under the repository's
module-size limit.  Nothing in this module is part of the public API.

``_is_trim`` wraps :func:`floquet_soc.core.symmetry.kramers_points` (the single
place that defines "k = -k modulo a reciprocal lattice vector"); it deliberately
does not re-derive the TRIM criterion.

``_linear_fit`` returns the fit *quality* together with a human note; the
thresholds are exported (``LINEAR_R2_TOL`` etc.) so a caller can restate them in
its own output instead of inventing new ones.
"""
from __future__ import annotations

import hashlib

import numpy as np

from ..core.symmetry import kramers_points
from .soc_splitting import gap_edge_pairs, soc_off_difference

#: R^2 threshold used when deciding whether a fitted line describes the data
LINEAR_R2_TOL = 1e-6
#: relative residual threshold (x max|y|) used for the same decision
LINEAR_RESID_REL_TOL = 1e-6
#: |Delta(lambda=0)| must vanish below this (eV)
ZERO_LAMBDA_TOL = 1e-12
#: the linear-fit rule, quoted verbatim in every result that uses it
FIT_CRITERION = (
    "quality='LINEAR' iff R^2 >= 1 - 1e-6 and max|resid| <= max(1e-12, "
    "1e-6 * max|Delta|); 'NONLINEAR' otherwise; 'UNDETERMINED' when there is "
    "nothing to fit (fewer than two finite points or zero variance)")


# ------------------------------------------------------------------ arrays
def _as_hermitian(H):
    H = np.asarray(H, complex)
    return 0.5 * (H + H.conj().T)


def _max_abs(M):
    M = np.asarray(M, complex)
    if M.size == 0:
        return 0.0
    return float(np.max(np.abs(M)))


def _kpts_array(kpts):
    """(3,) or (nk,3) -> (nk,3) float array."""
    a = np.asarray(kpts, float)
    if a.ndim == 1:
        if a.size != 3:
            raise ValueError(f"a single k point needs 3 components, got {a.size}")
        a = a.reshape(1, 3)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"kpts must have shape (nk,3), got {a.shape}")
    return a


def _model_nw(model):
    nw = getattr(model, "nw", None)
    if nw is None:
        raise ValueError("model has no attribute 'nw'; a Wannier-basis "
                         "comparison is impossible without it")
    return int(nw)


def _named_pairs(num_electrons, num_wann):
    """[(group_name, (i, j))] from the repository gap-edge rule."""
    ne, nw = int(num_electrons), int(num_wann)
    out = []
    for (i, j) in gap_edge_pairs(ne, nw):
        group = ("valence_pair" if (i, j) == (ne - 2, ne - 1)
                 else "conduction_pair")
        out.append((group, (int(i), int(j))))
    return out


def _resolve_axis(axis):
    a = int(axis)
    if a < 0:
        a += 3
    if a not in (0, 1, 2):
        raise ValueError(f"spin axis must be 0, 1 or 2 (x/y/z), got {axis!r}")
    return a


def _spin_stack(spin_ops, k, nw):
    """Resolve ``spin_ops`` to a ``(3,nw,nw)`` stack or a single ``(nw,nw)``.

    Accepts a ``(3,nw,nw)`` array/list, a callable ``k -> (3,nw,nw)`` (the
    ``spin_at_k`` convention of this repository), a dict holding one of those
    under ``ops``/``spin_ops``/``matrices``/``spin_at_k``, or a single
    ``(nw,nw)`` matrix.
    """
    if spin_ops is None:
        raise ValueError("spin_ops is required (Pauli-spin operator stack)")
    if isinstance(spin_ops, dict):
        for key in ("ops", "spin_ops", "matrices", "spin_at_k"):
            if spin_ops.get(key) is not None:
                spin_ops = spin_ops[key]
                break
        else:
            raise ValueError("spin_ops dict carries no 'ops'/'spin_ops' entry")
    if callable(spin_ops):
        spin_ops = spin_ops(np.asarray(k, float).reshape(3))
    A = np.asarray(spin_ops, complex)
    if A.shape == (3, nw, nw) or A.shape == (nw, nw):
        return A
    raise ValueError(f"spin_ops shape {A.shape} does not match nw={nw}")


def _is_trim(k, lattice=None, tol=1e-8):
    """True when ``k`` is a time-reversal invariant momentum.

    ``lattice`` is accepted for signature stability but is not needed: in
    fractional coordinates ``k = -k (mod G)`` is exactly ``2k in Z^3``, which is
    what :func:`floquet_soc.core.symmetry.kramers_points` tests.
    """
    kk = np.asarray(k, float).reshape(1, 3)
    return bool(np.asarray(kramers_points(kk, tol=tol)["mask"])[0])


# --------------------------------------------------------------- Wannier IO
def _lattice_check(model_on, model_off):
    """Compare the real-space lattices: ``(match, detail, fail_reason)``."""
    a = getattr(model_on, "lattice", None)
    b = getattr(model_off, "lattice", None)
    if a is None and b is None:
        return None, {"match": None,
                      "reason": "neither model exposes a lattice"}, None
    if a is None or b is None:
        missing = "SOC-off" if b is None else "SOC-on"
        return False, {"match": False, "missing": missing}, (
            f"{missing} exposes no lattice: the two models cannot be checked "
            f"for the same k-space periodicity")
    A, B = np.asarray(a, float), np.asarray(b, float)
    same = A.shape == B.shape and bool(np.allclose(A, B, rtol=0.0, atol=1e-9))
    detail = {"match": same, "atol": 1e-9, "SOC-on": A.tolist(),
              "SOC-off": B.tolist()}
    fail = None if same else (
        "real-space lattice differs (allclose atol=1e-9): the two models "
        "describe different k-space periodicity")
    return same, detail, fail


def _rlist_check(model_on, model_off):
    """Compare ``Rlist``/``ndegen`` as R -> degeneracy maps.

    Returns ``(match, detail, fail_reason)`` with ``match`` True/False/None
    (None = neither model exposes a real-space list).
    """
    m_on, m_off = _rlist_map(model_on), _rlist_map(model_off)
    if m_on == "malformed" or m_off == "malformed":
        return False, {"match": False, "reason": "Rlist/ndegen malformed"}, (
            "Rlist/ndegen is malformed (expected (nR,3) plus (nR,))")
    if m_on is None and m_off is None:
        return None, {"match": None,
                      "reason": "neither model exposes Rlist/ndegen"}, None
    if m_on is None or m_off is None:
        missing = "SOC-off" if m_off is None else "SOC-on"
        return False, {"match": False, "missing": missing}, (
            f"only one model exposes Rlist/ndegen ({missing} does not): a "
            f"common real-space basis cannot be verified")
    same = (set(m_on) == set(m_off)
            and all(abs(m_on[r] - m_off[r]) <= 1e-9 for r in m_on))
    detail = {"match": same, "nR": [len(m_on), len(m_off)]}
    fail = None if same else (
        "Rlist/ndegen differ (not the same set of R points with the same "
        "degeneracies)")
    return same, detail, fail


def _rlist_map(model):
    R = getattr(model, "Rlist", None)
    nd = getattr(model, "ndegen", None)
    if R is None or nd is None:
        return None
    R = np.asarray(R, int)
    nd = np.asarray(nd, float).ravel()
    if R.ndim != 2 or R.shape[1] != 3 or nd.size != len(R):
        return "malformed"
    return {tuple(int(x) for x in r): float(n)
            for r, n in zip(R, nd)}


def _content_digest(model):
    """SHA1 over the real-space representation, ``None`` for analytic models."""
    lat = getattr(model, "lattice", None)
    if lat is None:
        return None
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(np.asarray(lat, float)).tobytes())
    win = getattr(model, "win", None)
    if isinstance(win, dict):
        for key in ("num_wann", "mp_grid", "kpoints"):
            v = win.get(key)
            if v is not None:
                h.update(np.ascontiguousarray(np.asarray(v, float)).tobytes())
    hr = getattr(model, "hr", None)
    if isinstance(hr, dict):
        for key in ("R", "ndegen", "H"):
            v = hr.get(key)
            if v is not None:
                h.update(np.ascontiguousarray(np.asarray(v)).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- fitting
def _linear_fit(x, y):
    """Least-squares ``y ~= slope*x + intercept`` with honesty flags."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    out = dict(n=int(x.size), slope=None, intercept=None, r2=None,
               max_resid=None, y_max=None, resid_tol=None,
               quality="UNDETERMINED",
               note="need at least two lambda points with distinct values",
               criterion=FIT_CRITERION)
    if x.size != y.size or x.size < 2:
        return out
    good = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(good)) < 2:
        out["note"] = "fewer than two finite Delta values"
        return out
    xg, yg = x[good], y[good]
    if float(np.ptp(xg)) <= 0.0:
        out["note"] = "all lambda points coincide"
        return out
    A = np.column_stack([xg, np.ones_like(xg)])
    coef, *_ = np.linalg.lstsq(A, yg, rcond=None)
    pred = A @ coef
    res = yg - pred
    ss_res = float(np.sum(res ** 2))
    ss_tot = float(np.sum((yg - yg.mean()) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None
    y_max = float(np.max(np.abs(yg)))
    resid_tol = max(1e-12, LINEAR_RESID_REL_TOL * y_max)
    max_resid = float(np.max(np.abs(res)))
    out.update(slope=float(coef[0]), intercept=float(coef[1]),
               r2=(None if r2 is None else float(r2)),
               max_resid=max_resid, y_max=y_max, resid_tol=resid_tol)
    if r2 is None:
        out["note"] = ("Delta(lambda) has zero variance (constant, "
                       f"{y_max:.3e} eV): a constant has no measurable "
                       f"linearity and the fitted slope is meaningless")
        return out
    linear = (r2 >= 1.0 - LINEAR_R2_TOL and max_resid <= resid_tol)
    out["quality"] = "LINEAR" if linear else "NONLINEAR"
    out["note"] = ("slope, R^2 and residual of the linear fit"
                   if linear else "Delta(lambda) departs from a straight line")
    return out


def _pair_row(rows, pair):
    for r in rows:
        if (int(r["i"]), int(r["j"])) == tuple(pair):
            return r
    return None


# --------------------------------------------------------- config-level rule
def _cfg_file_check(cfg_on, cfg_off):
    """Reuse :func:`soc_off_difference` when both material configs are usable.

    Returns ``None`` when neither config points at Wannier runs (analytic
    models carry no basis files, so there is nothing to hash).
    """
    if not (isinstance(cfg_on, dict) and isinstance(cfg_off, dict)):
        return None
    files = [cfg.get("files") or {} for cfg in (cfg_on, cfg_off)]
    keys = ("win", "hr", "centres")
    looks_wannier = ("wannier90" in (cfg_on.get("kind"), cfg_off.get("kind"))
                     or any(k in f for f in files for k in keys))
    if not looks_wannier:
        return None
    return soc_off_difference(cfg_off, cfg_on)


def _merge_guard(guard, file_check):
    """Fold the file-level verdict into a structural basis-guard result."""
    if file_check is None:
        return guard
    details = dict(guard.get("details") or {})
    details["file_basis"] = file_check
    if file_check.get("status") != "OK":
        reason = (str(guard.get("reason") or "") + "; file-level check: "
                  + str(file_check.get("reason"))).strip("; ")
        return dict(status="NEEDS_INPUT", reason=reason, details=details)
    return dict(status=guard["status"], reason=guard["reason"],
                details=details)


# ------------------------------------------------------------- serialisation
def _finite(x):
    """float(x) when it is finite, else ``None`` (JSON-safe)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _stats(values):
    """``{n, min, median, max}`` over the finite entries (None-safe)."""
    vals = [v for v in values if v is not None]
    if not vals:
        return dict(n=0, min=None, median=None, max=None)
    a = np.asarray(vals, float)
    return dict(n=int(a.size), min=float(a.min()),
                median=float(np.median(a)), max=float(a.max()))


def _worst(statuses):
    """Aggregate status tokens, most severe first."""
    order = ("NOT_VALIDATED", "NEEDS_INPUT", "WARN", "PASS", "NOT_APPLICABLE")
    seen = [s for s in statuses if s]
    if not seen:
        return None
    for tok in order:
        if tok in seen:
            return tok
    return seen[0]


def to_plain(obj):
    """Convert a result tree into plain JSON-serialisable Python objects.

    Non-finite floats become ``None`` (JSON has no NaN/Inf) and complex numbers
    become ``[re, im]`` so a caller can always ``json.dumps`` the result.
    """
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_plain(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (complex, np.complexfloating)):
        return [float(np.real(obj)), float(np.imag(obj))]
    return str(obj)
