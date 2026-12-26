# -*- coding: utf-8 -*-
"""Validation protocol: rows, aggregation, cross-material standard, token check.

This module keeps the API every consumer imports.  It was split out of the
former 953-line ``protocol.py`` (a P1 module-size finding):

* :mod:`floquet_soc.validation.judgement` -- status vocabulary,
  :func:`~floquet_soc.validation.judgement.classify`,
  :func:`~floquet_soc.validation.judgement.violation_ratio`;
* :mod:`floquet_soc.validation.tolerances` -- :class:`Tolerance`,
  :data:`TOLERANCES`, :func:`tolerance_of`;
* this module -- :class:`CheckResult`, :class:`ValidationProtocol`,
  :func:`as_check_result`, :func:`cross_validate` and
  :func:`assert_token_consistency`.

The moved names are re-exported here, so the historical import path
``from floquet_soc.validation.protocol import TOLERANCES, classify, ...``
keeps working unchanged.

Honesty rules encoded here
--------------------------
1. A numeric ``PASS`` is **not** an independent-validation claim.  Independence
   is a separate row: when no independent reference (official Wannier90 data
   or an external benchmark) is available the protocol must carry a
   ``BLOCKED``/``NOT_VALIDATED`` row for that gap, so the report as a whole
   still cannot claim independent quantitative validation.
2. Missing input is ``NEEDS_INPUT``, an unrun check is never a passed check,
   and no non-PASS token may reach the PASS count
   (:func:`assert_token_consistency`).
"""


from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .judgement import (BLOCKED, CATEGORIES, DEFAULT_WARN_FACTOR, DIRECTIONS,
                        FAIL, NEEDS_INPUT, NON_PASS, NOT_APPLICABLE,
                        NOT_VALIDATED, PASS, SEVERITY, SKIP, STATUSES,
                        SUMMARY_ORDER, TOLERANCE_KINDS, UNCONVERGED, WARN,
                        classify, violation_ratio)
from .tolerances import TOLERANCES, Tolerance, tolerance_of

_TOKEN_RE = re.compile(r"\b(" + "|".join(NON_PASS) + r"|" + PASS + r")\b")


class MissingInputError(KeyError):
    """Raised by a check when the context does not carry the data it needs.

    :class:`ValidationProtocol` converts it into a ``NEEDS_INPUT`` result
    instead of propagating it, so one absent artefact cannot abort a run.
    """


# ----------------------------------------------------------------- dataclasses
@dataclass
class CheckResult:
    """One auditable validation row.

    Parameters
    ----------
    id:
        Stable machine id (``dft_energy_rms``); used as the JSON key.
    name:
        Human readable name used in the report table.
    status:
        One of :data:`STATUSES`.  ``PASS`` is the only passing token.
    value, tol, unit:
        The measured number, the applied tolerance and its unit.  ``value``
        is ``None`` for purely structural/informational checks.
    category:
        One of :data:`CATEGORIES` (physics / numerical / data-environment /
        interface).
    detail:
        What was measured and why the status is what it is.  A ``PASS`` row
        must not carry a non-PASS token in this text (see
        :func:`assert_token_consistency`); put that wording in
        ``resolution``/``evidence`` instead, or demote the status.
    evidence:
        Path or provenance of the number (report file, npz, benchmark).
    resolution:
        What would have to happen for a non-PASS row to become ``PASS``.
        Optional; :mod:`floquet_soc.validation.report` derives a
        status-specific default when it is empty.
    """

    id: str
    name: str
    status: str
    value: float | None = None
    tol: float | None = None
    unit: str = ""
    category: str = "numerical"
    detail: str = ""
    evidence: str = ""
    resolution: str = ""

    def __post_init__(self):
        if not self.id and not self.name:
            raise ValueError("CheckResult needs at least one of id/name")
        if not self.id:
            self.id = self.name
        if not self.name:
            self.name = self.id
        if self.status not in STATUSES:
            raise ValueError(f"{self.id}: bad status {self.status!r}; "
                             f"expected one of {STATUSES}")
        if self.category not in CATEGORIES:
            raise ValueError(f"{self.id}: bad category {self.category!r}; "
                             f"expected one of {CATEGORIES}")
        self.value = None if self.value is None else float(self.value)
        self.tol = None if self.tol is None else float(self.tol)

    # -- helpers -----------------------------------------------------------
    @property
    def is_pass(self) -> bool:
        """True only for the exact ``PASS`` token (never for WARN etc.)."""
        return self.status == PASS

    @property
    def tokens(self) -> list[str]:
        """Uppercase status tokens appearing in ``detail``/``evidence``."""
        return _TOKEN_RE.findall(f"{self.detail} {self.evidence}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CheckResult:
        d = dict(data)
        known = {f for f in cls.__dataclass_fields__}          # noqa: SLF001
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unexpected CheckResult field(s): "
                             f"{sorted(unknown)}; known: {sorted(known)}")
        d.setdefault("name", d.get("id", ""))
        d.setdefault("id", d.get("name", ""))
        return cls(**d)


def as_check_result(item: Any) -> CheckResult:
    """Normalise a dict/CheckResult into a :class:`CheckResult`.

    A tuple/list is read as the dataclass field order
    ``(id, name, status, value, tol, unit, category, detail)``; the shorter
    ``(status, detail, value, tol)`` form used by
    :meth:`ValidationProtocol` checks is handled there, not here.
    """
    if isinstance(item, CheckResult):
        return item
    if isinstance(item, Mapping):
        return CheckResult.from_dict(item)
    if isinstance(item, (tuple, list)):
        if not item or len(item) > 8:
            raise ValueError(f"cannot coerce {item!r} into CheckResult")
        keys = ("id", "name", "status", "value", "tol", "unit", "category",
                "detail")
        return CheckResult(**dict(zip(keys, item)))
    raise TypeError(f"cannot coerce {type(item).__name__} into CheckResult")


# ------------------------------------------------------------------- protocol
@dataclass
class _Registered:
    check_id: str
    name: str
    fn: Callable[[dict], Any] | None
    requires: tuple[str, ...]
    category: str
    evidence: str
    static: CheckResult | None = None


class ValidationProtocol:
    """Register checks, run them against a context, summarise the tokens.

    Usage::

        proto = ValidationProtocol("static checks")
        proto.register(check_hermiticity, requires=("model",))
        proto.register(lambda ctx: CheckResult(
            id="kramers", name="Kramers off-grid", status=WARN, ...))
        results = proto.run({"model": model})
        proto.summarize()   # {"counts": {...}, "total": n, "worst": "WARN"}

    A check is a callable ``fn(context) -> CheckResult | dict | tuple | None``.
    Missing data must not abort the run:

    * ``requires=(...)`` names context keys; if any is absent/``None`` the
      check is not called and yields ``NEEDS_INPUT``.
    * raise :class:`MissingInputError` (or ``KeyError``/``AttributeError``/
      ``TypeError``) from inside a check -> ``NEEDS_INPUT`` with the message.
    * any other exception -> ``FAIL`` with ``internal error: ...`` (a broken
      check is a defect, not a pass).
    * returning ``None`` -> ``NEEDS_INPUT``.

    Results keep registration order; ``run`` may be called repeatedly and
    ``summarize`` always reflects the latest run.
    """

    def __init__(self, title: str = "", context: Mapping | None = None):
        self.title = title
        self._entries: list[_Registered] = []
        self._results: list[CheckResult] = []
        self.context: dict = dict(context or {})

    # -- registration ------------------------------------------------------
    def register(self, check, *, name: str | None = None,
                 check_id: str | None = None, category: str = "numerical",
                 evidence: str = "",
                 requires: Sequence[str] = ()) -> ValidationProtocol:
        """Add a check (callable) or a pre-built :class:`CheckResult`."""
        if category not in CATEGORIES:
            raise ValueError(f"bad category {category!r}; "
                             f"expected one of {CATEGORIES}")
        if isinstance(check, CheckResult):
            self._entries.append(_Registered(
                check.id, check.name, None, (), check.category,
                check.evidence or evidence, static=check))
            return self
        if not callable(check):
            raise TypeError("registered check must be callable or a "
                            "CheckResult")
        cid = (check_id or getattr(check, "__name__", "")
               or f"check_{len(self._entries)}")
        self._entries.append(_Registered(
            cid, name or getattr(check, "__name__", cid) or cid, check,
            tuple(requires or ()), category, evidence))
        return self

    def extend(self, checks: Iterable) -> ValidationProtocol:
        for item in checks:
            self.register(item)
        return self

    def __len__(self) -> int:
        return len(self._entries)

    # -- execution ---------------------------------------------------------
    def run(self, context: Mapping | None = None) -> list[CheckResult]:
        """Execute every registered check; never raises on missing data."""
        ctx = dict(self.context)
        if context:
            ctx.update(context)
        out: list[CheckResult] = []
        for entry in self._entries:
            if entry.static is not None:
                out.append(entry.static)
                continue
            missing = [k for k in entry.requires
                       if ctx.get(k) is None]
            if missing:
                out.append(self._needs_input(
                    entry, f"missing context key(s) {missing}; "
                           f"supply them to run this check"))
                continue
            try:
                raw = entry.fn(ctx)  # type: ignore[misc]
            except MissingInputError as exc:
                out.append(self._needs_input(entry, str(exc)))
            except (KeyError, AttributeError, TypeError) as exc:
                out.append(self._needs_input(
                    entry, f"missing/invalid input: {type(exc).__name__}: "
                           f"{exc}"))
            except Exception as exc:                     # noqa: BLE001
                out.append(CheckResult(
                    id=entry.check_id, name=entry.name, status=FAIL,
                    category=entry.category, evidence=entry.evidence,
                    detail=f"internal error: {type(exc).__name__}: {exc}",
                    resolution="Fix the implementation of this check and "
                               "re-run it; this row is not a numerical "
                               "result."))
            else:
                out.append(self._coerce(raw, entry))
        self._results = out
        return out

    @property
    def results(self) -> list[CheckResult]:
        return list(self._results)

    # -- summary -----------------------------------------------------------
    def summarize(self) -> dict:
        """``{"counts": {...}, "total": n, "worst": token|None}``.

        The five benchmark-schema tokens are always present (zero included);
        other tokens appear only when non-zero.  ``worst`` is the most severe
        status by :data:`SEVERITY`, ``None`` when nothing ran.
        """
        counts: Counter = Counter()
        for res in self._results:
            counts[res.status] += 1
        summary = {s: int(counts.get(s, 0)) for s in SUMMARY_ORDER}
        for s in STATUSES:
            if s not in SUMMARY_ORDER and counts.get(s):
                summary[s] = int(counts[s])
        worst = None
        if self._results:
            worst = max((r.status for r in self._results),
                        key=lambda s: SEVERITY[s])
        return {"counts": summary, "total": len(self._results),
                "worst": worst}

    # -- internals ---------------------------------------------------------
    @staticmethod
    def _needs_input(entry: _Registered, detail: str) -> CheckResult:
        return CheckResult(
            id=entry.check_id, name=entry.name, status=NEEDS_INPUT,
            category=entry.category, evidence=entry.evidence, detail=detail,
            resolution="Supply the input data this check needs and re-run; "
                       "until then the row is not counted as PASS and must "
                       "not be reported as PASS.")

    @staticmethod
    def _coerce(raw: Any, entry: _Registered) -> CheckResult:
        if raw is None:
            return ValidationProtocol._needs_input(
                entry, "check returned no result (no data available)")
        if isinstance(raw, CheckResult):
            return raw
        if isinstance(raw, Mapping):
            data = dict(raw)
            data.setdefault("id", entry.check_id)
            data.setdefault("name", entry.name)
            data.setdefault("category", entry.category)
            data.setdefault("evidence", entry.evidence)
            return CheckResult.from_dict(data)
        if isinstance(raw, (tuple, list)):
            status, detail = raw[0], raw[1] if len(raw) > 1 else ""
            value = raw[2] if len(raw) > 2 else None
            tol = raw[3] if len(raw) > 3 else None
            return CheckResult(id=entry.check_id, name=entry.name,
                               status=status, value=value, tol=tol,
                               category=entry.category,
                               evidence=entry.evidence, detail=detail)
        raise TypeError(f"check {entry.check_id!r} returned "
                        f"{type(raw).__name__}; expected CheckResult/dict/tuple/None")


# ------------------------------------------------------ cross-material standard
def cross_validate(materials: Mapping[str, float], tolerance, *,
                   worse_than: str = "larger") -> dict:
    """Judge several materials against one standard.

    ``materials`` maps material name -> metric value.  ``tolerance`` is a
    float, a :class:`Tolerance` or a key of :data:`TOLERANCES`.
    ``worse_than="larger"`` means larger values are worse (a deviation
    metric, so the bound is ``<=``); ``"smaller"`` means smaller is worse
    (e.g. a correlation, bound ``>=``).

    Reported statistics are the median and the MAD
    ``median(|x - median|)`` plus its 1.4826-scaled Gaussian equivalent.
    A material is an **outlier** when ``|x - median| > 3 * MAD`` or when it
    falls outside the tolerance (i.e. is not inside the raw bound).  With
    ``MAD == 0`` any deviation from the median counts as an outlier.

    ``worse_than`` decides the bound actually applied (``<=`` for
    ``"larger"``, ``>=`` for ``"smaller"``); for a registered
    ``measured_ceiling`` tolerance a value inside the recorded number is
    still reported as ``WARN`` (``status``), never as ``PASS`` -- see
    :meth:`Tolerance.verdict`.  ``tolerance_status`` keeps the raw
    comparison so the two claims stay separable.

    Returns a dict with ``key/tolerance/unit/direction/worse_than/kind/n/
    median/mad/mad_scaled/mad_outlier_threshold/min/max/spread/materials/
    outliers/status/consistent``; per material ``{"value", "status",
    "tolerance_status", "deviation_from_median", "mad_outlier",
    "within_tolerance", "outlier"}``.
    """
    if worse_than not in ("larger", "smaller"):
        raise ValueError("worse_than must be 'larger' or 'smaller', got "
                         f"{worse_than!r}")
    values: dict[str, float] = {}
    for name, value in dict(materials).items():
        try:
            values[str(name)] = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"material {name!r}: non-numeric metric "
                             f"{value!r}") from None
    if not values:
        raise ValueError("materials must not be empty")
    if any(not math.isfinite(v) for v in values.values()):
        raise ValueError(f"non-finite metric in {values!r}")

    key = None
    if isinstance(tolerance, Tolerance):
        tol = tolerance
    elif isinstance(tolerance, str):
        tol = tolerance_of(tolerance)
        key = tol.key
    else:
        direction = "<=" if worse_than == "larger" else ">="
        tol = Tolerance(
            key="ad-hoc", value=float(tolerance), direction=direction,
            source="floquet_soc/validation/protocol.py",
            rationale=("ad-hoc bound passed directly to cross_validate "
                       "(0.5x of the caller's value); not registered in "
                       "TOLERANCES (floquet_soc/validation/tolerances.py)."))
    # ``worse_than`` decides the bound; abs-forms collapse to their
    # one-sided equivalent because every registered cross-material metric is
    # a non-negative deviation or a non-negative correlation.
    direction = "<=" if worse_than == "larger" else ">="

    names = list(values)
    arr = np.asarray([values[n] for n in names], float)
    median = float(np.median(arr))
    dev = arr - median
    mad = float(np.median(np.abs(dev)))
    mad_scaled = 1.4826 * mad
    threshold = 3.0 * mad

    per_material: dict[str, dict] = {}
    outliers: list[str] = []
    statuses: list[str] = []
    for name, value, deviation in zip(names, arr, dev):
        raw = classify(float(value), tol.value, direction)
        # a measured_ceiling can certify "no regression" only, never "pass"
        status = (WARN if raw == PASS and tol.kind == "measured_ceiling"
                  else raw)
        mad_outlier = bool(abs(float(deviation)) > threshold)
        inside = raw == PASS
        outlier = bool(mad_outlier or not inside)
        per_material[name] = dict(
            value=float(value), status=status, tolerance_status=raw,
            deviation_from_median=float(deviation),
            mad_outlier=mad_outlier, within_tolerance=inside,
            outlier=outlier)
        if outlier:
            outliers.append(name)
        statuses.append(status)

    if FAIL in statuses:
        overall = FAIL
    elif any(s != PASS for s in statuses) or outliers:
        overall = WARN
    else:
        overall = PASS

    return dict(
        key=key or (tol.key if tol.key != "ad-hoc" else None),
        tolerance=float(tol.value), unit=tol.unit, direction=direction,
        worse_than=worse_than, kind=tol.kind,
        n=len(names), median=median, mad=mad, mad_scaled=mad_scaled,
        mad_outlier_threshold=threshold,
        min=float(arr.min()), max=float(arr.max()),
        spread=float(arr.max() - arr.min()),
        materials=per_material, outliers=outliers,
        status=overall, consistent=overall == PASS)


# -------------------------------------------------------- token self-consistency
def assert_token_consistency(results: Iterable, summary: Mapping | None = None) -> bool:
    """Hard self-check: no non-PASS token may ever be counted as a pass.

    Rules:

    1. Every row's status must be a known token.
    2. A row whose status is ``PASS`` must not carry a non-PASS token
       (``WARN``/``NOT_VALIDATED``/``NEEDS_INPUT``/``BLOCKED``/... ) in its
       ``detail``/``evidence`` text -- that is the loophole that lets a
       "PASS (carrying NOT_VALIDATED)" row masquerade as validated.  Demote
       the status or move the wording out of ``detail``.
    3. When ``summary`` is given (a ``{"counts": {...}}`` mapping or a bare
       counts mapping), every declared count must equal the actual count and
       ``total`` must equal the number of rows: ``NOT_VALIDATED`` /
       ``NEEDS_INPUT`` / ``BLOCKED`` rows counted under ``PASS`` raise.

    Returns ``True``; raises ``AssertionError`` with all violations listed.
    """
    rows = [as_check_result(r) for r in results]
    problems: list[str] = []

    for row in rows:
        if row.status not in STATUSES:            # defence in depth
            problems.append(f"{row.id!r}: unknown status token {row.status!r}")
            continue
        if row.status == PASS:
            leaked = sorted({t for t in row.tokens if t != PASS})
            if leaked:
                problems.append(
                    f"{row.id!r} is counted as PASS but its text carries "
                    f"non-PASS token(s) {leaked}: {row.detail[:160]!r}")

    counts = Counter(r.status for r in rows)
    n_pass = int(counts.get(PASS, 0))

    if summary is not None:
        if not isinstance(summary, Mapping):
            problems.append("summary is not a mapping")
            declared: Mapping = {}
            declared_total = None
        else:
            counts_block = summary.get("counts", summary)
            declared = counts_block if isinstance(counts_block, Mapping) else {}
            declared_total = summary.get("total", declared.get("total"))
        declared_pass = int(declared.get(PASS, 0) or 0)
        if declared_pass != n_pass:
            problems.append(
                f"summary declares {PASS}={declared_pass} but only {n_pass} "
                f"row(s) carry status {PASS} (non-PASS rows must not be "
                f"counted as PASS)")
        for status, n_declared in declared.items():
            if status in ("total", "worst"):
                continue
            if status not in STATUSES:
                problems.append(f"summary carries unknown token {status!r}")
                continue
            n_declared = int(n_declared or 0)
            actual = int(counts.get(status, 0))
            if n_declared != actual:
                problems.append(
                    f"summary declares {status}={n_declared} but the rows "
                    f"contain {actual}")
        if declared_total is not None:
            if int(declared_total or 0) != len(rows):
                problems.append(
                    f"summary total={declared_total} but {len(rows)} "
                    f"row(s) were given")

    if problems:
        raise AssertionError("token consistency violated: "
                             + " | ".join(problems))
    return True


__all__ = [
    # status vocabulary (re-exported from .judgement)
    "PASS", "WARN", "FAIL", "BLOCKED", "SKIP",
    "NEEDS_INPUT", "NOT_VALIDATED", "UNCONVERGED", "NOT_APPLICABLE",
    "STATUSES", "NON_PASS", "SUMMARY_ORDER", "SEVERITY", "CATEGORIES",
    "DIRECTIONS", "TOLERANCE_KINDS", "DEFAULT_WARN_FACTOR",
    "MissingInputError",
    # data types / registry (re-exported from .tolerances)
    "CheckResult", "Tolerance", "TOLERANCES", "tolerance_of",
    # judgement (re-exported from .judgement)
    "violation_ratio", "classify", "as_check_result",
    "ValidationProtocol", "cross_validate", "assert_token_consistency",
]
