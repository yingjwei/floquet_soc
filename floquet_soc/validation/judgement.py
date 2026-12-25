# -*- coding: utf-8 -*-
"""Status vocabulary and the tri-state judgement of one measured value.

Split out of the former monolithic ``validation/protocol.py`` (which had grown
to 953 lines) because both the tolerance registry and the protocol object need
these names, and neither should own them.

Contents
--------
* the status vocabulary: ``PASS``/``WARN``/``FAIL``/``BLOCKED``/``SKIP``
  re-exported from ``core/validation.py`` plus the four tokens this repository
  uses for "honestly not a pass": ``NEEDS_INPUT``, ``NOT_VALIDATED``,
  ``UNCONVERGED``, ``NOT_APPLICABLE`` (``docs/STATUS_REGISTRY.md`` §4/§7);
* the ordered views used by reports (``SUMMARY_ORDER``, ``SEVERITY``), the
  limit categories and tolerance directions/kinds frozen in
  ``docs/STATUS_REGISTRY.md``, and ``DEFAULT_WARN_FACTOR``;
* :func:`violation_ratio` and :func:`classify` -- the one explicit,
  auditable place where a number becomes PASS/WARN/FAIL.

Only ``PASS`` counts as a pass.  Everything else stays a non-PASS token, by
construction, and :func:`floquet_soc.validation.protocol.assert_token_consistency`
enforces it.  Missing input is ``NEEDS_INPUT``: an unrun check is never a
passed check.
"""


from __future__ import annotations

import math

from ..core.validation import BLOCKED, FAIL, PASS, SKIP, WARN


# --------------------------------------------------------------------- tokens
NEEDS_INPUT = "NEEDS_INPUT"
NOT_VALIDATED = "NOT_VALIDATED"
UNCONVERGED = "UNCONVERGED"
NOT_APPLICABLE = "NOT_APPLICABLE"

STATUSES = (PASS, WARN, FAIL, BLOCKED, SKIP,
            NEEDS_INPUT, NOT_VALIDATED, UNCONVERGED, NOT_APPLICABLE)
NON_PASS = tuple(s for s in STATUSES if s != PASS)

#: Order used in report summary lines; the first five are the benchmark
#: ``report.json`` schema order, extra tokens follow when present.
SUMMARY_ORDER = (PASS, FAIL, WARN, BLOCKED, SKIP)

#: Ascending severity, used for ``summarize()["worst"]``.  A missing input is
#: deliberately *worse* than a WARN: an unrun check is not a passed check.
SEVERITY = {
    PASS: 0,
    NOT_APPLICABLE: 1,
    SKIP: 2,
    WARN: 3,
    NEEDS_INPUT: 4,
    UNCONVERGED: 5,
    NOT_VALIDATED: 6,
    BLOCKED: 7,
    FAIL: 8,
}

#: Limit categories frozen in ``docs/STATUS_REGISTRY.md``.
CATEGORIES = ("物理", "数值", "数据-环境", "接口约定")

DIRECTIONS = ("<=", ">=", "abs<=", "abs>=")

#: ``acceptance`` = a threshold someone can be held to (from a report/code);
#: ``measured_ceiling`` = the number is the *measured* result of the current
#: data set and is registered as a regression ceiling, not as a pass mark.
TOLERANCE_KINDS = ("acceptance", "measured_ceiling")

#: A violation of at most this factor of the tolerance is a WARN (measurement
#: near a numerical/physical floor); beyond it the check is a FAIL.
DEFAULT_WARN_FACTOR = 2.0


# ------------------------------------------------------------------ judgement
def violation_ratio(value: float, tol: float, direction: str) -> float:
    """How far outside the tolerance ``value`` sits, as a multiplicative ratio.

    ``<=`` 1.0 means inside the tolerance (ratio 1.0 is the boundary and counts
    as inside).  ``+inf`` means the value cannot satisfy the bound at all
    (e.g. a non-positive value against a positive lower bound).
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"bad direction {direction!r}; expected {DIRECTIONS}")
    value = float(value)
    tol = float(tol)
    if not math.isfinite(value):
        return math.inf
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol!r}")
    a = abs(value) if direction.startswith("abs") else value
    if tol == 0.0:
        return 0.0 if a == 0.0 else math.inf
    if direction in ("<=", "abs<="):
        return a / tol
    # lower bounds: value must be >= tol (or |value| >= tol)
    if a <= 0.0:
        return math.inf
    return tol / a


def classify(value: float, tol: float, direction: str = "<=",
             warn_factor: float = DEFAULT_WARN_FACTOR) -> str:
    """Turn a measured ``value`` into ``PASS`` / ``WARN`` / ``FAIL``.

    Explicit, auditable rules (no hidden branches elsewhere):

    * ``direction`` is one of ``"<="``, ``">="``, ``"abs<="``, ``"abs>="``;
      ``abs`` forms compare ``|value|`` against ``tol``.
    * The tolerance is **inclusive**: ``value == tol`` is ``PASS`` for all
      four directions (exactly on the boundary is inside, not a violation).
    * Inside the tolerance -> ``PASS``.
    * Outside but by at most ``warn_factor`` (default 2.0) -> ``WARN``:
      the measurement is near the numerical/physical floor and must not be
      presented as a pass.
    * Outside by more than ``warn_factor`` -> ``FAIL``.  The violation ratio
      is ``value/tol`` for upper bounds and ``tol/value`` for lower bounds
      (see :func:`violation_ratio`), so a lower bound only FAILs once the
      value drops below ``tol/warn_factor`` -- e.g. with ``tol=0.9991`` a
      correlation of 0.60 is a WARN (ratio 1.67) and 0.30 a FAIL (ratio
      3.3); every value outside the tolerance is a non-PASS either way.
    * ``tol == 0`` has no WARN band: only an exact match is ``PASS``,
      anything else is ``FAIL`` (there is no "slightly wrong" zero).
    * A lower bound (``">="``/``"abs>="``) with ``value <= 0`` (or
      ``|value| == 0``) cannot be satisfied -> ``FAIL``.
    * ``value`` is ``None`` or non-finite -> ``NEEDS_INPUT`` (missing
      measurement is not a pass and not a failure).

    ``warn_factor`` must be finite and >= 1; ``direction``/``tol`` are
    validated and raise ``ValueError`` when malformed.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"bad direction {direction!r}; expected {DIRECTIONS}")
    if not math.isfinite(float(warn_factor)) or float(warn_factor) < 1.0:
        raise ValueError(f"warn_factor must be finite and >= 1, "
                         f"got {warn_factor!r}")
    tol = float(tol)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol!r}")
    if value is None:
        return NEEDS_INPUT
    value = float(value)
    if not math.isfinite(value):
        return NEEDS_INPUT
    ratio = violation_ratio(value, tol, direction)
    if ratio <= 1.0:                     # boundary value == tol is inside
        return PASS
    if tol == 0.0:                       # no soft band around an exact zero
        return FAIL
    if ratio <= float(warn_factor):
        return WARN
    return FAIL


__all__ = [
    # status vocabulary
    "PASS", "WARN", "FAIL", "BLOCKED", "SKIP",
    "NEEDS_INPUT", "NOT_VALIDATED", "UNCONVERGED", "NOT_APPLICABLE",
    "STATUSES", "NON_PASS", "SUMMARY_ORDER", "SEVERITY", "CATEGORIES",
    "DIRECTIONS", "TOLERANCE_KINDS", "DEFAULT_WARN_FACTOR",
    # judgement
    "violation_ratio", "classify",
]
