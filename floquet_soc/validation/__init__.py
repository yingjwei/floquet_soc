# -*- coding: utf-8 -*-
"""Validation utilities.

Layers, deliberately kept separate (and each small enough to stay out of the
``tools/debt_monitor.py`` module-size check):

* :mod:`floquet_soc.validation.judgement` -- status vocabulary (``PASS`` /
  ``WARN`` / ``FAIL`` / ``BLOCKED`` / ``SKIP`` / ``NEEDS_INPUT`` /
  ``NOT_VALIDATED`` / ``UNCONVERGED`` / ``NOT_APPLICABLE``),
  :func:`classify` tri-state judgement and :func:`violation_ratio`.
* :mod:`floquet_soc.validation.tolerances` -- :class:`Tolerance`,
  :data:`TOLERANCES` (every number carries the repository file it came from)
  and :func:`tolerance_of`.
* :mod:`floquet_soc.validation.protocol` -- :class:`CheckResult`,
  :class:`ValidationProtocol`, :func:`cross_validate` and the hard
  :func:`assert_token_consistency` self-check.  It re-exports the two modules
  above, so the historical import paths keep working.
* :mod:`floquet_soc.validation.report` -- ``report.md`` / ``report.json``
  rendering aligned with ``benchmarks/*`` reports.
* :mod:`floquet_soc.validation.dft_spin` -- the DFT spin-texture cross-check
  (``read_spin_texture_dat`` / ``compare`` / ``save_and_plot``).  Unchanged;
  it still imports its plotting stack, so it is exported **lazily** here and
  does not slow down protocol-only users.

Only ``PASS`` counts as a pass.  ``WARN`` / ``NOT_VALIDATED`` /
``NEEDS_INPUT`` / ``BLOCKED`` / ``UNCONVERGED`` / ``NOT_APPLICABLE`` / ``SKIP``
/ ``FAIL`` keep their own tokens, per ``docs/STATUS_REGISTRY.md`` §8.
"""
from __future__ import annotations

from .judgement import (BLOCKED, CATEGORIES, DEFAULT_WARN_FACTOR, DIRECTIONS,
                        FAIL, NEEDS_INPUT, NON_PASS, NOT_APPLICABLE,
                        NOT_VALIDATED, PASS, SEVERITY, SKIP, STATUSES,
                        SUMMARY_ORDER, TOLERANCE_KINDS, UNCONVERGED, WARN)
from .protocol import (CheckResult, MissingInputError, ValidationProtocol,
                       as_check_result, assert_token_consistency, classify,
                       cross_validate, violation_ratio)
from .report import JSON_SCHEMA, render_markdown, write_report
from .tolerances import TOLERANCES, Tolerance, tolerance_of

__all__ = [
    # protocol tokens / tables
    "PASS", "WARN", "FAIL", "BLOCKED", "SKIP",
    "NEEDS_INPUT", "NOT_VALIDATED", "UNCONVERGED", "NOT_APPLICABLE",
    "STATUSES", "NON_PASS", "SUMMARY_ORDER", "SEVERITY", "CATEGORIES",
    "DIRECTIONS", "TOLERANCE_KINDS", "DEFAULT_WARN_FACTOR",
    "MissingInputError",
    # protocol API
    "CheckResult", "Tolerance", "TOLERANCES", "tolerance_of",
    "classify", "violation_ratio", "as_check_result",
    "ValidationProtocol", "cross_validate", "assert_token_consistency",
    # report API
    "JSON_SCHEMA", "render_markdown", "write_report",
    # DFT cross-check (lazy, see __getattr__)
    "dft_spin", "read_spin_texture_dat", "compare_dft_spin",
    "save_and_plot_dft_spin",
]

#: Lazily exported names from :mod:`floquet_soc.validation.dft_spin`.
_LAZY = {
    "dft_spin": ("dft_spin",),
    "read_spin_texture_dat": ("dft_spin", "read_spin_texture_dat"),
    "compare_dft_spin": ("dft_spin", "compare"),
    "save_and_plot_dft_spin": ("dft_spin", "save_and_plot"),
}


def __getattr__(name: str):
    """PEP 562 lazy export of the DFT cross-check (keeps ``dft_spin`` intact).

    Importing the protocol must not drag in matplotlib/observables, so the
    DFT module is resolved on first use; ``compare`` keeps its historical
    name in ``dft_spin`` and is also reachable here as
    ``compare_dft_spin`` to avoid clashing with :func:`cross_validate`.
    """
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod = importlib.import_module("." + target[0], __name__)
    if len(target) == 1:
        value = mod
    else:
        value = getattr(mod, target[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals()))
