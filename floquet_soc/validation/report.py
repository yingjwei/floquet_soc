# -*- coding: utf-8 -*-
"""Render validation results as ``report.md`` / ``report.json``.

The layout follows the benchmark reports already in the repository
(``benchmarks/pt.py`` -> ``report.md``/``report.json``, schema
``title`` / ``summary`` / ``checks``), with two deliberate additions:

* the table keeps the benchmark's first two columns (``check`` / ``status``)
  and appends ``value`` / ``tol`` / ``unit`` / ``category`` so a number can be
  audited without opening the JSON;
* every non-PASS row is repeated in a "Non-PASS items" section with its
  reason, its resolution condition and an explicit statement that it **must
  not be reported as PASS**.

:func:`render_markdown` and :func:`write_report` call
:func:`floquet_soc.validation.protocol.assert_token_consistency` before
emitting anything, so a summary that counts a ``WARN`` / ``NOT_VALIDATED`` /
``NEEDS_INPUT`` / ``BLOCKED`` row as ``PASS`` raises ``AssertionError``
instead of producing a report.

JSON schema (``floquet_soc.validation.report/1``)
------------------------------------------------
Superset of the benchmark ``report.json``::

    {
      "schema": "floquet_soc.validation.report/1",
      "title": str,
      "summary": {"PASS": int, "FAIL": int, "WARN": int,
                  "BLOCKED": int, "SKIP": int,   # always present
                  ...non-zero extra tokens...},   # e.g. "NEEDS_INPUT": 1
      "total": int,
      "worst": str | null,
      "checks": [{"id", "name", "status", "detail",
                  "value", "tol", "unit", "category",
                  "evidence", "resolution"}, ...],
      "meta": {...}                               # caller supplied, optional
    }

The five ``summary`` keys and the ``name``/``status``/``detail``/``value``/
``tol`` fields of each check are exactly the benchmark schema; everything
else is additive, so existing consumers keep working.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterable, Mapping

from .protocol import (BLOCKED, FAIL, NEEDS_INPUT, NOT_APPLICABLE,
                       NOT_VALIDATED, PASS, SEVERITY, SKIP, STATUSES,
                       SUMMARY_ORDER, UNCONVERGED, WARN, CheckResult,
                       as_check_result, assert_token_consistency)

__all__ = ["JSON_SCHEMA", "render_markdown", "write_report"]

JSON_SCHEMA = "floquet_soc.validation.report/1"

_TOKEN_NOTE = ("This row has status `{status}` and **must not be reported "
               "as PASS**; only `PASS` counts as a pass.")

_RESOLUTION_BY_STATUS = {
    WARN: "Bring the metric inside the tolerance and provide independent "
          "evidence (an independent benchmark, official reference data or a "
          "same-basis re-run) before it can be called PASS; until then the "
          "status stays {status}.",
    FAIL: "The metric is far outside the tolerance or an implementation "
          "defect is present: locate the root cause, fix it and re-run; do "
          "not relax the tolerance to turn FAIL into PASS.",
    NEEDS_INPUT: "Supply the input this check needs (model / spin / results "
                 "context data) and re-run; without the data the row is "
                 "neither PASS nor FAIL.",
    NOT_VALIDATED: "Provide an independent validation (independent benchmark, "
                   "official Wannier90 data or an equivalent external "
                   "reference) before quoting the number; until then the "
                   "number is not usable for quantitative conclusions.",
    UNCONVERGED: "Increase the convergence parameters (n_step / m_sp / grid "
                 "density) and re-run until the tolerance is met; affected "
                 "states stay labelled UNCONVERGED.",
    BLOCKED: "Remove the external blocker first (missing official data, "
             "executable or historical run); until then the row stays "
             "BLOCKED.",
    NOT_APPLICABLE: "This dimension does not apply to the current system or "
                    "interface (fixed by symmetry/protocol); keep it "
                    "NOT_APPLICABLE, never rewrite it as PASS.",
    SKIP: "The check was skipped (missing environment or input); supply them "
          "and re-run -- a skip is not a pass.",
}


# ----------------------------------------------------------------- formatting
def _counts(rows: list[CheckResult]) -> dict:
    """Benchmark-schema summary: five tokens always, extra tokens if non-zero."""
    counts: Counter = Counter()
    for row in rows:
        counts[row.status] += 1
    summary = {s: int(counts.get(s, 0)) for s in SUMMARY_ORDER}
    for status in STATUSES:
        if status not in SUMMARY_ORDER and counts.get(status):
            summary[status] = int(counts[status])
    return summary


def _worst(rows: list[CheckResult]) -> str | None:
    if not rows:
        return None
    return max((r.status for r in rows), key=lambda s: SEVERITY[s])


def _fmt(value: float | None) -> str:
    if value is None:
        return "—"
    value = float(value)
    if value == 0.0:
        return "0"
    if abs(value) < 1e-3 or abs(value) >= 1e5:
        return f"{value:.3e}"
    return f"{value:.6g}"


def _cell(text: str) -> str:
    """Make a string safe inside a markdown table cell."""
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def _resolution(row: CheckResult, tol: float | None) -> str:
    if row.resolution:
        return row.resolution
    template = _RESOLUTION_BY_STATUS.get(row.status, "")
    text = template.format(status=row.status) if template else ""
    if row.status == WARN and tol is not None:
        tol_txt = _fmt(tol) + (f" {row.unit}" if row.unit else "")
        text = (f"Bring the metric inside the tolerance {tol_txt} and provide "
                f"independent evidence before it can be called PASS; until "
                f"then it stays WARN.")
    return text or "None (the check passed or needs no action)."


# --------------------------------------------------------------- markdown
def render_markdown(results: Iterable, title: str,
                    meta: Mapping | None = None) -> str:
    """Render results as the benchmark-style ``report.md`` text.

    Same skeleton as ``benchmarks/*.py`` reports::

        # <title>
        * **meta key**: value          (optional)
        Summary: **PASS**=n, **FAIL**=n, **WARN**=n, **BLOCKED**=n, **SKIP**=n
        | check | status | value | tol | unit | category | detail |
        ...
        ## Non-PASS items (must not be reported as PASS)
        ### `<id>` — **<STATUS>**  + reason / resolution / evidence / token note

    Raises ``AssertionError`` (via ``assert_token_consistency``) when a summary
    would count a non-PASS row as ``PASS``, or when a ``PASS`` row's text
    carries a non-PASS token.
    """
    rows = [as_check_result(r) for r in results]
    counts = _counts(rows)
    worst = _worst(rows)
    assert_token_consistency(rows, {"counts": counts, "total": len(rows)})

    lines: list[str] = [f"# {title}", ""]
    if meta:
        for key, value in dict(meta).items():
            lines.append(f"* **{key}**: {value}")
        lines.append("")
    lines.append("Summary: " + ", ".join(
        f"**{k}**={v}" for k, v in counts.items()))
    lines.append("")
    lines.append(f"Total **{len(rows)}** checks; worst token "
                 f"**{worst}**. Only `PASS` counts as a pass: `WARN` / "
                 f"`NOT_VALIDATED` / `NEEDS_INPUT` / `BLOCKED` / "
                 f"`UNCONVERGED` / `NOT_APPLICABLE` / `SKIP` / `FAIL` must "
                 f"never be reported as PASS.")
    lines.append("")
    lines.append("| check | status | value | tol | unit | category | detail |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in rows:
        lines.append(
            f"| `{row.id}` | **{row.status}** | {_fmt(row.value)} | "
            f"{_fmt(row.tol)} | {_cell(row.unit) or '—'} | "
            f"{_cell(row.category)} | {_cell(row.detail)} |")
    lines.append("")

    lines.append("## Non-PASS items (must not be reported as PASS)")
    lines.append("")
    bad = [r for r in rows if r.status != PASS]
    if not bad:
        lines.append("None: every check is `PASS`.")
        lines.append("")
    for row in bad:
        lines.append(f"### `{row.id}` — **{row.status}**")
        lines.append("")
        lines.append(f"* check: {row.name}")
        lines.append(f"* category: {row.category}")
        metric = _fmt(row.value)
        if row.tol is not None:
            tol_txt = _fmt(row.tol) + (f" {row.unit}" if row.unit else "")
            metric += f" (tolerance {tol_txt})"
        lines.append(f"* metric: {metric}")
        lines.append(f"* reason: {row.detail or 'no detail supplied (the row cannot be cited)'}")
        lines.append(f"* resolution: {_resolution(row, row.tol)}")
        lines.append(f"* evidence: {row.evidence or 'no evidence path supplied'}")
        lines.append(f"* token note: {_TOKEN_NOTE.format(status=row.status)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------------- JSON
def _payload(rows: list[CheckResult], title: str,
             meta: Mapping | None) -> dict:
    return {
        "schema": JSON_SCHEMA,
        "title": title,
        "summary": _counts(rows),
        "total": len(rows),
        "worst": _worst(rows),
        "checks": [row.to_dict() for row in rows],
        "meta": dict(meta or {}),
    }


def write_report(outdir: str, results: Iterable, title: str,
                 meta: Mapping | None = None,
                 formats: Iterable[str] = ("md", "json"),
                 stem: str = "report") -> dict:
    """Write ``<outdir>/<stem>.md`` and/or ``<outdir>/<stem>.json``.

    ``formats`` accepts ``"md"`` and/or ``"json"`` (a bare string is treated
    as one format).  The JSON is the schema documented in the module
    docstring; the markdown is :func:`render_markdown`.

    Returns ``{"md": path|None, "json": path|None, "summary": counts,
    "total": n, "worst": token|None, "non_pass": [ids], "outdir": dir}``.

    Both renderers run :func:`assert_token_consistency` first, so an
    inconsistent summary raises ``AssertionError`` before anything is
    written.
    """
    if isinstance(formats, str):
        formats = (formats,)
    formats = tuple(str(f).lower() for f in formats)
    unknown = [f for f in formats if f not in ("md", "json")]
    if unknown:
        raise ValueError(f"unknown format(s) {unknown}; use 'md' and/or 'json'")
    if not formats:
        raise ValueError("formats must request at least one of 'md'/'json'")

    rows = [as_check_result(r) for r in results]
    counts = _counts(rows)
    worst = _worst(rows)
    assert_token_consistency(rows, {"counts": counts, "total": len(rows)})

    os.makedirs(outdir, exist_ok=True)
    out: dict = {"md": None, "json": None, "summary": counts,
                 "total": len(rows), "worst": worst,
                 "non_pass": [r.id for r in rows if r.status != PASS],
                 "outdir": outdir}
    if "md" in formats:
        path = os.path.join(outdir, stem + ".md")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(render_markdown(rows, title, meta=meta))
        out["md"] = path
    if "json" in formats:
        path = os.path.join(outdir, stem + ".json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(_payload(rows, title, meta), fh, indent=2,
                      ensure_ascii=False,
                      default=lambda o: o.tolist() if hasattr(o, "tolist")
                      else str(o))
            fh.write("\n")
        out["json"] = path
    return out
