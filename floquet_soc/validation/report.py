# -*- coding: utf-8 -*-
"""Render validation results as ``report.md`` / ``report.json``.

The layout follows the benchmark reports already in the repository
(``benchmarks/pt.py`` -> ``report.md``/``report.json``, schema
``title`` / ``summary`` / ``checks``), with two deliberate additions:

* the table keeps the benchmark's first two columns (``check`` / ``status``)
  and appends ``value`` / ``tol`` / ``unit`` / ``category`` so a number can be
  audited without opening the JSON;
* every non-PASS row is repeated in a "非 PASS 项" section with its reason,
  its resolution condition and an explicit statement that it **不得表述为
  PASS** -- the rule frozen in ``docs/STATUS_REGISTRY.md`` §8.1.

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

_TOKEN_NOTE = "该项状态为 `{status}`，**不得表述为 PASS**；只有 `PASS` 计入通过。"

_RESOLUTION_BY_STATUS = {
    WARN: "把该项指标压到容差以内并给出独立证据（独立 benchmark / 官方参考数据 / "
          "同基组复跑）后，才可以改判 PASS；在此之前保持 {status}。",
    FAIL: "指标远超容差或存在实现缺陷：先定位根因并修正，再重跑；不得靠放宽容差把"
          "FAIL 变成 PASS。",
    NEEDS_INPUT: "补齐该检查所需的输入（model / spin / results 等 context 数据）后"
                 "重跑该项；缺数据时该项既不是 PASS 也不是 FAIL。",
    NOT_VALIDATED: "提供独立验证（独立 benchmark、官方 Wannier90 数据或等价外部参考）"
                   "后重新判定；在此之前该项的数字不得用于定量结论。",
    UNCONVERGED: "提高收敛参数（n_step / m_sp / 网格密度等）重跑，直到满足对应容差；"
                 "受影响的态单独标 UNCONVERGED。",
    BLOCKED: "先解除外部阻塞（见证据：缺失的官方数据、可执行文件或历史 run），"
             "解除前该项保持 BLOCKED。",
    NOT_APPLICABLE: "该维度对当前体系/接口不适用（对称性/协议决定），保持 "
                    "NOT_APPLICABLE，不得改写为 PASS。",
    SKIP: "该项被跳过（缺环境或输入）；补齐后重跑，跳过不等于通过。",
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
        text = (f"把该项指标压到容差 {tol_txt} 以内并给出独立证据后"
                f"可改判 PASS；在此之前保持 WARN。")
    return text or "无（该项已通过或无需处理）。"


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
        ## 非 PASS 项（不得表述为 PASS）
        ### `<id>` — **<STATUS>**  + 原因 / 解决条件 / 证据 / token 说明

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
                 f"**{worst}**. 只有 `PASS` 计入通过：`WARN` / "
                 f"`NOT_VALIDATED` / `NEEDS_INPUT` / `BLOCKED` / "
                 f"`UNCONVERGED` / `NOT_APPLICABLE` / `SKIP` / `FAIL` 一律"
                 f"不得表述为 PASS。")
    lines.append("")
    lines.append("| check | status | value | tol | unit | category | detail |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in rows:
        lines.append(
            f"| `{row.id}` | **{row.status}** | {_fmt(row.value)} | "
            f"{_fmt(row.tol)} | {_cell(row.unit) or '—'} | "
            f"{_cell(row.category)} | {_cell(row.detail)} |")
    lines.append("")

    lines.append("## 非 PASS 项（不得表述为 PASS）")
    lines.append("")
    bad = [r for r in rows if r.status != PASS]
    if not bad:
        lines.append("无：全部 check 均为 `PASS`。")
        lines.append("")
    for row in bad:
        lines.append(f"### `{row.id}` — **{row.status}**")
        lines.append("")
        lines.append(f"* 检查: {row.name}")
        lines.append(f"* 类别: {row.category}")
        metric = _fmt(row.value)
        if row.tol is not None:
            tol_txt = _fmt(row.tol) + (f" {row.unit}" if row.unit else "")
            metric += f"（容差 {tol_txt}）"
        lines.append(f"* 指标: {metric}")
        lines.append(f"* 原因: {row.detail or '未提供 detail（该行不可用于结论）'}")
        lines.append(f"* 解决条件: {_resolution(row, row.tol)}")
        lines.append(f"* 证据: {row.evidence or '未提供证据路径'}")
        lines.append(f"* token 说明: {_TOKEN_NOTE.format(status=row.status)}")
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
