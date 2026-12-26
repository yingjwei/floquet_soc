# -*- coding: utf-8 -*-
"""Markdown rendering of the semantic scan layer (``soc_scan_semantic.md``).

Kept apart from ``_semantic_scan`` so both modules stay small: the
classification and the subspace physics live there, the human-readable report
lives here.  The report replaces the practice of deleting affected results: it
never removes or moves a file, it only states, row by row, at which level each
number may be cited (usable / subspace only / not usable).
"""
from __future__ import annotations

import os

import numpy as np

from ._semantic_scan import (AVAILABILITY_LABEL, CLASS_SINGLE, CLASSES,
                             SEMANTIC_WMAIN_MIN)


def _fmt(v, nd=3):
    if v is None:
        return "—"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(x):
        return "—"
    return f"{x:.{nd}f}"


def _mev(v):
    """eV -> meV string (None-safe)."""
    return _fmt(None if v is None else float(v) * 1e3, 4)


def write_semantic_report(res, outdir):
    """Write ``soc_scan_semantic.md`` from ``res['semantic']``.

    Purely additive: the JSON keeps its key structure (one extra ``semantic``
    field) and no result file is deleted or moved.
    """
    sem = res.get("semantic") or {}
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "soc_scan_semantic.md")
    overall = sem.get("overall") or {}
    pts = sem.get("points") or {}
    groups = sem.get("groups") or {}
    dims = sem.get("dimensions") or {}
    labels = sem.get("availability_legend") or AVAILABILITY_LABEL
    counts = overall.get("counts") or {}
    gs = overall.get("gap_stats") or {}
    band_group = {}
    for gname, bands in groups.items():
        for b in bands:
            band_group[int(b)] = gname

    lines = [
        "# soc_scan semantic precision report (materials with gap < 5 meV)",
        "",
        "> This report replaces deleting the affected results in `outputs/`: "
        "nothing is deleted or hidden, every number is tagged with the level "
        "at which it may be cited.",
        "",
        "## 1. Criteria",
        "",
        "```text",
        sem.get("criterion", "—"),
        "```",
        "",
        f"- criterion source: `{sem.get('criterion_source', '—')}`",
        f"- subspace criterion: `{sem.get('subspace_criterion', '—')}`",
        f"- thresholds: single-band gap tol = {_fmt(sem.get('tol_meV'), 3)} meV; "
        f"TRIM exact-degeneracy tol {sem.get('trim_tol_ev', '—')} eV; "
        f"w_main >= {SEMANTIC_WMAIN_MIN:g}",
        f"- time_reversal: {sem.get('time_reversal')}, "
        f"inversion: {sem.get('inversion')}",
        "",
        "## 2. Semantic precision summary",
        "",
        "| quantity | value |",
        "|---|---|",
        f"| target-band entries | {overall.get('n_total', 0)} |",
    ]
    n_total = overall.get("n_total") or 0
    for cls in CLASSES:
        n = counts.get(cls, 0)
        ratio = (n / n_total) if n_total else None
        lines.append(f"| {cls} | {n} ({_fmt((ratio or 0) * 100, 1)}%) |")
    lines.append(
        f"| static gap min / median / max (meV) | {_mev(gs.get('min'))} / "
        f"{_mev(gs.get('median'))} / {_mev(gs.get('max'))} |")
    lines += [f"| verdict | **{overall.get('status', '—')}** — "
              f"{overall.get('reason', '—')} |", ""]

    mq = dims.get("matching_quality") or {}
    ld = dims.get("label_determinacy") or {}
    sv = dims.get("subspace_validity") or {}
    g2t = ld.get("gap_over_tol_stats") or {}
    lines += ["## 3. Three independent dimensions (not interchangeable)", "",
              "| dimension | status | evidence |", "|---|---|---|",
              f"| matching_quality (solver / matching) | **{mq.get('status')}** | "
              f"overlap_min={_fmt(mq.get('overlap_min'), 4)}, "
              f"w_main_min={_fmt(mq.get('w_main_min'), 4)}, "
              f"w_sum_min={_fmt(mq.get('w_sum_min'), 4)} — "
              f"{mq.get('reason', '—')} |",
              f"| label_determinacy (single-band label) | **{ld.get('status')}** | "
              f"gap/tol min={_fmt(g2t.get('min'), 4)}, "
              f"median={_fmt(g2t.get('median'), 4)}; "
              f"{ld.get('n_determinate')}/{ld.get('n_total')} determinate — "
              f"{ld.get('reason', '—')} |",
              f"| subspace_validity (subspace) | **{sv.get('status')}** | "
              f"{sv.get('n_symmetry_forced', 0)} symmetry-forced degenerate "
              f"subspaces; {'; '.join((sv.get('rows') or [])[:6]) or '—'} |",
              "",
              "> Why the three are separate: a degenerate target can have "
              "`reliable=False` with `overlap=1.0000` and `w_main=1.0000` — "
              "the matching is ideal and only the single-band *label* is "
              "undecidable. Collapsing the three into one boolean would "
              "misread 'label not usable' as 'solver or matching is broken'.",
              ""]

    lines += ["## 4. Per-target semantic precision (availability of each number: "
              "usable / subspace only / not usable)",
              "",
              "| point | target | gap(meV) | gap/tol | class | overlap | "
              "w_main | subspace_splitting(meV) | availability |",
              "|---|---|---|---|---|---|---|---|---|"]
    for lab, cases in pts.items():
        for _case_key, case in cases.items():
            prec = case.get("precision") or {}
            subs = case.get("subspaces") or {}
            for e in prec.get("entries") or []:
                band = e.get("band")
                gname = band_group.get(int(band)) if band is not None else None
                det = subs.get(gname) or {}
                lines.append(
                    f"| {lab} | {e.get('name')} | "
                    f"{_mev(e.get('static_gap'))} | "
                    f"{_fmt(e.get('gap_over_tol'), 4)} | "
                    f"{e.get('classification')} | "
                    f"{_fmt(e.get('overlap'), 4)} | "
                    f"{_fmt(e.get('w_main'), 4)} | "
                    f"{_fmt(det.get('splitting_max_meV'), 4)} | "
                    f"{labels.get(e.get('availability'), e.get('availability'))} |")
    lines.append("")

    lines += ["## 5. Subspace details", "",
              "| point | case | subspace | completeness | min overlap | "
              "Ebar weighted (meV) | Ebar unweighted (meV) | <sigma>/2 | "
              "w_main | status | splitting interpretation |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab, cases in pts.items():
        for key, case in cases.items():
            for gname, det in (case.get("subspaces") or {}).items():
                lines.append(
                    f"| {lab} | {key} | {gname} | "
                    f"{_fmt(det.get('completeness'), 4)} | "
                    f"{_fmt(det.get('overlap_min'), 4)} | "
                    f"{_mev(det.get('Ebar_weighted'))} | "
                    f"{_mev(det.get('Ebar_unweighted'))} | "
                    f"{_fmt(det.get('spin_trace_norm'), 4)} | "
                    f"{_fmt(det.get('w_main_mean'), 4)} | "
                    f"**{det.get('status')}** | "
                    f"{det.get('splitting_interpretation', '—')} |")
    lines += ["", "### 5.1 Internal splitting spectrum / spin trace / symmetry flags",
              ""]
    for lab, cases in pts.items():
        for key, case in cases.items():
            for gname, det in (case.get("subspaces") or {}).items():
                if det.get("status") == "NOT_APPLICABLE":
                    continue
                tr = det.get("spin_trace") or [None, None, None]
                spl = det.get("splittings") or []
                txt = ", ".join(f"{s['dEbar_meV']:.4g}" for s in spl) or "—"
                lines.append(
                    f"- **{lab}/{key}/{gname}**: 0.5·Tr(Pσ) = "
                    f"({_fmt(tr[0], 4)}, {_fmt(tr[1], 4)}, {_fmt(tr[2], 4)}); "
                    f"pairwise |Ebar_i-Ebar_j| (meV) = [{txt}]; "
                    f"TRIM={det.get('trim')}, "
                    f"symmetry_forcing={det.get('symmetry_forcing')}, "
                    f"symmetry_forced_degeneracy="
                    f"{det.get('symmetry_forced_degeneracy')}, "
                    f"residual_is_numerical={det.get('residual_is_numerical')}"
                    f" ({_fmt(det.get('residual_meV'), 4)} meV); "
                    f"status {det.get('status')} — {det.get('reason', '—')}")
    lines.append("")

    lines += ["## 6. Symmetry-forced degeneracy (why no SOC splitting may be "
              "reported here)", "",
              "- **TRIM channel**: at time-reversal invariant momenta "
              "(k = -k mod G) a time-reversal symmetric system has every band "
              "at least twofold degenerate (Kramers).",
              "- **PT channel**: with both `inversion=true` and "
              "`time_reversal=true`, (PT)^2=-1 forces Kramers degeneracy at "
              "**every k** (a PT-symmetric crystal is exactly degenerate at W "
              "and L as well as at Gamma).",
              "- Where such a symmetry holds, the splitting of a valence or "
              "conduction pair is **exactly zero**: a PT-symmetric model gives "
              "0.000 meV on its grid, while a non-centrosymmetric model with "
              "only the TRIM channel gives 0.1-0.4 meV residuals.",
              "- Those meV values are Fourier-interpolation / numerical "
              "residuals, not SOC splittings; they share their origin with "
              "the Kramers residual diagnostic of "
              "`floquet_soc/observables/kramers.py` (interpolation error on a "
              "coarse grid).",
              "- At a symmetry-forced degeneracy only the subspace average "
              "and the residual magnitude may be quoted; a real SOC splitting "
              "must be measured where the symmetry is lost (a non-TRIM point "
              "midway along Gamma->K, or a non-centrosymmetric structure).",
              ""]

    lines += ["## 7. Not-usable conclusions (listed one by one)", ""]
    unusable = sem.get("unusable") or []
    if unusable:
        lines += [f"- {u}" for u in unusable]
    else:
        lines.append("- none: every target band in this scan is "
                     f"{CLASS_SINGLE}; the subspace analysis was not triggered.")
    lines += ["", "## 8. Notes", "",
              "- `Delta_spin` is a spin-related spectral splitting, not a "
              "microscopic SOC strength; once `single_band_valid` disappears "
              "do not phrase results as 'VBM/CBM single-band' quantities.",
              "- `<sigma>/2 = 0.5·Tr(Pσ)` depends only on the subspace "
              "projector P and is invariant under basis rotations inside the "
              "degenerate block, so it remains defined for degenerate systems.",
              "- `reliable=False` only means 'the single-band label is not "
              "determinate'; it does not mean the solver or the matching is "
              "bad (see section 3).",
              "- All tokens follow the package definition: PASS / WARN / "
              "NEEDS_INPUT / NOT_VALIDATED / NOT_APPLICABLE; WARN is not PASS.",
              ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path
