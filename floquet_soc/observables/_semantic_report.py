# -*- coding: utf-8 -*-
"""Markdown rendering of the semantic scan layer (``soc_scan_semantic.md``).

Kept apart from ``_semantic_scan`` so both modules stay small: the
classification and the subspace physics live there, the human-readable report
lives here.  The report is the *replacement* for deleting the affected
``outputs/`` results - it never removes or moves a file, it only states, row by
row, at which level each number may be cited (可用 / 仅子空间可用 / 不可用).
"""
from __future__ import annotations

import os

import numpy as np

from ._semantic_scan import AVAILABILITY_ZH, CLASS_SINGLE, CLASSES, SEMANTIC_WMAIN_MIN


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
    field) and no file under ``outputs/`` is deleted or moved.
    """
    sem = res.get("semantic") or {}
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "soc_scan_semantic.md")
    overall = sem.get("overall") or {}
    pts = sem.get("points") or {}
    groups = sem.get("groups") or {}
    dims = sem.get("dimensions") or {}
    zh = sem.get("availability_legend") or AVAILABILITY_ZH
    counts = overall.get("counts") or {}
    gs = overall.get("gap_stats") or {}
    band_group = {}
    for gname, bands in groups.items():
        for b in bands:
            band_group[int(b)] = gname

    lines = [
        "# soc_scan 语义精度报告（<5 meV 间隙材料）",
        "",
        "> 本报告用子空间语义取代『删除 outputs/ 目录』的做法：不删除、不掩盖，"
        "逐条标注每个数字的可引用级别。",
        "",
        "## 1. 判据",
        "",
        "```text",
        sem.get("criterion", "—"),
        "```",
        "",
        f"- 判据来源: `{sem.get('criterion_source', '—')}`",
        f"- 子空间判据: `{sem.get('subspace_criterion', '—')}`",
        f"- 阈值: single-band gap tol = {_fmt(sem.get('tol_meV'), 3)} meV；"
        f"TRIM 精确简并阈 {sem.get('trim_tol_ev', '—')} eV；"
        f"w_main >= {SEMANTIC_WMAIN_MIN:g}",
        f"- time_reversal: {sem.get('time_reversal')}，"
        f"inversion: {sem.get('inversion')}",
        "",
        "## 2. 语义精度汇总",
        "",
        "| 量 | 值 |",
        "|---|---|",
        f"| 目标带条目 | {overall.get('n_total', 0)} |",
    ]
    n_total = overall.get("n_total") or 0
    for cls in CLASSES:
        n = counts.get(cls, 0)
        ratio = (n / n_total) if n_total else None
        lines.append(f"| {cls} | {n} ({_fmt((ratio or 0) * 100, 1)}%) |")
    lines.append(
        f"| static gap min / median / max (meV) | {_mev(gs.get('min'))} / "
        f"{_mev(gs.get('median'))} / {_mev(gs.get('max'))} |")
    lines += [f"| 判定 | **{overall.get('status', '—')}** — "
              f"{overall.get('reason', '—')} |", ""]

    mq = dims.get("matching_quality") or {}
    ld = dims.get("label_determinacy") or {}
    sv = dims.get("subspace_validity") or {}
    g2t = ld.get("gap_over_tol_stats") or {}
    lines += ["## 3. 三个独立维度（不可互相代替）", "",
              "| 维度 | 状态 | 证据 |", "|---|---|---|",
              f"| matching_quality（solver/匹配） | **{mq.get('status')}** | "
              f"overlap_min={_fmt(mq.get('overlap_min'), 4)}, "
              f"w_main_min={_fmt(mq.get('w_main_min'), 4)}, "
              f"w_sum_min={_fmt(mq.get('w_sum_min'), 4)} — "
              f"{mq.get('reason', '—')} |",
              f"| label_determinacy（单带标签） | **{ld.get('status')}** | "
              f"gap/tol min={_fmt(g2t.get('min'), 4)}, "
              f"median={_fmt(g2t.get('median'), 4)}; "
              f"{ld.get('n_determinate')}/{ld.get('n_total')} 判定可定 — "
              f"{ld.get('reason', '—')} |",
              f"| subspace_validity（子空间） | **{sv.get('status')}** | "
              f"{sv.get('n_symmetry_forced', 0)} 个对称性强制简并子空间；"
              f"{'；'.join((sv.get('rows') or [])[:6]) or '—'} |",
              "",
              "> 三者分离的理由：the spinor benchmark model 的 12 个 target 是 `reliable=False`，"
              "但 `overlap=1.0000`、`w_main=1.0000` —— 匹配是理想的，"
              "只有单带「标签」不可判定。把这三件事写成一个布尔，"
              "就会把「标签不可用」误读成「solver 或匹配有问题」。",
              ""]

    lines += ["## 4. 逐条语义精度（每个数字的可引用级别）", "",
              "| point | target | gap(meV) | gap/tol | class | overlap | "
              "w_main | subspace_splitting(meV) | 结论可用性 |",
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
                    f"{zh.get(e.get('availability'), e.get('availability'))} |")
    lines.append("")

    lines += ["## 5. 子空间明细", "",
              "| point | case | 子空间 | 完整性 | 最小重叠 | Ebar 加权 (meV) | "
              "Ebar 未加权 (meV) | <σ>/2 | w_main | 状态 | 劈裂语义 |",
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
    lines += ["", "### 5.1 子空间内劈裂谱 / 自旋迹 / 对称性标记", ""]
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
                    f"({_fmt(tr[0], 4)}, {_fmt(tr[1], 4)}, {_fmt(tr[2], 4)})；"
                    f"逐对 |Ebar_i-Ebar_j| (meV) = [{txt}]；"
                    f"TRIM={det.get('trim')}，"
                    f"symmetry_forcing={det.get('symmetry_forcing')}，"
                    f"symmetry_forced_degeneracy="
                    f"{det.get('symmetry_forced_degeneracy')}，"
                    f"residual_is_numerical={det.get('residual_is_numerical')}"
                    f"（{_fmt(det.get('residual_meV'), 4)} meV）；"
                    f"状态 {det.get('status')} — {det.get('reason', '—')}")
    lines.append("")

    lines += ["## 6. 对称性强制简并（为什么这里不能报告 SOC 劈裂）", "",
              "- **TRIM 通道**：Γ、X、S 等时间反演不变动量"
              "（k ≡ −k mod G）上，`time_reversal=true` 的体系"
              "**每条带至少二重简并**（Kramers）。",
              "- **PT 通道**：同时有 `inversion=true` 与 `time_reversal=true` 时，"
              "(PT)²=−1 在**每个 k** 都强制 Kramers 简并（Pt 属于这一类，"
              "所以它在非 TRIM 的 W/L 上也是精确 0）。",
              "- 因此在上述对称性成立处，价带对/导带对的分裂在精确算术下"
              "**必须是 0**：Pt 的 4×4×4 网格给出精确 0.000 meV，"
              "the spinor benchmark model（非中心，只有 TRIM 通道）给出 0.1–0.4 meV。",
              "- 这些 meV 值是傅里叶插值/数值残差，与 "
              "`docs/STATUS_REGISTRY.md` 的 W-08（`pt_kramers_offgrid`："
              "median 0.43 meV / max 4.54 meV，4×4×4 插值误差）同源，"
              "**不是 SOC 劈裂**；NA-01（Pt 的 SOC 劈裂 NOT_APPLICABLE）"
              "由此得到独立解释。",
              "- 在对称性强制简并处只能用「子空间平均 + 残差量级」讲话；"
              "真正的 SOC 劈裂必须去**失去该对称性的点**测量"
              "（非 TRIM 的 Γ→K 中间点，或非中心结构）。",
              ""]

    lines += ["## 7. 不可用结论（逐条列出）", ""]
    unusable = sem.get("unusable") or []
    if unusable:
        lines += [f"- {u}" for u in unusable]
    else:
        lines.append("- 无：本次扫描全部目标带均为 "
                     f"{CLASS_SINGLE}，子空间分析未触发。")
    lines += ["", "## 8. 说明", "",
              "- `Delta_spin` 是自旋相关谱劈裂，不是微观 SOC 强度；"
              "single_band_valid 消失时不得再按「VBM/CBM 单带」叙述。",
              "- `<σ>/2 = 0.5·Tr(Pσ)` 只依赖子空间投影 P，"
              "在简并块内做基旋转不变，因此可用于简并体系。",
              "- `reliable=False` 只表示「单带标签不可判定」，"
              "既不表示 solver 差，也不表示匹配差（见第 3 节）。",
              "- 所有 token 沿用仓库定义：PASS / WARN / NEEDS_INPUT / "
              "NOT_VALIDATED / NOT_APPLICABLE；WARN 不等于 PASS。",
              ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path
