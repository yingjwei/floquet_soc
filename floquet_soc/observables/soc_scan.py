# -*- coding: utf-8 -*-
"""Standard Floquet-SOC scan: alpha_R(gamma), Delta_spin(gamma), PST(gamma).

Definitions (kept explicit to avoid over-claiming):

* ``alpha_R``: effective valence-doublet slope along Gamma->K, fitted from
  period-averaged mean energies (same as ``floquet_points --rashba``).
* ``Delta_spin``: spin-related splitting of the valence pair and conduction
  pair at K/K', i.e. |Ebar_upper - Ebar_lower|, and its change w.r.t. static.
  It is *not* a microscopic SOC strength.
* ``PST``: collinearity matrix of unit spins over a small k region for the
  VBM band; largest eigenvalue (collinearity), principal axis, mean
  polarization, and axis rotation w.r.t. the static texture.

All three are computed for the same (gamma, polarization) grid and written to
one JSON/CSV plus figures, so the scan is directly comparable across materials.

Semantic layer (material with < 5 meV target gaps)
--------------------------------------------------
A single-band label (VBM/CBM/...) is only meaningful while the static gap to the
neighbouring band exceeds ``floquet_match_tol`` (5 meV, PHASE_B_ACCEPTANCE §3).
``semantic_precision`` classifies every gap-edge target (single_band_valid /
symmetry_forced_exact / symmetry_forced_residual / near_degenerate_subspace /
insufficient_evidence) and ``subspace_detail`` replaces the invalid single-band
statement with gauge-invariant subspace quantities.  The implementation lives in
the private ``_semantic_scan`` module (module-size rule) and is re-exported here,
because this is where ``run_scan``/``save`` and the CLI use it;
``run_scan(..., semantic=True)`` stores both under ``res['semantic']`` and
``save`` additionally writes a human-readable ``soc_scan_semantic.md``.

This layer is the *replacement* for deleting the affected results in
``outputs/``: the numbers stay where they are, and the report says which of the
conclusions drawn from them are not usable and why.  No file under ``outputs/``
is ever removed or moved by this module.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

from ..solvers.evolution import floquet_modes
from ..observables.spin_plot import plane_kpts
from ..observables.pst import pst_collinearity, axis_angle
from .floquet_points import (resolve_points, run_points, make_drive,
                             rashba_effective)
from .floquet_spin import floquet_spin_observables
from ._decomp_utils import _worst, to_plain
from ._semantic_report import write_semantic_report  # noqa: F401 (re-export)
from ._semantic_scan import (  # noqa: F401  (public API re-export)
    AVAILABILITY_ZH, CLASSES, CLASS_SINGLE, SEMANTIC_CRITERION, SEMANTIC_GAP_TOL,
    SEMANTIC_SOURCE, SEMANTIC_TRIM_TOL, SEMANTIC_WMAIN_MIN, SUBSPACE_CRITERION,
    _cfg_inversion, _cfg_time_reversal, semantic_precision, subspace_detail)


def _edge_gap(E, lo, hi):
    """E[hi] - E[lo], NaN when the indices fall outside the model."""
    if not (0 <= lo < len(E) and 0 <= hi < len(E)):
        return float("nan")
    return float(E[hi] - E[lo])


def _static_edges(model, k, ne):
    E, U = np.linalg.eigh(model.Hk(k))
    return E, U


def _pst_region(model, spin_at, cfg, ne, hw, gamma, pol, n=7, kmax=0.35,
                n_step=150, m_sp=16):
    kpts = plane_kpts(cfg.get("kplane"), n, kmax)
    band = int(ne) - 1
    S = np.empty((len(kpts), 3))
    for i, k in enumerate(kpts):
        E, U = np.linalg.eigh(model.Hk(k))
        ops = np.asarray(spin_at(k))
        if gamma == 0:
            u = U[:, band]
            S[i] = np.real([u.conj() @ ops[c] @ u for c in range(3)])
        else:
            obs = floquet_spin_observables(
                model, make_drive(hw, gamma, pol, getattr(model, "a_ref", 1.0)),
                k, ops, n_step=n_step, m_sp=m_sp)
            j = int(np.argmax(np.abs(U[:, band].conj() @ obs["evec"])))
            S[i] = obs["S_bar"][j]
    pst = pst_collinearity(S)
    return dict(collinearity=float(pst["eigenvalues"][0]),
                axis=np.asarray(pst["pst_axis"]).tolist(),
                mean_polarization=float(pst["mean_polarization"]),
                n_states=int(pst["n_states"]),
                max_polarization=float(np.linalg.norm(S, axis=1).max()))


# ------------------------------------------------------- 3) scan assembly
def build_semantic_block(model, spin_at, cfg, pts, hw, fl, n_step, m_sp):
    """Build ``res['semantic']``: per-case classes + subspace details."""
    ne = int(cfg.get("num_electrons"))
    groups = (("valence_pair", (ne - 2, ne - 1)),
              ("conduction_pair", (ne, ne + 1)))
    trs = _cfg_time_reversal(cfg)
    inv = _cfg_inversion(cfg)
    points = {}
    merged = {}
    for lab, k in pts:
        cases = {}
        for key, case in fl["points"][lab]["cases"].items():
            targets = case["targets"]
            for nm, entry in targets.items():
                merged[f"{lab}|{key}|{nm}"] = entry
            det = {}
            for gname, g in groups:
                gg = [b for b in g if 0 <= b < int(model.nw)]
                if len(gg) < 2:
                    det[gname] = dict(
                        status="NOT_APPLICABLE", group=gg,
                        reason=(f"model has {model.nw} bands; {gname} needs 2 "
                                f"of them"))
                    continue
                det[gname] = subspace_detail(
                    model, spin_at, cfg, k, hw, case["gamma"], case["pol"],
                    gg, n_step=n_step, m_sp=m_sp, time_reversal=trs,
                    inversion=inv)
            prec = semantic_precision(targets, k=k, cfg=cfg,
                                      time_reversal=trs, inversion=inv,
                                      has_spin=spin_at is not None)
            cases[key] = dict(gamma=float(case["gamma"]), pol=case["pol"],
                              precision=prec, subspaces=det)
        points[lab] = cases
    overall = semantic_precision(merged, k=None, cfg=cfg,
                                 time_reversal=trs, inversion=inv,
                                 has_spin=spin_at is not None)
    dimensions = _dimension_summary(points, overall)
    return to_plain(dict(
        overall=overall, points=points, dimensions=dimensions,
        unusable=_unusable_conclusions(points),
        groups={name: list(g) for name, g in groups},
        tol_ev=SEMANTIC_GAP_TOL, tol_meV=SEMANTIC_GAP_TOL * 1e3,
        trim_tol_ev=SEMANTIC_TRIM_TOL, time_reversal=trs, inversion=inv,
        criterion=SEMANTIC_CRITERION, criterion_source=SEMANTIC_SOURCE,
        subspace_criterion=SUBSPACE_CRITERION, classes=list(CLASSES),
        availability_legend=AVAILABILITY_ZH))


def _dimension_summary(points, overall):
    """Aggregate the three independent dimensions over the whole scan."""
    sub_status, sub_rows = [], []
    for lab, cases in points.items():
        for key, case in cases.items():
            for gname, det in (case.get("subspaces") or {}).items():
                sub_status.append(det.get("status"))
                sub_rows.append(f"{lab}/{key}/{gname}: {det.get('status')}")
    forced = [r for r in sub_rows if r]
    sub = dict(status=_worst(sub_status),
               criterion=SUBSPACE_CRITERION,
               rows=sub_rows,
               n_symmetry_forced=sum(
                   1 for lab, cases in points.items()
                   for key, case in cases.items()
                   for det in (case.get("subspaces") or {}).values()
                   if det.get("symmetry_forced_degeneracy")))
    return dict(
        token_policy=("each dimension carries its own status; the label class "
                      "of a target is never derived from overlap/w_main and "
                      "never from the subspace status"),
        matching_quality=(overall.get("dimensions") or {}).get(
            "matching_quality"),
        label_determinacy=(overall.get("dimensions") or {}).get(
            "label_determinacy"),
        subspace_validity=sub,
        symmetry_forced_subspaces=len(forced))


def _unusable_conclusions(points):
    """Human-readable list of statements this scan may not make."""
    rows = []
    zh = AVAILABILITY_ZH
    for lab, cases in points.items():
        for key, case in cases.items():
            prec = case.get("precision") or {}
            for e in prec.get("entries") or []:
                if e.get("classification") == CLASS_SINGLE:
                    continue
                why = "; ".join(e.get("reasons") or []) or e.get("classification")
                rows.append(
                    f"point {lab} / {key}: 目标带 {e.get('name')} 判为 "
                    f"{e.get('classification')}（引用级别："
                    f"{zh.get(e.get('availability'), e.get('availability'))}）"
                    f" —— {why}")
            for gname, det in (case.get("subspaces") or {}).items():
                st = det.get("status")
                if st in ("NOT_VALIDATED", "NOT_APPLICABLE"):
                    rows.append(f"point {lab} / {key} / {gname}: {st} - "
                                f"{det.get('reason')}")
                elif st == "WARN":
                    rows.append(f"point {lab} / {key} / {gname}: WARN - "
                                f"{det.get('reason')}")
    return rows


def run_scan(model, spin_at, cfg, hw, gammas, pols, points=None,
             n_step=150, m_sp=16, pst_n=7, pst_kmax=0.35, semantic=False):
    ne = cfg.get("num_electrons")
    if not ne:
        raise ValueError("soc_scan needs num_electrons")
    pts = resolve_points(cfg, points or "K,Kp,Gamma")
    # static K/K' splittings
    static = {}
    for lab, k in pts:
        E, U = _static_edges(model, k, ne)
        static[lab] = dict(
            k=np.asarray(k).tolist(),
            val=_edge_gap(E, int(ne) - 2, int(ne) - 1),
            cond=_edge_gap(E, int(ne), int(ne) + 1),
            E=E.tolist(), U=None)
    # Floquet targets at the same points
    fl = run_points(model, spin_at, cfg, pts, hw, gammas, pols,
                    n_step=n_step, m_sp=m_sp)
    # Delta_spin is defined on the gap-edge quadruple.  Small models (fewer
    # than 4 bands) may only provide part of it: report NaN there instead of
    # raising KeyError on a hard-coded name.
    def _split(t, hi, lo):
        if hi not in t or lo not in t:
            return float("nan")
        return abs(t[hi]["Ebar"] - t[lo]["Ebar"])

    rows_delta = []
    for lab in fl["points"]:
        for key, case in fl["points"][lab]["cases"].items():
            t = case["targets"]
            valF = _split(t, "VBM", "VBM-1")
            condF = _split(t, "CBM+1", "CBM")
            rows_delta.append(dict(
                point=lab, gamma=case["gamma"], pol=case["pol"],
                val_static=static[lab]["val"], val_F=valF,
                delta_val=valF - static[lab]["val"],
                cond_static=static[lab]["cond"], cond_F=condF,
                delta_cond=condF - static[lab]["cond"]))
    # alpha_R(gamma) from the Gamma->K effective doublet slope
    kp = [k for l, k in pts if l == "K"]
    direction = kp[0] if kp else np.array([1 / 3, 1 / 3, 0.0])
    alpha = {}
    for pol in pols:
        alpha[pol] = rashba_effective(
            model, spin_at, cfg, hw, gammas, direction_frac=direction,
            n_step=n_step, m_sp=m_sp, pol=pol)
    # PST baseline and driven
    base = _pst_region(model, spin_at, cfg, ne, hw, 0.0, "circ+",
                       n=pst_n, kmax=pst_kmax, n_step=n_step, m_sp=m_sp)
    pst_rows = [dict(region="VBM", gamma=0.0, pol="static",
                     collinearity=base["collinearity"],
                     axis=base["axis"],
                     mean_polarization=base["mean_polarization"],
                     n_states=base["n_states"],
                     axis_rotation_deg=0.0)]
    for gamma in gammas:
        if gamma == 0:
            continue
        for pol in pols:
            p = _pst_region(model, spin_at, cfg, ne, hw, gamma, pol,
                            n=pst_n, kmax=pst_kmax, n_step=n_step,
                            m_sp=m_sp)
            pst_rows.append(dict(
                region="VBM", gamma=float(gamma), pol=pol,
                collinearity=p["collinearity"], axis=p["axis"],
                mean_polarization=p["mean_polarization"],
                n_states=p["n_states"],
                axis_rotation_deg=float(axis_angle(
                    np.asarray(base["axis"]), np.asarray(p["axis"])))))
    res = dict(hw=float(hw), gammas=[float(g) for g in gammas],
               pols=list(pols), points=[l for l, _ in pts],
               static=static, alpha=alpha,
               delta_spin=rows_delta, pst=pst_rows)
    if semantic:
        # Opt-in only: the default run_scan output keeps exactly the keys it
        # always had.  The semantic layer *replaces* the "delete the outputs/"
        # reaction to sub-5 meV materials: nothing on disk is touched, the
        # report just states which single-band conclusions are invalid.
        res["semantic"] = build_semantic_block(model, spin_at, cfg, pts, hw,
                                               fl, n_step, m_sp)
    return res


def save(res, outdir):
    os.makedirs(outdir, exist_ok=True)
    jp = os.path.join(outdir, "soc_scan.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False,
                  default=lambda o: o.tolist() if hasattr(o, "tolist")
                  else str(o))
    cp = os.path.join(outdir, "soc_scan.csv")
    with open(cp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "point/region", "gamma", "pol", "value1",
                    "value2", "value3"])
        for pol, rows in res["alpha"].items():
            for g, row in rows.items():
                w.writerow(["alpha_R", "Gamma-K", g, pol,
                            row["alpha_eff_ev_a"], row["r2"],
                            row["min_overlap"]])
        for r in res["delta_spin"]:
            w.writerow(["Delta_spin", r["point"], r["gamma"], r["pol"],
                        r["val_F"], r["delta_val"], r["cond_F"]])
        for r in res["pst"]:
            w.writerow(["PST", r["region"], r["gamma"], r["pol"],
                        r["collinearity"], r["axis_rotation_deg"],
                        r["mean_polarization"]])
    make_figures(res, outdir)
    out = dict(json=jp, csv=cp,
               figure=os.path.join(outdir, "soc_scan.png"))
    if res.get("semantic"):
        out["semantic_md"] = write_semantic_report(res, outdir)
    return out


def _legend_if_any(ax, **kw):
    """``ax.legend`` that stays silent when nothing was labelled.

    A scan with an empty ``alpha``/``delta_spin``/``pols`` block (e.g. a
    material with no K point in its kpath) draws an empty panel; matplotlib
    then emits "No artists with labels found to put in legend", which showed up
    in the test output.  Skipping the call keeps a clean log without changing
    any figure that does have labels.
    """
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(frameon=False, **kw)


def make_figures(res, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .. import plot_style as ps
    ps.enforce_style()
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9),
                             constrained_layout=True)
    # alpha_R
    ax = axes[0]
    for pol, rows in res["alpha"].items():
        g = [float(k) for k in rows]
        a = [rows[k]["alpha_eff_ev_a"] * 1000 for k in rows]
        ax.plot(g, a, "o-", label=pol)
    ax.set_xlabel("gamma")
    ax.set_ylabel("alpha_eff (meV A)")
    _legend_if_any(ax, fontsize=7)
    # Delta_spin: K and K' valence pair, one line style per polarization
    ax = axes[1]
    styles = ["-", "--", ":", "-."]
    for ip, pol in enumerate(res["pols"]):
        for pt in ("K", "K′"):
            rows = [r for r in res["delta_spin"]
                    if r["point"] == pt and r["pol"] == pol]
            if not rows:
                continue
            rows = sorted(rows, key=lambda r: r["gamma"])
            g = [r["gamma"] for r in rows]
            dv = [r["delta_val"] * 1000 for r in rows]
            ax.plot(g, dv, marker="o", ls=styles[ip % len(styles)], lw=0.9,
                    ms=2.5, label=f"{pt} {pol}")
    ax.set_xlabel("gamma")
    ax.set_ylabel("delta Delta_spin (meV)")
    _legend_if_any(ax, fontsize=5)
    # PST: include the static baseline at gamma=0
    ax = axes[2]
    base = next((r for r in res["pst"] if r["pol"] == "static"), None)
    for pol in res["pols"]:
        rows = [r for r in res["pst"] if r["pol"] == pol]
        if not rows:
            continue
        rows = sorted(rows, key=lambda r: r["gamma"])
        g = [r["gamma"] for r in rows]
        c = [r["collinearity"] for r in rows]
        if base is not None:
            g = [0.0] + g
            c = [base["collinearity"]] + c
        ax.plot(g, c, "o-", ms=2.5, label=pol)
    ax.set_xlabel("gamma")
    ax.set_ylabel("PST collinearity")
    if base is not None:
        vals = [base["collinearity"]] + [r["collinearity"] for r in res["pst"]
                                         if r["pol"] != "static"]
        lo, hi = min(vals), max(vals)
        pad = max(1e-4, 0.1 * (hi - lo))
        ax.set_ylim(lo - pad, hi + pad)
    _legend_if_any(ax, fontsize=7)
    ps.save_figure(fig, os.path.join(outdir, "soc_scan.png"))
