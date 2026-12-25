#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reproduce (and diagnose) the BiSb figures of Yang et al., PRB 109, 125101.

Paper reference values (extracted from the published text):
  * static PBE direct gap at Gamma: 0.37 eV (trivial insulator);
  * pump photon energy hbar*omega = 8 eV;
  * vector potential A(t) = A_F (cos wt, eta sin wt, 0) with eta = +1
    left-handed and eta = -1 right-handed, e = hbar = 1, A_F in 1/Angstrom;
  * gap closes at A_F ~ 0.5 1/Angstrom (~2e14 W/cm^2 peak intensity);
  * above threshold Chern number +1 (right-handed) / -1 (left-handed).

Handedness convention of this package (do not confuse):
  Drive.A(t) = A0 (cos wt, cos(wt + sign*pi/2), 0) = A0 (cos wt, -sign sin wt)
  so  paper right-handed (eta = -1)  <->  Drive(sign = +1),
      paper left-handed  (eta = +1)  <->  Drive(sign = -1).
An earlier version of this script mapped the labels the other way round.

The script computes:
  * static band structure and band-edge gap;
  * van Vleck effective Hamiltonian H_F(k) on the paper k-path and on a
    full 2D BZ mesh (min direct gap with k location, Chern number);
  * a continuous-in-(A_F, k) search for gap closings (critical A_F values);
  * an explicit comparison table: match / differs per quantity, with the
    numerical discrepancy stated.  There is no blanket "PASS" flag.

Usage:
  python tools/reproduce_prb109_125101.py --config configs/bisb_prb109.json
      --outdir outputs/BiSb/paper_repro_2026-12-24
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import minimize

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from floquet_soc.core.model_factory import build_model, load_config
from floquet_soc.drives.peierls import Drive
from floquet_soc.mnosp.van_vleck import cached_van_vleck_hamiltonian
from floquet_soc.observables.topology import chern_plaq, mesh2d
from floquet_soc.workflows.dressed_export import load_plot_style

REFERENCE = {
    "citation": "Mengtong Yang, Xiaoyan Miao, Si Li, Jian Zhou, Chunmei Zhang, "
                "Driving and detecting topological phase transition in "
                "noncentrosymmetric systems via an all-optical approach, "
                "Phys. Rev. B 109, 125101 (2024)",
    "doi": "10.1103/PhysRevB.109.125101",
    "material": "BiSb monolayer",
    "method": "DFT (PBE) + Wannier90 + Floquet van Vleck effective Hamiltonian",
    "quantities": {
        "static_direct_gap_ev": 0.37,
        "photon_energy_ev": 8.0,
        "af_min_inv_ang": 0.0,
        "af_max_inv_ang": 0.6,
        "af_critical_inv_ang": 0.5,
        "af_post_threshold_inv_ang": 0.6,
        "chern_post_threshold_right_hand": 1.0,
        "chern_post_threshold_left_hand": -1.0,
        "critical_peak_intensity_w_cm2": 2.0e14,
    },
    "handedness": "paper A(t)=A_F(cos wt, eta sin wt), eta=+1 left / -1 right; "
                  "package Drive(sign=+1) is paper right-handed",
    "notes": [
        "Values transcribed from the PDF text of PRB 109, 125101 (2024); "
        "no curve digitization was performed.",
        "Paper defines A_F as the vector-potential amplitude with e=hbar=1, "
        "identical to Drive.amplitude; E_peak = 10 * hw[eV] * q0[A^-1] V/nm.",
    ],
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:                                     # noqa: BLE001
        return None


def _kpath(nodes, n_per):
    pts = np.asarray([p[1] for p in nodes], float)
    labels = [p[0] for p in nodes]
    kpts = []
    for a, b in zip(pts[:-1], pts[1:]):
        kpts.extend(a + t * (b - a)
                    for t in np.linspace(0, 1, n_per, endpoint=False))
    kpts.append(pts[-1].copy())
    kpts = np.asarray(kpts, float)
    knots = np.cumsum([0.0] + [float(np.linalg.norm(b - a))
                               for a, b in zip(pts[:-1], pts[1:])])
    return kpts, labels, knots


def _kdist(kpts, lat):
    B = 2 * np.pi * np.linalg.inv(np.asarray(lat, float)).T
    d = np.linalg.norm(np.diff(kpts @ B, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def _chern_mesh(Hfn, fill, nk):
    kpts = mesh2d((nk, nk))
    states = [[None] * nk for _ in range(nk)]
    min_direct, kmin = 1e9, kpts[0]
    for ik, k in enumerate(kpts):
        ev, vec = np.linalg.eigh(Hfn(k))
        iy, ix = divmod(ik, nk)
        states[iy][ix] = vec[:, :fill].T
        g = float(ev[fill] - ev[fill - 1])
        if g < min_direct:
            min_direct, kmin = g, k
    return float(chern_plaq(states)), min_direct, [float(v) for v in kmin]


def _refine_min_gap(Hfn, fill, k0):
    """Continuous minimisation of the direct gap in k (fractional coords)."""
    def f(x):
        ev = np.linalg.eigvalsh(Hfn(np.array([x[0], x[1], 0.0])))
        return float(ev[fill] - ev[fill - 1])
    best = minimize(f, np.asarray(k0[:2], float), method="Nelder-Mead",
                    options=dict(xatol=1e-5, fatol=1e-8, maxiter=300))
    k = np.array([best.x[0], best.x[1], 0.0])
    return float(best.fun), [float(v) for v in k]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bisb_prb109.json")
    ap.add_argument("--outdir", default="outputs/BiSb/paper_repro_2026-12-24")
    ap.add_argument("--nk", type=int, default=21)
    ap.add_argument("--nk-list", default="15,21,31")
    ap.add_argument("--nq", type=int, default=2)
    ap.add_argument("--critical-nk", type=int, default=16)
    ap.add_argument("--critical-af", default="0.40:0.65:0.01")
    ap.add_argument("--style-dir", default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    outdir = os.path.abspath(args.outdir)
    if os.path.isdir(outdir) and os.listdir(outdir):
        raise SystemExit(f"refusing to overwrite non-empty {outdir}")
    os.makedirs(outdir, exist_ok=True)

    cfg = load_config(os.path.abspath(args.config))
    model = build_model(cfg)
    ps, ps_reason = load_plot_style(args.style_dir, cfg)
    if ps is None:
        raise SystemExit(f"plot_style baseline not available: {ps_reason}")
    nocc = int(cfg["num_electrons"])
    ef = float(cfg.get("fermi_ev", 0.0))
    hw = float(cfg["drive"]["hw"])
    nq = int(args.nq)
    nstep = int(cfg["numerics"]["n_step"])

    def drive(af, sign):
        return Drive(hw=hw, gamma=0.0, a_ref=1.0, amplitude=af,
                     polarization="circular", sign=sign)

    # ---------------------------------------------------------- static bands
    kpts, labels, knots = _kpath(cfg["kpath"], int(cfg["nk_seg"]))
    x = _kdist(kpts, model.lattice)
    ev_static = np.array([model.static_bands(kpts[i:i + 1])[0]
                          for i in range(len(kpts))])
    gap_static_k = ev_static[:, nocc] - ev_static[:, nocc - 1]
    static_gap = float(gap_static_k.min())
    k_static_gap = [float(v) for v in kpts[int(np.argmin(gap_static_k))]]
    gamma_idx = int(np.argmin(np.linalg.norm(kpts, axis=1)))
    gap_gamma = float(gap_static_k[gamma_idx])

    def _plot_bands(path, bands, title):
        ps.apply_style()
        tok = ps.tokens()
        fig, ax = ps.plt.subplots(figsize=(tok["fig_w"], tok["fig_h"]))
        for ib in range(bands.shape[1]):
            ax.plot(x, bands[:, ib] - ef,
                    color=tok.get("band_color", "black"),
                    lw=tok.get("band_lw", 0.8),
                    alpha=tok.get("band_alpha", 0.9))
        ax.axhline(0.0, ls="--", lw=0.8, color=tok.get("ef_color", "C0"))
        for kk in knots[1:-1]:
            ax.axvline(kk, color=tok.get("ksplit_color", "black"),
                       lw=0.7, ls=":")
        ax.set_xticks(knots)
        ax.set_xticklabels([r"$\Gamma$" if s == "G" else s for s in labels])
        ax.set_xlim(x[0], x[-1])
        ax.set_ylabel("E - E_F (eV)")
        ax.set_title(title)
        ps.save_png(fig, path)
        ps.plt.close(fig)

    _plot_bands(os.path.join(outdir, "bands_static.png"), ev_static,
                f"static bands, gap at Gamma = {gap_gamma:.3f} eV")

    # ------------------------------------------- k-path gap scan (paper Fig3)
    af_list = [0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6]
    scan_rows = []
    for af in af_list:
        for hand, sign in (("right", +1), ("left", -1)):
            dr = drive(af, sign)
            Hfn = cached_van_vleck_hamiltonian(model, dr, nq=nq,
                                               n_step=nstep)
            ev = np.array([np.linalg.eigvalsh(Hfn(k)) for k in kpts])
            gap_k = ev[:, nocc] - ev[:, nocc - 1]
            imin = int(np.argmin(gap_k))
            scan_rows.append(dict(
                hand=hand, paper_eta=(-1 if sign == +1 else +1), sign=sign,
                AF=af, hw=hw, nq=nq, e_peak_v_per_nm=dr.e_peak,
                kpath_min_direct_gap_ev=float(gap_k[imin]),
                k_at_min=[float(v) for v in kpts[imin]],
                gap_at_Gamma_ev=float(gap_k[gamma_idx])))
    with open(os.path.join(outdir, "gap_scan.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(scan_rows[0].keys()))
        w.writeheader()
        w.writerows(scan_rows)

    # band plots for the paper's Fig. 3 A_F values (right-handed = sign +1)
    for af in (0.3, 0.5, 0.6):
        dr = drive(af, +1)
        Hfn = cached_van_vleck_hamiltonian(model, dr, nq=nq, n_step=nstep)
        ev = np.array([np.linalg.eigvalsh(Hfn(k)) for k in kpts])
        _plot_bands(os.path.join(outdir, f"bands_floquet_AF{af:.1f}.png"),
                    ev, f"right-handed, A_F = {af:.1f} 1/Ang, hw = {hw:.0f} eV")

    # ------------------- full-BZ gap scan + continuous refinement in (A_F, k)
    lo, hi, st = [float(v) for v in args.critical_af.split(":")]
    af_grid = [round(lo + i * st, 6)
               for i in range(int(round((hi - lo) / st)) + 1)]
    full_rows = []
    for af in af_grid:
        for hand, sign in (("right", +1), ("left", -1)):
            dr = drive(af, sign)
            Hfn = cached_van_vleck_hamiltonian(model, dr, nq=nq,
                                               n_step=nstep)
            C, gmesh, kmesh = _chern_mesh(Hfn, nocc, args.critical_nk)
            gref, kref = _refine_min_gap(Hfn, nocc, kmesh)
            full_rows.append(dict(AF=af, hand=hand, sign=sign,
                                  e_peak_v_per_nm=dr.e_peak,
                                  chern=C, mesh_min_gap_ev=gmesh,
                                  refined_min_gap_ev=gref,
                                  k_mesh=kmesh, k_refined=kref))
    with open(os.path.join(outdir, "full_bz_scan.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(full_rows[0].keys()))
        w.writeheader()
        w.writerows(full_rows)

    # critical A_F: local minima of the refined full-BZ gap below 20 meV,
    # refined continuously in (A_F, kx, ky)
    critical = []
    for hand, sign in (("right", +1), ("left", -1)):
        rr = [r for r in full_rows if r["hand"] == hand]
        for i in range(1, len(rr) - 1):
            g, gp, gn = (rr[i]["refined_min_gap_ev"],
                         rr[i - 1]["refined_min_gap_ev"],
                         rr[i + 1]["refined_min_gap_ev"])
            if g <= gp and g <= gn and g < 0.02:
                af0 = rr[i]["AF"]
                k0 = rr[i]["k_refined"]

                def obj(z):
                    af, kx, ky = z
                    dr = drive(float(af), sign)
                    H = cached_van_vleck_hamiltonian(model, dr, nq=nq,
                                                     n_step=nstep)
                    ev = np.linalg.eigvalsh(H(np.array([kx, ky, 0.0])))
                    return float(ev[nocc] - ev[nocc - 1])

                res = minimize(obj, [af0, k0[0], k0[1]], method="Nelder-Mead",
                               options=dict(xatol=1e-4, fatol=1e-7,
                                            maxiter=120))
                critical.append(dict(
                    hand=hand, AF=float(res.x[0]),
                    gap_ev=float(res.fun),
                    k=[float(res.x[1]), float(res.x[2]), 0.0],
                    kfold=[float(res.x[1] % 1.0), float(res.x[2] % 1.0),
                           0.0],
                    e_peak_v_per_nm=float(10 * hw * res.x[0]),
                    from_grid_af=af0))

    # Chern numbers at A_F=0.6 and 0.5, convergence in nk and nq
    chern_res, nq_res = {}, {}
    for af0 in (0.5, 0.6):
        key = f"{af0:.1f}"
        chern_res[key] = {}
        for hand, sign in (("right", +1), ("left", -1)):
            dr = drive(af0, sign)
            Hfn = cached_van_vleck_hamiltonian(model, dr, nq=nq,
                                               n_step=nstep)
            chern_res[key][hand] = {}
            for nk in [int(v) for v in args.nk_list.split(",")]:
                C, mdir, km = _chern_mesh(Hfn, nocc, nk)
                chern_res[key][hand][str(nk)] = dict(
                    chern=C, mesh_min_direct_gap_ev=mdir, k_at_min=km)
    for hand, sign in (("right", +1), ("left", -1)):
        dr = drive(0.6, sign)
        nq_res[hand] = {}
        for q in sorted({1, nq, 3}):
            Hfn = cached_van_vleck_hamiltonian(model, dr, nq=q,
                                               n_step=nstep)
            C, mdir, _ = _chern_mesh(Hfn, nocc, args.nk)
            nq_res[hand][str(q)] = dict(chern=C, mesh_min_direct_gap_ev=mdir)

    # ------------------------------------------------------------- figures
    ps.apply_style()
    tok = ps.tokens()
    fig, ax = ps.plt.subplots(figsize=(tok["fig_w"], tok["fig_h"]))
    for hand, color in (("right", "C0"), ("left", "C3")):
        rr = [r for r in scan_rows if r["hand"] == hand]
        ax.plot([r["AF"] for r in rr],
                [r["kpath_min_direct_gap_ev"] for r in rr],
                "-o", ms=3, color=color, label=hand)
    ax.axvline(0.5, ls="--", lw=0.8, color="0.4")
    ax.axhline(0.0, ls=":", lw=0.8, color="0.4")
    ax.set_xlabel(r"$A_F$ (1/$\AA$)")
    ax.set_ylabel("min direct gap on k-path (eV)")
    ax.legend(frameon=False)
    ps.save_png(fig, os.path.join(outdir, "gap_vs_AF.png"))
    ps.plt.close(fig)

    # ------------------------------------------------ manifest / diff tables
    root = cfg["_root"]
    files = {}
    for k, v in (cfg.get("files") or {}).items():
        if not isinstance(v, str):
            continue
        p = v if os.path.isabs(v) else os.path.join(root, v)
        if os.path.exists(p):
            files[k] = dict(path=p, bytes=os.path.getsize(p),
                            sha256=_sha256(p))
    manifest = dict(
        run_id=os.path.basename(outdir),
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        reference=REFERENCE,
        dataset=dict(root=root, files=files,
                     wsvec_use_ws_distance=bool(
                         (cfg.get("files") or {}).get(
                             "wsvec_use_ws_distance", False))),
        drive=dict(hw=hw, nq=nq, n_step=nstep,
                   amplitude_definition="A_F = Drive.amplitude in 1/Angstrom "
                                        "(e = hbar = 1)"),
        numerics=dict(chern=chern_res, nq_convergence=nq_res,
                      nk_list=args.nk_list,
                      critical_nk=args.critical_nk,
                      critical_af_grid=args.critical_af),
        static=dict(direct_gap_gamma_ev=gap_gamma,
                    direct_gap_path_min_ev=static_gap,
                    k_at_path_min=k_static_gap),
        critical_points=critical,
        environment=dict(python=platform.python_version(),
                         numpy=np.__version__, platform=platform.platform(),
                         git_commit=_git_commit()),
    )
    with open(os.path.join(outdir, "reference_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    C6r = chern_res["0.6"]["right"][str(args.nk)]["chern"]
    C6l = chern_res["0.6"]["left"][str(args.nk)]["chern"]
    C5r = chern_res["0.5"]["right"][str(args.nk)]["chern"]
    C5l = chern_res["0.5"]["left"][str(args.nk)]["chern"]
    crit_r = [round(c["AF"], 3) for c in critical if c["hand"] == "right"]
    crit_l = [round(c["AF"], 3) for c in critical if c["hand"] == "left"]
    diff_rows = [
        ("static direct gap at Gamma (eV)", 0.37, gap_gamma,
         "match" if abs(gap_gamma - 0.37) < 0.05 else "differs"),
        ("gap-closure A_F, right-handed (1/Ang)", 0.5, crit_r,
         "match" if any(abs(a - 0.5) < 0.02 for a in crit_r)
         else f"differs: closures at {crit_r}"),
        ("gap-closure A_F, left-handed (1/Ang)", 0.5, crit_l,
         "match" if any(abs(a - 0.5) < 0.02 for a in crit_l)
         else f"differs: closures at {crit_l}"),
        ("Chern at A_F=0.6, right-handed", 1.0, C6r,
         "match" if abs(C6r - 1.0) < 0.1 else f"differs: C={C6r:+.0f}"),
        ("Chern at A_F=0.6, left-handed", -1.0, C6l,
         "match" if abs(C6l + 1.0) < 0.1 else f"differs: C={C6l:+.0f}"),
        ("Chern at A_F=0.5, right-handed", None, C5r, "not stated"),
        ("Chern at A_F=0.5, left-handed", None, C5l, "not stated"),
    ]
    with open(os.path.join(outdir, "reference_diff.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "paper_value", "computed_value",
                    "status"])
        for row in diff_rows:
            w.writerow(row)

    result = dict(
        outdir=outdir,
        status="COMPLETED",
        static_gap_gamma_ev=gap_gamma,
        static_gap_path_min_ev=static_gap,
        chern=chern_res,
        nq_convergence=nq_res,
        critical_points=critical,
        full_bz_scan=full_rows,
        gap_scan=scan_rows,
        comparison=diff_rows,
        elapsed_s=round(time.time() - t0, 2),
    )
    with open(os.path.join(outdir, "reproduction.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: result[k] for k in
                      ("outdir", "status", "static_gap_gamma_ev",
                       "critical_points", "comparison", "elapsed_s")},
                     indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
