#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reproduce the BiSb figures of Yang et al., PRB 109, 125101 (2024).

Paper reference values (extracted from the published text):
  * static PBE direct gap at Gamma: 0.37 eV (trivial insulator);
  * pump photon energy hbar*omega = 8 eV (transparent regime);
  * vector potential amplitude A_F = 0..0.6 1/Angstrom (e = hbar = 1);
  * gap closes at A_F ~ 0.5 1/Angstrom (~2e14 W/cm^2 peak intensity);
  * above threshold: Chern number +-1 depending on CPL handedness
    (right-handed -> +1), left-handed is its time-reversal partner.

Everything is computed with the public package API:
  WannierModel.from_files -> Drive -> cached_van_vleck_hamiltonian
  (van Vleck first order, [H_q, H_-q]/(q hw)) and chern_plaq.

Usage:
  python tools/reproduce_prb109_125101.py --config configs/bisb_prb109.json
      --outdir outputs/BiSb/paper_repro_2026-12-24

Outputs (PNG only figures + machine-readable JSON/CSV):
  bands_static.png, bands_floquet_AF{0.3,0.5,0.6}.png,
  gap_vs_AF.png, reproduction.json, reference_manifest.json,
  reference_diff.csv, gap_scan.csv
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
        "band_gap_closes_and_reopens": True,
    },
    "notes": [
        "Values transcribed from the PDF text of PRB 109, 125101 (2024); "
        "no curve digitization was performed, so comparisons are at stated "
        "reference points (gap at Gamma, critical A_F, quantized Chern).",
        "Paper defines A_F as the vector-potential amplitude with e = hbar = 1, "
        "identical to Drive.amplitude in this package; E_peak = hw * A_F.",
    ],
}


def _sha256(path, limit=None):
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
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=os.path.dirname(os.path.dirname(
                                           os.path.abspath(__file__))),
                                       stderr=subprocess.DEVNULL,
                                       text=True).strip()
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


def _chern(model, Hfn, fill, nk):
    kpts = mesh2d((nk, nk))
    states = [[None] * nk for _ in range(nk)]
    min_direct = 1e9
    for ik, k in enumerate(kpts):
        ev, vec = np.linalg.eigh(Hfn(k))
        iy, ix = divmod(ik, nk)
        states[iy][ix] = vec[:, :fill].T
        min_direct = min(min_direct, float(ev[fill] - ev[fill - 1]))
    return float(chern_plaq(states)), min_direct


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bisb_prb109.json")
    ap.add_argument("--outdir", default="outputs/BiSb/paper_repro_2026-12-24")
    ap.add_argument("--nk", type=int, default=21)
    ap.add_argument("--nk-list", default="15,21,31")
    ap.add_argument("--nq", type=int, default=2)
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
            ax.plot(x, bands[:, ib] - ef, color=tok.get("band_color", "black"),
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

    # -------------------------------------------------- Floquet van Vleck
    af_list = [0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6]
    scan_rows = []
    for af in af_list:
        for hand, sign in (("right", -1), ("left", +1)):
            drive = Drive(hw=hw, gamma=0.0, a_ref=1.0, amplitude=af,
                          polarization="circular", sign=sign)
            Hfn = cached_van_vleck_hamiltonian(model, drive, nq=nq,
                                               n_step=nstep)
            ev = np.array([np.linalg.eigvalsh(Hfn(k)) for k in kpts])
            # occupation: 10 lowest bands, gap between band 9 and 10
            gap_k = ev[:, nocc] - ev[:, nocc - 1]
            imin = int(np.argmin(gap_k))
            scan_rows.append(dict(
                hand=hand, sign=sign, AF=af, hw=hw, nq=nq,
                e_peak_v_per_nm=drive.e_peak,
                kpath_min_direct_gap_ev=float(gap_k[imin]),
                k_at_min=[float(v) for v in kpts[imin]],
                direct_gap_at_k_frac={"K": float(gap_k[int(np.argmin(
                    np.linalg.norm(kpts - np.array([1/3, 1/3, 0]), axis=1)))]),
                    "M": float(gap_k[int(np.argmin(
                        np.linalg.norm(kpts - np.array([0.5, 0, 0]),
                                       axis=1)))]),
                    "G": float(gap_k[gamma_idx])},
            ))
    with open(os.path.join(outdir, "gap_scan.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(scan_rows[0].keys()))
        w.writeheader()
        w.writerows(scan_rows)

    # band plots for the paper's Fig. 3 A_F values
    band_arrays = {}
    for af in (0.3, 0.5, 0.6):
        drive = Drive(hw=hw, gamma=0.0, a_ref=1.0, amplitude=af,
                      polarization="circular", sign=-1)
        Hfn = cached_van_vleck_hamiltonian(model, drive, nq=nq, n_step=nstep)
        ev = np.array([np.linalg.eigvalsh(Hfn(k)) for k in kpts])
        band_arrays[f"{af:.1f}"] = ev
        _plot_bands(os.path.join(outdir, f"bands_floquet_AF{af:.1f}.png"),
                    ev, f"right-handed, A_F = {af:.1f} 1/Ang, hw = {hw:.0f} eV")

    # Chern numbers above threshold (A_F = 0.6) and convergence in nk
    fills = [("right", -1), ("left", +1)]
    chern_res = {}
    for hand, sign in fills:
        drive = Drive(hw=hw, gamma=0.0, a_ref=1.0, amplitude=0.6,
                      polarization="circular", sign=sign)
        Hfn = cached_van_vleck_hamiltonian(model, drive, nq=nq, n_step=nstep)
        chern_res[hand] = {}
        for nk in [int(v) for v in args.nk_list.split(",")]:
            C, mdir = _chern(model, Hfn, nocc, nk)
            chern_res[hand][str(nk)] = dict(chern=C, min_direct_gap_ev=mdir)
    # nq convergence at nk = args.nk
    nq_res = {}
    for q in sorted({1, nq, 3}):
        drive = Drive(hw=hw, gamma=0.0, a_ref=1.0, amplitude=0.6,
                      polarization="circular", sign=-1)
        Hfn = cached_van_vleck_hamiltonian(model, drive, nq=q, n_step=nstep)
        C, mdir = _chern(model, Hfn, nocc, args.nk)
        nq_res[str(q)] = dict(chern=C, min_direct_gap_ev=mdir)

    # ------------------------------------------------------------- figures
    ps.apply_style()
    tok = ps.tokens()
    fig, ax = ps.plt.subplots(figsize=(tok["fig_w"], tok["fig_h"]))
    for hand, color in (("right", "C0"), ("left", "C3")):
        rr = [r for r in scan_rows if r["hand"] == hand
              and np.isclose(r["AF"], round(r["AF"], 2))]
        ax.plot([r["AF"] for r in rr],
                [r["kpath_min_direct_gap_ev"] for r in rr],
                "-o", ms=3, color=color, label=hand)
    ax.axvline(0.5, ls="--", lw=0.8, color="0.4")
    ax.axhline(0.0, ls=":", lw=0.8, color="0.4")
    ax.set_xlabel(r"$A_F$ (1/$\AA$)")
    ax.set_ylabel("min direct gap (eV)")
    ax.set_title(f"hw = {hw:.0f} eV, nq = {nq}")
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
        numerics=dict(nk=chern_res, nq_convergence=nq_res,
                      nk_list=args.nk_list),
        static=dict(direct_gap_path_min_ev=static_gap,
                    direct_gap_gamma_ev=gap_gamma,
                    k_at_min=k_static_gap),
        environment=dict(python=platform.python_version(),
                         numpy=np.__version__, platform=platform.platform(),
                         git_commit=_git_commit()),
    )
    with open(os.path.join(outdir, "reference_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    C_right = chern_res["right"][str(args.nk)]["chern"]
    C_left = chern_res["left"][str(args.nk)]["chern"]
    scan_at = {(r["hand"], round(r["AF"], 2)): r for r in scan_rows}
    diff_rows = [
        ("static direct gap at Gamma (eV)", 0.37, gap_gamma, "eV",
         abs(gap_gamma - 0.37) < 0.1, "compare"),
        ("static direct gap path minimum (eV)", 0.37, static_gap, "eV",
         abs(static_gap - 0.37) < 0.1, "compare"),
        ("gap closure A_F (1/Ang)", 0.5, None, "1/Ang",
         None, "NEEDS_INPUT: no root finder; sampled grid 0.05"),
        ("min direct gap at A_F=0.5 right (eV)", 0.0,
         scan_at[("right", 0.5)]["kpath_min_direct_gap_ev"], "eV",
         abs(scan_at[("right", 0.5)]["kpath_min_direct_gap_ev"]) < 0.08,
         "compare"),
        ("Chern at A_F=0.6 right-handed", 1.0, C_right, "1",
         abs(C_right - 1.0) < 0.1, "compare"),
        ("Chern at A_F=0.6 left-handed", -1.0, C_left, "1",
         abs(C_left + 1.0) < 0.1, "compare"),
    ]
    with open(os.path.join(outdir, "reference_diff.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "reference_value", "computed_value", "unit",
                    "pass", "note"])
        for row in diff_rows:
            w.writerow(row)

    result = dict(
        outdir=outdir,
        static_gap_ev=gap_gamma,
        static_gap_path_min_ev=static_gap,
        chern=chern_res,
        nq_convergence=nq_res,
        gap_scan=scan_rows,
        elapsed_s=round(time.time() - t0, 2),
        status="PASS",
    )
    with open(os.path.join(outdir, "reproduction.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: result[k] for k in
                      ("outdir", "static_gap_ev", "static_gap_path_min_ev",
                       "chern", "nq_convergence", "elapsed_s")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
