#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MAT_B Floquet verdict figure (PNG only, project rule).

Migrated 2026-12-24 to the package API + the read-only user plot-style
baseline (``plot_style.apply_style/tokens/save_png``):

(a) band-edge gap vs E_peak for both helicities
(b) valence-internal hotspot gap vs E_peak (not topological)

Results go to an independent ``outputs/MAT_B/<run_id>/`` folder; the old
root-level ``MAT_B_floquet_verdict.png`` / ``mat_b_verdict.npz`` are historical
files and are not overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from floquet_soc.core.model_factory import build_model, load_config
from floquet_soc.workflows.dressed_export import load_plot_style
from floquet_soc.workflows.legacy_gap_tools import (effective_hamiltonian,
                                                    min_gap_near_energy)
from floquet_soc.workflows.run_dirs import make_run_dir


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mat_b.json")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--nq", type=int, default=1)
    ap.add_argument("--style-dir", default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    cfg = load_config(os.path.abspath(args.config))
    model = build_model(cfg)
    vbm = int(cfg["num_electrons"]) - 1
    cbm = int(cfg["num_electrons"])
    ef = float(cfg.get("fermi_ev", -2.5904))
    outdir = make_run_dir("MAT_B", args.run_id)
    ps, reason = load_plot_style(args.style_dir, cfg)
    if ps is None:
        raise SystemExit(f"plot_style baseline unavailable: {reason}")

    etas = np.round(np.arange(0.0, 0.221, 0.02), 4)
    g_edge = {1: [], -1: []}
    g_hot = {1: [], -1: []}
    e_peak = []
    khot = np.array([0.0, 0.30, 0.0])
    for s in (+1, -1):
        for eta in etas:
            drive, hk = effective_hamiltonian(model, cfg, float(eta), s,
                                              nq=args.nq)
            if s == 1:
                e_peak.append(float(drive.e_peak))
            evG = np.linalg.eigvalsh(hk(np.zeros(3)))
            g_edge[s].append(float((evG[cbm] - evG[vbm]) * 1000.0))
            evH = np.linalg.eigvalsh(hk(khot))
            g, _ = min_gap_near_energy(evH, ef - 0.25, w=0.3)
            g_hot[s].append(float(g * 1000.0))
        print("sigma%+d done %.0fs" % (s, time.time() - t0))

    np.savez(os.path.join(outdir, "verdict.npz"),
             etas=etas, e_peak=e_peak,
             g_edge_p=g_edge[1], g_edge_m=g_edge[-1],
             g_hot_p=g_hot[1], g_hot_m=g_hot[-1])

    ps.apply_style()
    tok = ps.tokens()
    plt = ps.plt
    fig, axes = plt.subplots(1, 2, figsize=(2 * tok["fig_w"] + 0.6,
                                           tok["fig_h"]))
    e = np.asarray(e_peak)
    for ax, data, ylabel, title, hline in (
            (axes[0], g_edge, "Band-edge gap (meV)",
             r"(a) Band edge at $\Gamma$", False),
            (axes[1], g_hot, "Hotspot gap (meV)",
             "(b) Valence-internal hotspot (not topological)", True)):
        ax.plot(e, data[1], "o-", ms=3.5, lw=1.2, label=r"$\sigma^+$")
        ax.plot(e, data[-1], "s-", ms=3.5, lw=1.2, label=r"$\sigma^-$")
        ax.axvline(0.5, color="0.4", ls="--", lw=0.8)
        if hline:
            ax.axhline(0.0, color="k", lw=0.7)
        ax.set_xlabel(r"$E_{\rm peak}$ (V/nm)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.0, max(e) * 1.05)
        ax.set_title(title)
        ax.legend(frameon=False)
    ps.save_png(fig, os.path.join(outdir, "mat_b_floquet_verdict.png"))
    plt.close(fig)

    summary = dict(
        config=os.path.abspath(args.config), nq=args.nq,
        etas=etas.tolist(), e_peak_v_per_nm=e_peak,
        g_edge_mev_p=g_edge[1], g_edge_mev_m=g_edge[-1],
        g_hot_mev_p=g_hot[1], g_hot_mev_m=g_hot[-1],
        edge_gap_min_mev=dict(sigma_plus=min(g_edge[1]),
                              sigma_minus=min(g_edge[-1])),
        hotspot_gap_min_mev=dict(sigma_plus=min(g_hot[1]),
                                 sigma_minus=min(g_hot[-1])),
        elapsed_s=round(time.time() - t0, 2))
    with open(os.path.join(outdir, "verdict.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("edge gap min: sigma+ %.1f meV, sigma- %.1f meV"
          % (min(g_edge[1]), min(g_edge[-1])))
    print("hotspot gap min: sigma+ %.3f meV, sigma- %.3f meV"
          % (min(g_hot[1]), min(g_hot[-1])))
    print("saved", outdir, "in %.1fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
