#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MAT_B valence-internal meV anti-crossing hotspot response to CPL.

Migrated 2026-12-24 to the package API (config -> model -> Drive ->
cached van Vleck).  The hotspot sits inside the valence bands (E-E_F ~ -0.25
eV): closing it does not change the occupied-subspace Chern number, but we
check whether CPL can invert it.  Outputs go to outputs/MAT_B/<run_id>/.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from floquet_soc.core.model_factory import build_model, load_config
from floquet_soc.workflows.legacy_gap_tools import (effective_hamiltonian,
                                                    min_gap_near_energy)
from floquet_soc.workflows.run_dirs import make_run_dir


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mat_b.json")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--nq", type=int, default=1)
    args = ap.parse_args(argv)
    t0 = time.time()
    cfg = load_config(os.path.abspath(args.config))
    model = build_model(cfg)
    ef = float(cfg.get("fermi_ev", -2.5904))
    outdir = make_run_dir("MAT_B", args.run_id)
    etarget = ef - 0.25
    result = {"static_lines": {}, "cpl": []}

    print("=== zero-field: min adjacent gap near E_F-0.25 eV ===")
    lines = {
        "X-line (kx var, ky=0)": [(kx / 40, 0.0) for kx in range(8, 14)],
        "Y-line (kx=0, ky var)": [(0.0, ky / 40) for ky in range(10, 14)],
    }
    for name, kpath in lines.items():
        entries = []
        print(" ", name)
        for kx, ky in kpath:
            ev = model.static_bands(np.array([[kx, ky, 0.0]]))[0]
            g, pair = min_gap_near_energy(ev, etarget, w=0.25)
            entries.append(dict(kx=kx, ky=ky, gap_mev=g * 1000,
                                band_pair=list(pair) if pair else None))
            print("    k=(%.3f,%.3f) minGap=%.4f meV bands%s"
                  % (kx, ky, g * 1000, pair))
        result["static_lines"][name] = entries

    print("\n=== CPL response of valence hotspot gap ===")
    khot = np.array([0.25, 0.0, 0.0])
    for legacy_s in (+1, -1):
        print(" sigma%s at k=(0.25,0,0):" % ("+" if legacy_s == 1 else "-"))
        for eta in [0.0, 0.05, 0.10, 0.15, 0.20]:
            drive, hk = effective_hamiltonian(model, cfg, eta, legacy_s,
                                              nq=args.nq)
            ev = np.linalg.eigvalsh(hk(khot))
            g, pair = min_gap_near_energy(ev, etarget, w=0.25)
            result["cpl"].append(dict(
                legacy_s=legacy_s, eta=eta, e_peak_v_per_nm=drive.e_peak,
                gap_mev=g * 1000, band_pair=list(pair) if pair else None))
            print("    eta=%.2f E_peak=%.2f V/nm minGap=%.4f meV bands%s"
                  % (eta, drive.e_peak, g * 1000, pair))
    result.update(config=os.path.abspath(args.config), nq=args.nq,
                  elapsed_s=round(time.time() - t0, 2))
    with open(os.path.join(outdir, "hotspot.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("saved", outdir, "in %.1fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
