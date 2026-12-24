#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Floquet van Vleck gap tuning for VPb2N3 through the package API.

Migrated 2026-12-24.  The old script imported ``floquet_vanvleck`` from the
VW2N3 folder (wrong material's Wannier centres) and built its own Bessel
tables.  Now: config ``configs/vpb2n3.json`` (win/hr/centres from
D:/VIIN/VPb2N3/wannier) -> ``Drive`` with ``gamma = 2*pi*eta`` and
``E_peak = Drive.e_peak`` -> ``cached_van_vleck_hamiltonian``
([H_q, H_-q]/(q hw)).  Results go to ``outputs/VPb2N3/<run_id>/``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np

from floquet_soc.core.model_factory import build_model, load_config
from floquet_soc.workflows.legacy_gap_tools import effective_hamiltonian
from floquet_soc.workflows.run_dirs import make_run_dir

HW_LIST = [0.5, 1.0, 1.5]
ETA_LIST = [0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.20]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/vpb2n3.json")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--nk", type=int, default=21)
    ap.add_argument("--nq", type=int, default=1)
    args = ap.parse_args(argv)
    t0 = time.time()
    cfg = load_config(os.path.abspath(args.config))
    model = build_model(cfg)
    nocc = int(cfg["num_electrons"])
    vbm, cbm = nocc - 1, nocc
    outdir = make_run_dir("VPb2N3", args.run_id)
    rows = []

    nk = int(args.nk)
    ks = np.array([(i / nk, j / nk, 0.0) for i in range(nk)
                   for j in range(nk)], float)
    E0 = np.array([model.static_bands(ks[i:i + 1])[0]
                   for i in range(len(ks))])
    dg = E0[:, cbm] - E0[:, vbm]
    imin = int(np.argmin(dg))
    static = dict(nk=nk, num_wann=model.nw, vbm=vbm, cbm=cbm,
                  min_direct_gap_mev=float(dg[imin] * 1000.0),
                  k_at_min=[float(v) for v in ks[imin]])
    print("VPb2N3 nw=%d VBM/CBM=%d/%d static min direct gap = %.1f meV @ %s"
          % (model.nw, vbm, cbm, static["min_direct_gap_mev"],
             static["k_at_min"]))

    for hw in HW_LIST:
        print("\n=== omega=%.1f eV ===" % hw)
        for legacy_s in (+1, -1):
            print(" sigma%s :" % ("+" if legacy_s == 1 else "-"))
            for eta in ETA_LIST:
                drive, hk = effective_hamiltonian(model, cfg, eta, legacy_s,
                                                  hw=hw, nq=args.nq)
                best = (float("inf"), None)
                for k in ks:
                    ev = np.linalg.eigvalsh(hk(k))
                    g = float(ev[cbm] - ev[vbm])
                    if g < best[0]:
                        best = (g, k)
                closed = best[0] < 0.0
                rows.append(dict(hw=hw, legacy_s=legacy_s, eta=eta,
                                 gamma=drive.gamma,
                                 e_peak_v_per_nm=drive.e_peak,
                                 min_direct_gap_mev=best[0] * 1000.0,
                                 kx=float(best[1][0]),
                                 ky=float(best[1][1]),
                                 gap_closed=closed, nk=nk))
                print("   eta=%.3f E_peak=%.2f V/nm minGap=%7.1f meV "
                      "@ (%.2f,%.2f)%s"
                      % (eta, drive.e_peak, best[0] * 1000.0,
                         best[1][0], best[1][1],
                         " <<< CLOSED" if closed else ""))

    with open(os.path.join(outdir, "gap_scan.csv"), "w", newline="",
              encoding="utf-8") as f:
        keys = ["hw", "legacy_s", "eta", "gamma", "e_peak_v_per_nm",
                "min_direct_gap_mev", "kx", "ky", "gap_closed", "nk"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(outdir, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(dict(config=os.path.abspath(args.config), nk=nk,
                       nq=args.nq, static=static, rows=rows,
                       elapsed_s=round(time.time() - t0, 2)), f, indent=2)
    print("saved", outdir, "in %.1fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
