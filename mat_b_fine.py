#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MAT_B fine van Vleck scan (migrated 2026-12-24 to the package API).

(1) fine eta at Gamma: tracked band-edge gap (band 399/400) and Fermi gap
(2) min Fermi gap over a k grid at selected etas

All physics goes through ``floquet_soc``:
config -> model -> Drive(gamma=2*pi*eta, sign=-s) -> cached van Vleck
([H_q, H_-q]/(q hw); full Wannier-centre displacement phases; no forced
Hermitisation; E_peak from Drive.e_peak).  Results are written to an
independent ``outputs/MAT_B/<run_id>/`` directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np

from floquet_soc.core.model_factory import build_model, load_config
from floquet_soc.workflows.legacy_gap_tools import (effective_hamiltonian,
                                                    fermi_gap)
from floquet_soc.workflows.run_dirs import make_run_dir


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mat_b.json")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--nk", type=int, default=11)
    ap.add_argument("--nq", type=int, default=1)
    ap.add_argument("--grid-etas", default="0.20,0.24,0.26,0.28,0.30")
    args = ap.parse_args(argv)
    t0 = time.time()
    cfg = load_config(os.path.abspath(args.config))
    model = build_model(cfg)
    vbm = int(cfg["num_electrons"]) - 1
    cbm = int(cfg["num_electrons"])
    ef = float(cfg.get("fermi_ev", -2.5904))
    outdir = make_run_dir("MAT_B", args.run_id)
    rows = []

    print("=== fine eta scan at Gamma: tracked v/c gap + Fermi gap ===")
    print("s    eta    E_peak[V/nm]  gap(v/c)  Fermi-gap  bandidx")
    for legacy_s in (+1, -1):
        for eta in np.arange(0.16, 0.281, 0.01):
            eta = round(float(eta), 3)
            drive, hk = effective_hamiltonian(model, cfg, eta, legacy_s,
                                              nq=args.nq)
            ev = np.linalg.eigvalsh(hk(np.zeros(3)))
            gtrk = float(ev[cbm] - ev[vbm])
            gf, bi = fermi_gap(ev, ef)
            rows.append(dict(section="gamma_fine", legacy_s=legacy_s,
                             eta=eta, e_peak_v_per_nm=drive.e_peak,
                             gap_edge_ev=gtrk, fermi_gap_ev=gf,
                             fermi_band_index=bi))
            print("%+d  %.3f  %.3f     %.4f    %.4f    %d"
                  % (legacy_s, eta, drive.e_peak, gtrk, gf, bi))

    print("\n=== min Fermi gap over %dx%d grid ===" % (args.nk, args.nk))
    nk = int(args.nk)
    ks = [(i / nk, j / nk, 0.0) for i in range(nk) for j in range(nk)]
    for legacy_s in (+1, -1):
        print(" sigma%s" % ("+" if legacy_s == 1 else "-"))
        for eta in [float(v) for v in args.grid_etas.split(",")]:
            drive, hk = effective_hamiltonian(model, cfg, eta, legacy_s,
                                              nq=args.nq)
            best = (float("inf"), None)
            for k in ks:
                ev = np.linalg.eigvalsh(hk(np.array(k)))
                g, _ = fermi_gap(ev, ef)
                if g < best[0]:
                    best = (float(g), k)
            rows.append(dict(section="grid_min", legacy_s=legacy_s, eta=eta,
                             e_peak_v_per_nm=drive.e_peak,
                             nk=nk, min_fermi_gap_ev=best[0],
                             kx=best[1][0], ky=best[1][1]))
            print("   eta=%.2f E_peak=%.3f minFermiGap=%.4f eV @ (%.2f,%.2f)"
                  % (eta, drive.e_peak, best[0], best[1][0], best[1][1]))

    with open(os.path.join(outdir, "fine_scan.csv"), "w", newline="",
              encoding="utf-8") as f:
        keys = ["section", "legacy_s", "eta", "e_peak_v_per_nm",
                "gap_edge_ev", "fermi_gap_ev", "fermi_band_index",
                "min_fermi_gap_ev", "nk", "kx", "ky"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(outdir, "fine_scan.json"), "w",
              encoding="utf-8") as f:
        json.dump(dict(config=os.path.abspath(args.config), nq=args.nq,
                       nk=nk, rows=rows,
                       elapsed_s=round(time.time() - t0, 2)), f, indent=2)
    print("saved", outdir, "in %.1fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
