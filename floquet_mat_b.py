#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MAT_B (MAT_B family) Floquet van Vleck assessment through the package API.

Rewritten 2026-12-24.  Differences from the pre-remediation script:
  * reads the model via ``configs/mat_b.json`` + ``build_model`` (no external
    ``orbital_hotspots.read_hr``, no hard-coded MAT_B cache paths);
  * Peierls phase and van Vleck Hamiltonian come from ``Drive`` +
    ``cached_van_vleck_hamiltonian`` (Bessel components built from the full
    displacement tensor d = R L + tau_j - tau_i, i.e. including the
    Wannier-centre phase the old scripts omitted; no forced (H+H^dag)/2);
  * first-order van Vleck uses the corrected ordering [H_q, H_-q]/(q hw) of
    ``floquet_soc.mnosp.van_vleck``;
  * E_peak comes from ``Drive.e_peak`` = 10 * hw * q0 with the legacy phase
    eta mapped by ``gamma_from_phase_eta(eta) = 2*pi*eta`` (the old
    ``eta*omega/(a/10)`` missed the 2*pi factor);
  * legacy beta = 2*pi*eta*s*(b/a)*R_y and handedness label s are reproduced
    by Drive(gamma=2*pi*eta, a_ref=a, polarization="circular", sign=-s);
  * results go to an independent outputs/MAT_B/<run_id>/ folder.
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

ETA_LIST = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
ETA_FERMI = [0.0, 0.10, 0.20, 0.30, 0.40]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mat_b.json")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--nq", type=int, default=1)
    args = ap.parse_args(argv)
    t0 = time.time()
    cfg = load_config(os.path.abspath(args.config))
    model = build_model(cfg)
    vbm = int(cfg["num_electrons"]) - 1          # 399 (0-based)
    cbm = int(cfg["num_electrons"])             # 400
    ef = float(cfg.get("fermi_ev", -2.5904))
    outdir = make_run_dir("MAT_B", args.run_id)
    rows = []

    print("=== [1] zero-field band edge self-check ===")
    ev0 = model.static_bands(np.zeros((1, 3)))[0]
    gap_gamma = float(ev0[cbm] - ev0[vbm])
    nk = 21
    ks = [(i / nk, j / nk, 0.0) for i in range(nk) for j in range(nk)]
    E = np.array([model.static_bands(np.array([k]))[0] for k in ks])
    dg = E[:, cbm] - E[:, vbm]
    imin = int(np.argmin(dg))
    vbm_e = float(E[:, vbm].max())
    cbm_e = float(E[:, cbm].min())
    static = dict(
        gamma_gap_ev=gap_gamma,
        gamma_ev_vbm=float(ev0[vbm]), gamma_ev_cbm=float(ev0[cbm]),
        grid_min_direct_gap_ev=float(dg[imin]),
        grid_k_at_min=[float(v) for v in ks[imin]],
        grid_vbm_ev=vbm_e, grid_cbm_ev=cbm_e,
        grid_indirect_gap_ev=cbm_e - vbm_e, nk=nk)
    print(json.dumps(static, indent=2))

    print("\n=== [2] van Vleck gap response at Gamma, extended eta ===")
    for legacy_s in (+1, -1):
        for eta in ETA_LIST:
            drive, hk = effective_hamiltonian(model, cfg, eta, legacy_s,
                                              nq=args.nq)
            ev = np.linalg.eigvalsh(hk(np.zeros(3)))
            rows.append(dict(section="gamma_scan", legacy_s=legacy_s,
                             eta=eta, gamma=drive.gamma,
                             e_peak_v_per_nm=drive.e_peak,
                             gap_gamma_ev=float(ev[cbm] - ev[vbm]),
                             ev_vbm=float(ev[vbm]), ev_cbm=float(ev[cbm])))
            print("  s=%+d eta=%.2f gamma=%.4f E_peak=%.3f V/nm gapG=%.4f eV"
                  % (legacy_s, eta, drive.gamma, drive.e_peak,
                     ev[cbm] - ev[vbm]))

    print("\n=== [3] Fermi-level direct gap at Gamma vs eta ===")
    for legacy_s in (+1, -1):
        for eta in ETA_FERMI:
            drive, hk = effective_hamiltonian(model, cfg, eta, legacy_s,
                                              nq=args.nq)
            ev = np.linalg.eigvalsh(hk(np.zeros(3)))
            i = int(np.searchsorted(ev, ef))
            rows.append(dict(section="fermi_gamma", legacy_s=legacy_s,
                             eta=eta, e_peak_v_per_nm=drive.e_peak,
                             fermi_index=i,
                             fermi_gap_ev=float(ev[i] - ev[i - 1])))
            print("  s=%+d eta=%.2f E_peak=%.3f FermiGap=%.4f eV (idx %d)"
                  % (legacy_s, eta, drive.e_peak,
                     ev[i] - ev[i - 1], i))

    with open(os.path.join(outdir, "gap_scan.csv"), "w", newline="",
              encoding="utf-8") as f:
        keys = ["section", "legacy_s", "eta", "gamma", "e_peak_v_per_nm",
                "gap_gamma_ev", "ev_vbm", "ev_cbm", "fermi_index",
                "fermi_gap_ev"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summary = dict(
        config=os.path.abspath(args.config), static=static,
        rows=rows, elapsed_s=round(time.time() - t0, 2),
        convention=dict(
            legacy_phase="2*pi*eta*R_x cosine + 2*pi*eta*s*(b/a)*R_y sine",
            gamma="2*pi*eta", drive_sign="-legacy_s",
            note="package includes Wannier-centre displacement phases; "
                 "legacy scripts used exp(2*pi i k.R) only"))
    with open(os.path.join(outdir, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("saved", outdir, "in %.1fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
