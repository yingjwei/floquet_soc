#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Config-driven static band-gap scanner (migrated 2026-12-24).

Reads every system through ``WannierModel`` built from a JSON config (the
same path as the rest of the package: ``read_hr`` + ndegen + lattice), scans
a 2D k grid for the minimum direct gap at the config's ``num_electrons``
band edge and reports the values.  Systems whose data/config are not
available are reported as ``MISSING`` and skipped -- never silently.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from floquet_soc.core.model_factory import build_model, load_config

# name -> config path (relative to the repo root).  Materials whose .win /
# .hr are not present on this Windows cache are listed with ``None`` and
# reported as MISSING with the legacy path so the gap is visible in output.
SYSTEMS = [
    ("MAT_B", "configs/mat_b.json"),
    ("MAT_D", "configs/mat_d.json"),
    ("MAT_B2", None),
    ("MAT_B3", None),
    ("MAT_B4", None),
    ("MAT_B5", None),
    ("MAT_B6", None),
]
LEGACY_PATHS = {
    "MAT_B2": r"C:\Users\15756\Desktop\MAT_B\wannier\MAT_B2 (no .win; hr/centres present)",
    "MAT_B3": r"C:\Users\15756\Desktop\MAT_B\wannier\MAT_B3 (no .win; hr/centres present)",
    "MAT_B4": r"D:\VIIN\MAT_B4\band (hr/win present; num_electrons not established)",
    "MAT_B5": r"C:\Users\15756\Desktop\MAT_B_FAMILY\A\MAT_B5\wannier (path absent)",
    "MAT_B6": r"C:\Users\15756\Desktop\MAT_B_FAMILY\B\MAT_B6\wannier (path absent)",
}


def scan_config(cfg_path, nk=21):
    cfg = load_config(cfg_path)
    model = build_model(cfg)
    nocc = int(cfg["num_electrons"])
    ks = np.array([(i / nk, j / nk, 0.0) for i in range(nk)
                   for j in range(nk)], float)
    E = np.array([model.static_bands(ks[i:i + 1])[0]
                  for i in range(len(ks))])
    dg = E[:, nocc] - E[:, nocc - 1]
    imin = int(np.argmin(dg))
    return dict(
        num_wann=model.nw, num_nocc=nocc,
        vbm_band=nocc - 1, cbm_band=nocc,
        min_direct_gap_mev=float(dg[imin] * 1000.0),
        k_at_min=[float(v) for v in ks[imin]],
        gap_at_gamma_mev=float((E[0, nocc] - E[0, nocc - 1]) * 1000.0),
        nk=nk), model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nk", type=int, default=21)
    ap.add_argument("--configs", nargs="*", default=None,
                    help="explicit config paths (default: built-in SYSTEMS)")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args(argv)
    t0 = time.time()
    repo = os.path.dirname(os.path.abspath(__file__))
    todo = ([(os.path.basename(c), c) for c in args.configs]
            if args.configs else SYSTEMS)
    results = {}
    for name, rel in todo:
        if rel is None:
            results[name] = dict(status="MISSING",
                                 detail=LEGACY_PATHS.get(name, "no config"))
            print("%-10s MISSING (%s)" % (name, results[name]["detail"]))
            continue
        path = rel if os.path.isabs(rel) else os.path.join(repo, rel)
        if not os.path.exists(path):
            results[name] = dict(status="MISSING", detail=path)
            print("%-10s MISSING (%s)" % (name, path))
            continue
        try:
            info, _ = scan_config(path, nk=args.nk)
            info["status"] = "OK"
        except Exception as exc:                          # noqa: BLE001
            info = dict(status="ERROR", detail=f"{type(exc).__name__}: {exc}")
        results[name] = info
        if info["status"] == "OK":
            print("%-10s nw=%3d VBM/CBM=%d/%d minDirectGap=%8.2f meV "
                  "@ (%.3f,%.3f)  Eg@Gamma=%.1f meV"
                  % (name, info["num_wann"], info["vbm_band"],
                     info["cbm_band"], info["min_direct_gap_mev"],
                     info["k_at_min"][0], info["k_at_min"][1],
                     info["gap_at_gamma_mev"]))
        else:
            print("%-10s %s (%s)" % (name, info["status"],
                                     info.get("detail", "")))
    if args.out:
        with open(os.path.abspath(args.out), "w", encoding="utf-8") as f:
            json.dump(dict(results=results, nk=args.nk,
                           elapsed_s=round(time.time() - t0, 2)),
                      f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
