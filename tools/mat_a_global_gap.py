# -*- coding: utf-8 -*-
"""Global (indirect) gap of the MAT_A van Vleck effective Hamiltonian.

For each (hbar*omega, A_F) point the H_eff(k) spectrum is evaluated on an
nk x nk grid and three numbers are recorded:

    min_direct_gap   min_k [E_113(k) - E_112(k)]     (FHS-relevant direct gap)
    valence_max      max_k E_112(k)
    conduction_min   min_k E_113(k)
    indirect_gap     conduction_min - valence_max    (>0: gapped insulator;
                                                      <0: band overlap)

FHS Chern numbers of the 112-band subspace are defined while the *direct*
gap stays open, but a Chern insulator additionally needs a positive
*indirect* gap (a Fermi level separating 112 and 113 everywhere).  This
tool quantifies which regime the round-4 points sit in.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO, os.path.join(REPO, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_OUT = os.path.join(REPO, "outputs", "MAT_A", "round4_2026-12-25")
DEFAULT_POINTS = (
    "8.0:0,8.0:0.2,8.0:0.3,8.0:0.33,8.0:0.35,8.0:0.36,8.0:0.37,8.0:0.38,"
    "8.0:0.39,8.0:0.40,8.0:0.405,8.0:0.41,8.0:0.43,8.0:0.5,"
    "1.5:0,1.5:0.1,1.5:0.15,1.5:0.18,1.5:0.19,1.5:0.2,1.5:0.21,1.5:0.22,"
    "1.5:0.25,"
    "0.6:0.1,0.6:0.12,0.6:0.13,0.6:0.14,0.6:0.15,0.6:0.17,0.6:0.18"
)
NQ = 2
N_STEP = 400
_M = None


def _init(cfg_path):
    global _M
    from floquet_soc.core.model_factory import build_model, load_config
    _M = build_model(load_config(cfg_path))


def _work(item):
    hw, af, nk, nocc, sign = item
    from floquet_soc.drives.peierls import Drive
    from floquet_soc.mnosp.van_vleck import cached_van_vleck_hamiltonian
    t0 = time.time()
    if af == 0.0:
        H = _M.Hk
    else:
        d = Drive(hw=hw, gamma=0.0, a_ref=1.0, amplitude=af,
                  polarization="circular", sign=sign)
        H = cached_van_vleck_hamiltonian(_M, d, nq=NQ, n_step=N_STEP,
                                         analytic=True)
    kg = np.asarray([[i / nk, j / nk, 0.0] for i in range(nk)
                     for j in range(nk)], float)
    ev = np.asarray([np.linalg.eigvalsh(H(k)) for k in kg])
    e112, e113 = ev[:, nocc - 1], ev[:, nocc]
    gdir = e113 - e112
    ig = int(np.argmin(gdir))
    vmax, cmin = float(e112.max()), float(e113.min())
    return dict(hw=hw, af=af, sign=sign, nk=nk, nocc=nocc, nq=NQ,
                min_direct_gap_meV=float(gdir[ig] * 1000),
                k_direct_min=kg[ig].tolist(),
                valence_max_ev=vmax, conduction_min_ev=cmin,
                indirect_gap_meV=float((cmin - vmax) * 1000),
                elapsed_s=round(time.time() - t0, 1))


def parse_points(s):
    pts = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok:
            hw, af = tok.replace(":", " ").split()
            pts.append((float(hw), float(af)))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=DEFAULT_POINTS)
    ap.add_argument("--nk", type=int, default=21)
    ap.add_argument("--sign", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(DEFAULT_OUT,
                                                  "indirect_gap_scan.json"))
    args = ap.parse_args()
    cfg = os.path.join(REPO, "configs", "mat_a.json")
    from floquet_soc.core.model_factory import load_config
    nocc = int(load_config(cfg)["num_electrons"])
    items = [(hw, af, args.nk, nocc, args.sign)
             for hw, af in parse_points(args.points)]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init,
                             initargs=(cfg,)) as ex:
        rows = list(ex.map(_work, items))
    rows.sort(key=lambda r: (r["hw"], r["af"]))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dict(meta=dict(nk=args.nk, nq=NQ, n_step=N_STEP,
                                 sign=args.sign, nocc=nocc), rows=rows),
                  f, indent=1)
    with open(os.path.splitext(args.out)[0] + ".csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["hw", "af", "min_direct_gap_meV",
                                          "indirect_gap_meV", "valence_max_ev",
                                          "conduction_min_ev", "nk", "sign"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    for r in rows:
        print("hw=%.1f AF=%.3f  direct_min=%6.2f  indirect=%+8.2f meV  "
              "VBM=%.4f CBM=%.4f"
              % (r["hw"], r["af"], r["min_direct_gap_meV"],
                 r["indirect_gap_meV"], r["valence_max_ev"],
                 r["conduction_min_ev"]))
    print("saved", args.out)


if __name__ == "__main__":
    main()
