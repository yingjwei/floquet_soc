# -*- coding: utf-8 -*-
"""Round-3: benchmark the tiered topology workflow on BiSb (right-hand drive).

Writes ``outputs/BiSb/round3_2026-12-25/tiers.json`` with wall times and
results of the five tiers (fast 15, standard 31, candidate 61 + FHS,
critical local refinement, exact Sambe/evolution) for A_F = 0.56, 0.60 and
at the closure A_F* = 0.587222.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from floquet_soc.core.model_factory import build_model, load_config  # noqa: E402
from floquet_soc.drives.peierls import Drive  # noqa: E402
from floquet_soc.mnosp.van_vleck import cached_van_vleck_hamiltonian  # noqa: E402
from floquet_soc.workflows.tiered import (  # noqa: E402
    run_critical, run_exact, run_strategy)

CFG = os.path.join(REPO, "configs", "bisb_prb109.json")
DEFAULT_OUT = os.path.join(REPO, "outputs", "BiSb", "round3_2026-12-25",
                           "tiers.json")
HW = 8.0
NQ = 2
NSTEP = 400
N_OCC = 10
AF_STAR = 0.587222
K_STAR = [0.98007, 0.02838, 0.0]


def drive_for(af):
    return Drive(hw=HW, gamma=0.0, a_ref=1.0, amplitude=af,
                 polarization="circular", sign=+1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--exact", action="store_true", default=True,
                    help="also run the Sambe/evolution exact tier")
    ap.add_argument("--no-exact", action="store_true")
    args = ap.parse_args()
    if args.no_exact:
        args.exact = False

    cfg = load_config(CFG)
    model = build_model(cfg)
    report = dict(af=[0.56, 0.60, AF_STAR], n_occ=N_OCC, hw=HW,
                  n_harm=NQ, n_step=NSTEP,
                  tiers={}, critical_demo={}, exact={})

    key_k = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1 / 3, 1 / 3, 0.0], K_STAR]
    for af in (0.56, 0.60):
        t0 = time.perf_counter()
        dv = drive_for(af)
        res = run_strategy(model, dv, N_OCC, n_harm=NQ, n_step=NSTEP,
                           gap_threshold=0.030, exact_kpts=None)
        res["wall_s"] = round(time.perf_counter() - t0, 2)
        report["tiers"]["AF%.2f" % af] = res
        print("AF", af, json.dumps(res, ensure_ascii=False)[:800], flush=True)
        if not args.no_exact:
            ex = run_exact(model, dv, key_k, N_OCC, n_harm=NQ, n_step=NSTEP)
            report["exact"]["AF%.2f" % af] = ex
            print("exact AF", af, "elapsed", ex["elapsed_s"], flush=True)

    # Closure point: standard mesh underestimates how small the gap is; the
    # critical tier refines from the coarse minimum to k*.
    dv = drive_for(AF_STAR)
    Hfn = cached_van_vleck_hamiltonian(model, dv, nq=NQ, n_step=NSTEP)
    t0 = time.perf_counter()
    std = run_strategy(model, dv, N_OCC, n_harm=NQ, n_step=NSTEP,
                       gap_threshold=0.030, exact_kpts=None)
    std["wall_s"] = round(time.perf_counter() - t0, 2)
    report["tiers"]["AFstar"] = std
    print("AF* strategy", json.dumps(std, ensure_ascii=False)[:800], flush=True)

    cand = std.get("candidate")
    # Re-run candidate with states retained for the local refinement (it is
    # cheap compared to the critical search; states are not JSON-serialisable).
    from floquet_soc.workflows.tiered import run_candidate, run_standard
    cand_states = run_candidate(Hfn, N_OCC, keep_states=True)
    t1 = time.perf_counter()
    crit = run_critical(Hfn, N_OCC, seed_k=K_STAR, candidate=cand_states)
    crit["wall_s"] = round(time.perf_counter() - t1, 2)
    report["critical_demo"]["AFstar_from_61mesh"] = dict(
        coarse_gap_eV=cand_states["min_direct_gap_eV"],
        coarse_k=cand_states["min_gap_k"], refined=crit)
    print("critical AF*", json.dumps(crit, ensure_ascii=False)[:600],
          flush=True)
    if not args.no_exact:
        ex = run_exact(model, dv, [[0.0, 0.0, 0.0], K_STAR], N_OCC,
                       n_harm=NQ, n_step=NSTEP)
        report["exact"]["AFstar"] = ex
        print("exact AF*", ex["elapsed_s"], flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
