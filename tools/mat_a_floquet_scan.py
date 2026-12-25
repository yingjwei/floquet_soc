"""Floquet van Vleck scan for MAT_A (MAT_A): can the drive open a topology?

For each (hw, A_F) builds the second-order van Vleck effective Hamiltonian
(``cached_van_vleck_hamiltonian`` with nq=2, analytic Bessel phases) and
reports the minimum direct gap between bands 111/112 (112 occupied bands) over
the full 2D BZ, refined by Nelder-Mead from the lowest coarse-grid points.
The gap minimum of the static band lies at Y-ish k=(0, 0.492).

Writes outputs/MAT_A/round4_2026-12-25/floquet_vv_scan.json (and .csv).

Usage:
  python tools/mat_a_floquet_scan.py --nk 16 --jobs 6
"""
import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

HW_LIST = [0.3, 0.6, 1.0, 1.5, 2.5, 4.0, 8.0]
AF_LIST = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.40, 0.50]
NW = 156
NOCC = 112
_G = {}


def _init():
    from floquet_soc.core.model_factory import build_model, load_config
    cfg = load_config(os.path.join(REPO, "configs", "mat_a.json"))
    _G["model"] = build_model(cfg)


def _gap(H, k):
    k = np.asarray(k, float).reshape(3)
    ev = np.linalg.eigvalsh(H(k))
    return float(ev[NOCC] - ev[NOCC - 1])


def _refine(H, k0, span=1.5, step_frac=1.0):
    from scipy.optimize import minimize
    x0 = np.array([k0[0], k0[1]], float)
    simplex = np.array([x0, x0 + [step_frac * span, 0], x0 + [0, step_frac * span]])
    res = minimize(lambda x: _gap(H, [x[0], x[1], 0.0]), x0,
                   method="Nelder-Mead",
                   options=dict(initial_simplex=simplex, xatol=1e-4, fatol=1e-7,
                                maxiter=160))
    x = res.x
    return float(res.fun), [float(x[0]), float(x[1]), 0.0], int(res.nit)


def _work(item):
    hw, af, sign, nk, nq = item
    t0 = time.perf_counter()
    from floquet_soc.drives.peierls import Drive
    from floquet_soc.mnosp.van_vleck import cached_van_vleck_hamiltonian
    model = _G["model"]
    d = Drive(hw=hw, gamma=0.0, a_ref=1.0, amplitude=af,
              polarization="circular", sign=sign)
    H = cached_van_vleck_hamiltonian(model, d, nq=nq, n_step=400,
                                     analytic=True)
    t1 = time.perf_counter()
    ks = np.arange(nk) / nk
    grid = np.empty((nk, nk))
    for i, kx in enumerate(ks):
        for j, ky in enumerate(ks):
            grid[i, j] = _gap(H, [kx, ky, 0.0])
    flat = np.argsort(grid.ravel())[:3]
    best = None
    for idx in flat:
        i, j = divmod(int(idx), nk)
        g, kr, nit = _refine(H, [ks[i], ks[j], 0.0], span=1.0 / nk)
        if best is None or g < best[0]:
            best = (g, kr, nit)
    gy = _gap(H, [0.0, 0.492, 0.0])
    eta = af * 5.2808417 / (2 * np.pi)
    row = dict(hw=hw, af=af, sign=sign, eta=round(eta, 4),
               e0_v_per_nm=round(hw * af * 10.0, 3),
               min_gap_meV=round(best[0] * 1000, 4),
               kmin=[round(best[1][0], 4), round(best[1][1], 4)],
               gapY_meV=round(gy * 1000, 3),
               grid_min_meV=round(float(grid.min()) * 1000, 3),
               refine_nit=best[2],
               t_build_s=round(t1 - t0, 2),
               t_total_s=round(time.perf_counter() - t0, 2))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nk", type=int, default=16)
    ap.add_argument("--nq", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--hw", type=str, default="")
    ap.add_argument("--af", type=str, default="")
    ap.add_argument("--sign", type=int, default=1)
    ap.add_argument("--out", type=str,
                    default="outputs/MAT_A/round4_2026-12-25")
    args = ap.parse_args()
    hws = [float(x) for x in args.hw.split(",")] if args.hw else HW_LIST
    afs = [float(x) for x in args.af.split(",")] if args.af else AF_LIST
    out = os.path.join(REPO, args.out)
    os.makedirs(out, exist_ok=True)

    items = [(hw, af, args.sign, args.nk, args.nq) for hw in hws for af in afs]
    rows = []
    t0 = time.perf_counter()
    if args.jobs <= 1:
        _init()
        it = map(_work, items)
    else:
        pool = Pool(args.jobs, initializer=_init)
        it = pool.imap_unordered(_work, items)
    for r in it:
        rows.append(r)
        print("hw=%.2f AF=%.2f eta=%.3f E0=%.2f V/nm gap=%.3f meV "
              "k=(%.3f,%.3f) gapY=%.2f  [%.0fs]" %
              (r["hw"], r["af"], r["eta"], r["e0_v_per_nm"],
               r["min_gap_meV"], r["kmin"][0], r["kmin"][1],
               r["gapY_meV"], r["t_total_s"]), flush=True)
    if args.jobs > 1:
        pool.close(); pool.join()
    rows.sort(key=lambda r: (r["hw"], r["af"]))
    meta = dict(nk=args.nk, nq=args.nq, sign=args.sign, n_occ=NOCC,
                drive="A(t)=A_F(cos wt, -sin wt, 0), analytic Bessel phases",
                static_Y_gap_meV=87.66,
                total_s=round(time.perf_counter() - t0, 1),
                rows=rows)
    with open(os.path.join(out, "floquet_vv_scan.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(out, "floquet_vv_scan.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["hw", "af", "sign", "eta",
                                          "e0_v_per_nm", "min_gap_meV",
                                          "kmin", "gapY_meV", "grid_min_meV",
                                          "refine_nit", "t_build_s",
                                          "t_total_s"])
        w.writeheader()
        for r in rows:
            rr = dict(r)
            rr["kmin"] = "%.4f %.4f" % tuple(r["kmin"][:2])
            w.writerow(rr)
    print("saved", out, "elapsed %.0fs" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
