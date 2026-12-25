"""Control experiments for MAT_A: same H_eff/FHS pipeline with the
Wannier-centre displacements tau_j - tau_i removed from the Peierls phase
(``d_R = R_cart`` only -- the convention of the old 2026-12-11 scripts).

Part A: three light-induced phases of the main text, recomputed without tau.
Part B: the old script's scan window at hw=1.5 eV, eta = 0.05..0.12 with
        A_F = 2 pi eta / a on an nk=8 mesh (old scripts used nk=8), extended
        to eta=0.19 on nk=15, for both helicities.

Writes outputs/MAT_A/round4_2026-12-25/probe/no_tau_check.json.
"""
import copy
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))

from mat_a_floquet_topology import fhs_stream  # noqa: E402

OUT = os.path.join(REPO, "outputs", "MAT_A", "round4_2026-12-25", "probe")
A_LAT = 5.2808417
NOCC = 112
PART_A = [(8.0, 0.39, 1, 21), (1.5, 0.20, 1, 21), (0.6, 0.14, 1, 21)]
_G = {}


def _init():
    from floquet_soc.core.model_factory import build_model, load_config
    cfg = load_config(os.path.join(REPO, "configs", "mat_a.json"))
    m = build_model(cfg)
    m0 = copy.copy(m)
    m0.tau = np.zeros_like(m.tau)
    for attr in ("_d_tensor", "_d_tensor_full"):
        if attr in m0.__dict__:
            del m0.__dict__[attr]
    _G["model"] = m0


def _work(item):
    tag, hw, af, sign, nk = item
    t0 = time.perf_counter()
    from floquet_soc.drives.peierls import Drive
    from floquet_soc.mnosp.van_vleck import cached_van_vleck_hamiltonian
    d = Drive(hw=hw, gamma=0.0, a_ref=1.0, amplitude=af,
              polarization="circular", sign=sign)
    H = cached_van_vleck_hamiltonian(_G["model"], d, nq=2, n_step=400,
                                     analytic=True)
    res = fhs_stream(H, nk)
    ev, _ = np.linalg.eigh(H(np.array([0.0, 0.492, 0.0])))
    res.update(tag=tag, hw=hw, af=round(af, 5), sign=sign, nk=nk, nq=2,
               eta=round(af * A_LAT / (2 * np.pi), 4),
               gapY_meV=float((ev[NOCC] - ev[NOCC - 1]) * 1000),
               elapsed_s=round(time.perf_counter() - t0, 1))
    return res


def _items():
    items = [("partA", hw, af, sign, nk) for hw, af, sign, nk in PART_A]
    for eta, nk in [(0.05, 8), (0.08, 8), (0.10, 8), (0.12, 8),
                    (0.14, 15), (0.15, 15), (0.17, 15), (0.19, 15)]:
        af = 2 * np.pi * eta / A_LAT
        for sign in (+1, -1):
            items.append(("partB", 1.5, af, sign, nk))
    return items


def main():
    os.makedirs(OUT, exist_ok=True)
    items = _items()
    pool = Pool(4, initializer=_init)
    rows = list(pool.imap_unordered(_work, items))
    pool.close()
    pool.join()
    rows.sort(key=lambda r: (r["tag"], r["hw"], r["af"], r["sign"], r["nk"]))
    for r in rows:
        print("%s hw=%.1f AF=%.4f eta=%.3f s=%+d nk=%2d  C=%+.0f  plaq=%5.1f "
              "mingap=%6.2f  gapY=%6.2f meV"
              % (r["tag"], r["hw"], r["af"], r["eta"], r["sign"], r["nk"],
                 round(r["chern"]), r["max_plaq_deg"], r["min_gap_meV"],
                 r["gapY_meV"]))
    with open(os.path.join(OUT, "no_tau_check.json"), "w",
              encoding="utf-8") as f:
        json.dump(dict(nocc=NOCC, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
