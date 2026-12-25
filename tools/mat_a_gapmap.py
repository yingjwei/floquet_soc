"""Gap map and Chern summary for the MAT_A (MAT_A) Floquet-Chern study."""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))
_G = {}


def _init():
    from floquet_soc.core.model_factory import build_model, load_config
    cfg = load_config(os.path.join(REPO, "configs", "mat_a.json"))
    _G["model"] = build_model(cfg)


def _row(args):
    hw, af, sign, nk, j = args
    from floquet_soc.drives.peierls import Drive
    from floquet_soc.mnosp.van_vleck import cached_van_vleck_hamiltonian
    if "H" not in _G:
        d = Drive(hw=hw, gamma=0.0, a_ref=1.0, amplitude=af,
                  polarization="circular", sign=sign)
        _G["H"] = cached_van_vleck_hamiltonian(_G["model"], d, nq=2,
                                               n_step=400, analytic=True)
        _G["tag"] = (hw, af, sign)
    H = _G["H"]
    ky = j / nk
    out = np.empty(nk)
    for i in range(nk):
        ev = np.linalg.eigvalsh(H(np.array([i / nk, ky, 0.0])))
        out[i] = ev[112] - ev[111]
    return j, out


def main():
    hw, af, sign, nk = 8.0, 0.39, 1, 61
    outdir = os.path.join(REPO, "outputs", "MAT_A", "round4_2026-12-25")
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    g = np.empty((nk, nk))
    with Pool(8, initializer=_init) as pool:
        # one item per worker initially builds H, then streams rows
        for j, row in pool.imap_unordered(_row, [(hw, af, sign, nk, j)
                                                 for j in range(nk)]):
            g[j] = row
    np.savez(os.path.join(outdir, "gapmap_hw8_af0.39_nk61.npz"),
             gap=g, hw=hw, af=af, sign=sign, nk=nk)
    print("gapmap saved, min %.2f meV, elapsed %.0fs" %
          (g.min() * 1000, time.time() - t0))


if __name__ == "__main__":
    main()
