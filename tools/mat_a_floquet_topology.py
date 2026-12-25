"""Floquet topology probe for MAT_A (MAT_A): streaming FHS Chern number.

For each (hw, A_F) the second-order van Vleck Hamiltonian (analytic Bessel
phases, including Wannier-centre displacements) is diagonalised on an nk x nk
mesh and the Chern number of the 112 occupied bands is computed with the
Fukui-Hatsugai-Suzuki plaquette formula, streaming row by row (low memory).
Diagnostics: max |plaquette phase| (deg) and the minimum direct gap on the
mesh -- a plaquette phase near 180 deg means the mesh is under-resolved.

Usage:
  python tools/mat_a_floquet_topology.py --hw 1.5 --af 0.1,0.2,0.3 --nk 21 --jobs 4
Output: outputs/MAT_A/round4_2026-12-25/topology_fhs.json
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

NOCC = 112
_G = {}


def _init():
    from floquet_soc.core.model_factory import build_model, load_config
    cfg = load_config(os.path.join(REPO, "configs", "mat_a.json"))
    _G["model"] = build_model(cfg)


def fhs_stream(H, nk, nocc=NOCC):
    """y-major FHS Chern + min direct gap + plaquette diagnostics."""
    rows = []
    gmin = 1e9
    nw = H(np.zeros(3)).shape[0]
    kg = (0.0, 0.0)
    for j in range(nk):
        ky = j / nk
        V = np.empty((nk, nw, nocc), complex)
        for i in range(nk):
            kx = i / nk
            ev, vec = np.linalg.eigh(H(np.array([kx, ky, 0.0])))
            g = ev[nocc] - ev[nocc - 1]
            if g < gmin:
                gmin, kg = float(g), (kx, ky)
            V[i] = vec[:, :nocc]
        rows.append(V)
    total = 0.0
    maxphi = 0.0
    for j in range(nk):
        A = rows[j]
        B = rows[(j + 1) % nk]
        # Links: U1=<i,j|i+1,j>, U2=<i+1,j|i+1,j+1>,
        #        U1'=<i,j+1|i+1,j+1>, U2'=<i,j|i,j+1>.
        # phi = arg det(U1 U2 U1'^-1 U2'^-1)
        #     = arg [ det(U1) det(U2) / (det(U1') det(U2')) ].
        for i in range(nk):
            ip = (i + 1) % nk
            d1 = np.linalg.det(A[i].conj().T @ A[ip])
            d2 = np.linalg.det(A[ip].conj().T @ B[ip])
            d1p = np.linalg.det(B[i].conj().T @ B[ip])
            d2p = np.linalg.det(A[i].conj().T @ B[i])
            phi = np.angle(d1 * d2 / (d1p * d2p))
            total += phi
            a = abs(phi)
            if a > maxphi:
                maxphi = a
    # Package convention (same sign as tiered.fhs_chern / BiSb AF=0.56 -> +1)
    return dict(chern=float(-total / (2 * np.pi)),
                max_plaq_deg=float(np.degrees(maxphi)),
                min_gap_meV=float(gmin * 1000),
                gap_k=[float(kg[0]), float(kg[1])])


def _work(item):
    hw, af, sign, nk, nq = item
    t0 = time.perf_counter()
    from floquet_soc.drives.peierls import Drive
    from floquet_soc.mnosp.van_vleck import cached_van_vleck_hamiltonian
    m = _G["model"]
    d = Drive(hw=hw, gamma=0.0, a_ref=1.0, amplitude=af,
              polarization="circular", sign=sign)
    H = cached_van_vleck_hamiltonian(m, d, nq=nq, n_step=400, analytic=True)
    res = fhs_stream(H, nk)
    res.update(hw=hw, af=af, sign=sign, nk=nk, nq=nq,
               elapsed_s=round(time.perf_counter() - t0, 1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hw", type=str, required=True)
    ap.add_argument("--af", type=str, required=True)
    ap.add_argument("--nk", type=str, default="21")
    ap.add_argument("--nq", type=str, default="2")
    ap.add_argument("--sign", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=str,
                    default="outputs/MAT_A/round4_2026-12-25/topology_fhs.json")
    args = ap.parse_args()
    hws = [float(x) for x in args.hw.split(",")]
    afs = [float(x) for x in args.af.split(",")]
    nks = [int(x) for x in str(args.nk).split(",")]
    nqs = [int(x) for x in str(args.nq).split(",")]
    items = [(hw, af, args.sign, nk, nq) for hw in hws for af in afs for nk in nks for nq in nqs]
    rows = []
    if args.jobs <= 1:
        _init(); it = map(_work, items)
    else:
        pool = Pool(args.jobs, initializer=_init); it = pool.imap_unordered(_work, items)
    for r in it:
        rows.append(r)
        print("hw=%.2f AF=%.2f nk=%d  C=%+.3f  maxplaq=%5.1f deg  "
              "mingap=%6.2f meV  [%.0fs]" %
              (r["hw"], r["af"], r["nk"], r["chern"], r["max_plaq_deg"],
               r["min_gap_meV"], r["elapsed_s"]), flush=True)
    if args.jobs > 1:
        pool.close(); pool.join()
    rows.sort(key=lambda r: (r["hw"], r["af"]))
    out = os.path.join(REPO, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dict(nocc=NOCC, rows=rows), f, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
