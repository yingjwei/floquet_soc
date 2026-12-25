# -*- coding: utf-8 -*-
"""van Vleck Floquet band structure of VW2N3 (WVN) near E_F.

For each (hbar*omega, A_F) the light-dressed effective Hamiltonian
H_eff(k) (``cached_van_vleck_hamiltonian``, nq=2, analytic Bessel phases)
is diagonalised along

  (i)  the high-symmetry path G-X-S-Y-G of ``configs/vw2n3.json``, and
  (ii) the cut kx = 0.918, ky = 0.30..0.90, which passes through the
       driven direct-gap minimum of the hw = 8 eV branch;

the static Wannier bands are evaluated on the same paths.

Outputs (``outputs/WVN/round4_2026-12-25/bands/``):
  bands_static.npz, bands_hw8.00_AF0.300.npz, ..., bands_meta.json
Each npz holds: k (N,2), s (N,), E (N,156) [eV, Wannier zero = DFT E_F],
kcut (M,2), scut (M,), Ecut (M,156), ticks, labels, meta.

Usage:
  python tools/wvn_floquet_bands.py --jobs 5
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

NW = 156
NSEG = 40
CUT_KX = 0.918
CUT_KY = (0.30, 0.90)
NCUT = 121
DEFAULT_POINTS = [(8.0, 0.30), (8.0, 0.36), (8.0, 0.39), (8.0, 0.42),
                  (1.5, 0.20)]
_G = {}


def _init():
    from floquet_soc.core.model_factory import build_model, load_config
    cfg = load_config(os.path.join(REPO, "configs", "vw2n3.json"))
    _G["cfg"] = cfg
    _G["model"] = build_model(cfg)


def _paths(cfg):
    """(i) G-X-S-Y-G path and (ii) local cut through the gap minimum."""
    verts = [(str(lab), np.asarray(k, float)[:2]) for lab, k in cfg["kpath"]]
    ks, ss, ticks, labels = [], [], [], []
    d = 0.0
    for i in range(len(verts) - 1):
        a, b = verts[i][1], verts[i + 1][1]
        seg = float(np.linalg.norm(b - a))
        ticks.append(d)
        labels.append(verts[i][0])
        for j in range(NSEG):
            t = j / NSEG
            ks.append(a + (b - a) * t)
            ss.append(d + seg * t)
        d += seg
    ticks.append(d)
    labels.append(verts[-1][0])
    ks = np.asarray(ks)
    ky = np.linspace(CUT_KY[0], CUT_KY[1], NCUT)
    kcut = np.column_stack([np.full(NCUT, CUT_KX), ky])
    scut = ky - CUT_KY[0]
    return (ks, np.asarray(ss), np.asarray(ticks), labels,
            kcut, scut)


def _eig_along(H, k2):
    E = np.empty((len(k2), NW))
    for i, (kx, ky) in enumerate(k2):
        E[i] = np.linalg.eigvalsh(H([kx, ky, 0.0]))
    return E


def _work(item):
    hw, af = item
    t0 = time.perf_counter()
    model = _G["model"]
    (ks, ss, ticks, labels, kcut, scut) = _paths(_G["cfg"])
    if hw is None:
        tag = "static"
        E = model.static_bands(np.column_stack([ks, np.zeros(len(ks))]))
        Ecut = model.static_bands(np.column_stack([kcut,
                                                   np.zeros(len(kcut))]))
        t_build = 0.0
    else:
        from floquet_soc.drives.peierls import Drive
        from floquet_soc.mnosp.van_vleck import cached_van_vleck_hamiltonian
        d = Drive(hw=hw, gamma=0.0, a_ref=1.0, amplitude=af,
                  polarization="circular", sign=+1)
        H = cached_van_vleck_hamiltonian(model, d, nq=2, n_step=400,
                                         analytic=True)
        t_build = time.perf_counter() - t0
        E = _eig_along(H, ks)
        Ecut = _eig_along(H, kcut)
        tag = "hw%.2f_AF%.3f" % (hw, af)
    meta = dict(
        tag=tag, hw=hw, af=af, sign=1, nq=2, n_step=400, nocc=112,
        fermi_ev=float(_G["cfg"]["fermi_ev"]),
        direct_gap_path_min_meV=float(np.min(E[:, 112] - E[:, 111]) * 1000),
        direct_gap_cut_min_meV=float(np.min(Ecut[:, 112] - Ecut[:, 111]) * 1000),
        cut_kmin=[float(kcut[int(np.argmin(Ecut[:, 112] - Ecut[:, 111])), 0]),
                  float(kcut[int(np.argmin(Ecut[:, 112] - Ecut[:, 111])), 1])],
        t_build_s=round(t_build, 1),
        t_total_s=round(time.perf_counter() - t0, 1))
    return tag, dict(k=ks, s=ss, E=E, kcut=kcut, scut=scut, Ecut=Ecut,
                     ticks=ticks, labels=np.asarray(labels),
                     meta=np.asarray(json.dumps(meta)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--out", type=str,
                    default="outputs/WVN/round4_2026-12-25/bands")
    args = ap.parse_args()
    out = os.path.join(REPO, args.out)
    os.makedirs(out, exist_ok=True)
    items = [(None, None)] + list(DEFAULT_POINTS)
    t0 = time.perf_counter()
    if args.jobs <= 1:
        _init()
        it = map(_work, items)
        pool = None
    else:
        pool = Pool(min(args.jobs, len(items)), initializer=_init)
        it = pool.imap_unordered(_work, items)
    metas = []
    for tag, data in it:
        fn = os.path.join(out, "bands_%s.npz" % tag)
        np.savez_compressed(fn, **data)
        m = json.loads(str(data["meta"]))
        metas.append(m)
        print("%-18s gap_path=%6.2f meV  gap_cut=%6.2f meV @ (%.3f,%.3f)  "
              "[%.0fs]" % (tag, m["direct_gap_path_min_meV"],
                           m["direct_gap_cut_min_meV"], m["cut_kmin"][0],
                           m["cut_kmin"][1], m["t_total_s"]), flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    metas.sort(key=lambda m: (m["hw"] is not None, m["hw"] or 0.0,
                              m["af"] or 0.0))
    with open(os.path.join(out, "bands_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(dict(points=metas, total_s=round(time.perf_counter() - t0, 1)),
                  f, indent=1)
    print("saved", out, "elapsed %.0fs" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
