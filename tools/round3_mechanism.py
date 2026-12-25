# -*- coding: utf-8 -*-
"""Round-3: mechanism of the C = 1 -> 2 transition between A_F = 0.56 and 0.60.

Pipeline (all right-handed circular drive, hw = 8 eV, nq = 2, n_step = 400):

1. Fine 1-D scan of A_F in [0.584, 0.590] with a continuous 2-D gap
   minimisation in (k1, k2) -> locates the closure A_F*, k*.
2. Character of the two frontier bands (10, 11) at k* as A_F moves across the
   closure: energy, <Sz> = (N_up - N_down)/2 and Bi-p / Sb-p / Sb-d weights
   (Wannier ordering: Bi s,px,py,pz + Sb s,px,py,pz,dxy,dyz,dz2,dxz,dx2-y2,
   spin-up block 0..12, spin-down block 13..25).
3. Kubo Berry curvature maps on a 81x81 BZ grid at A_F = 0.56, 0.58, 0.60
   (exported effective hr for 0.56 / 0.60; 0.58 exported into mechanism/)
   -> Delta Omega = Omega(0.60) - Omega(0.56), radial flux capture.
4. Zoom dispersion through k* at A_F = 0.56, A_F*, 0.60 with <Sz> colouring
   data for the band-inversion figure.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from floquet_soc.core.wannier import read_hr  # noqa: E402

CFG = os.path.join(REPO, "configs", "bisb_prb109.json")
HW, NQ, NSTEP, SIGN = 8.0, 2, 400, +1
NOCC = 10
_CACHE = {}


def get_H(af):
    key = round(float(af), 6)
    if key not in _CACHE:
        from floquet_soc.core.model_factory import build_model, load_config
        from floquet_soc.drives.peierls import Drive
        from floquet_soc.mnosp.van_vleck import cached_van_vleck_hamiltonian
        model = build_model(load_config(CFG))
        d = Drive(hw=HW, gamma=0.0, a_ref=1.0, amplitude=key,
                  polarization="circular", sign=SIGN)
        _CACHE[key] = cached_van_vleck_hamiltonian(model, d, nq=NQ,
                                                   n_step=NSTEP)
    return _CACHE[key]


def gap_at(H, kxy):
    ev = np.linalg.eigvalsh(H([kxy[0], kxy[1], 0.0]))
    return float(ev[NOCC] - ev[NOCC - 1])


def gap_task(args):
    af, nk, seed_k = args
    from floquet_soc.observables.topology import mesh2d
    H = get_H(af)
    t0 = time.time()
    kp = mesh2d((nk, nk))
    seed = np.asarray(seed_k, float)
    best = (1e9, None)
    starts = [seed] if seed_k is not None else []
    # add low-gap mesh points away from the seed as extra starts
    g = np.array([gap_at(H, k[:2]) for k in kp])
    for i in np.argsort(g):
        kk = kp[i][:2]
        if all(np.linalg.norm(kk - s) > 0.02 for s in starts):
            starts.append(kk)
        if len(starts) >= 4:
            break
    for s in starts:
        r = minimize(lambda x: gap_at(H, x), s, method="Nelder-Mead",
                     options=dict(xatol=1e-7, fatol=1e-10, maxiter=240,
                                  adaptive=True))
        if r.fun < best[0]:
            best = (float(r.fun), r.x)
    return dict(AF=round(af, 5), gap_mev=best[0] * 1000.0,
                k1=float(best[1][0]), k2=float(best[1][1]),
                elapsed_s=round(time.time() - t0, 1))


# ------------------------------------------------------------------ characters
GROUPS = dict(
    Bi_s=[0, 13],
    Bi_p=[1, 2, 3, 14, 15, 16],
    Sb_s=[4, 17],
    Sb_p=[5, 6, 7, 18, 19, 20],
    Sb_d=[8, 9, 10, 11, 12, 21, 22, 23, 24, 25])
UP = list(range(13))
DN = list(range(13, 26))


def band_char(H, k):
    ev, vec = np.linalg.eigh(H([k[0], k[1], 0.0]))
    out = {}
    for ib in (NOCC - 1, NOCC):
        v = vec[:, ib]
        w = {name: float(np.sum(np.abs(v[idx]) ** 2))
             for name, idx in GROUPS.items()}
        w["Sz"] = 0.5 * (float(np.sum(np.abs(v[UP]) ** 2))
                         - float(np.sum(np.abs(v[DN]) ** 2)))
        w["E"] = float(ev[ib])
        out[ib + 1] = w
    return out


def find_closure(outdir):
    afs = [round(0.584 + 0.00025 * i, 5) for i in range(25)]
    with Pool(8) as pool:
        rows = pool.map(gap_task, [(a, 16, (-0.02, 0.028)) for a in afs])
    path = os.path.join(outdir, "gapfine_closure.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in sorted(rows, key=lambda z: z["AF"]):
            w.writerow(r)
    rows.sort(key=lambda z: z["AF"])
    af = np.array([r["AF"] for r in rows])
    gp = np.array([r["gap_mev"] for r in rows])
    i0 = int(np.argmin(gp))
    # quadratic fit of gap around the minimum (V-shape fit would also work;
    # here the minimum is smooth because the gap is |E11-E10| of a Dirac pair)
    sl = slice(max(0, i0 - 3), min(len(af), i0 + 4))
    c = np.polyfit(af[sl], gp[sl], 2)
    af_star = float(-c[1] / (2 * c[0]))
    gap_star = float(np.polyval(c, af_star))
    k_star = [rows[i0]["k1"], rows[i0]["k2"]]
    for r in rows:
        print("AF=%.5f gap=%7.4f meV k=(%.4f, %.4f)" %
              (r["AF"], r["gap_mev"], r["k1"], r["k2"]))
    print("closure fit: A_F* = %.5f  residual gap = %.4f meV  k*=(%.4f, %.4f)"
          % (af_star, gap_star, k_star[0], k_star[1]))
    return dict(af_star=af_star, gap_residual_mev=gap_star, k_star=k_star,
                scan_min=rows[i0], csv=path)


# ----------------------------------------------------------- berries and zoom
def kubo_map(hr_path, model, nk=81, chunk=600):
    from floquet_soc.observables.topology import _kubo_sum
    hr = read_hr(hr_path)
    R = hr["R"].astype(float)
    H = hr["H"] / hr["ndegen"][:, None, None]
    nw = hr["num_wann"]
    Hflat = H.reshape(len(R), nw * nw)
    LAT = np.asarray(model.lattice, float)
    B = 2 * np.pi * np.linalg.inv(LAT).T
    B2 = B[:2, :2]
    Binv = np.linalg.inv(B2)
    tau_frac = np.asarray(model.tau, float) @ np.linalg.inv(LAT)
    ax = -0.5 + np.arange(nk) / nk
    kf = np.array([[k1, k2] for k1 in ax for k2 in ax])
    # one octant of the grid runs from -0.5 to 0.5-1/nk: shifted mesh,
    # evaluates at cell centres (uniform periodic grid, no duplicate point)
    omega = np.zeros(len(kf))
    gap = np.zeros(len(kf))
    for s in range(0, len(kf), chunk):
        kk = kf[s:s + chunk]
        pref = np.exp(2j * np.pi * (kk @ R[:, :2].T))
        Hgrid = (pref @ Hflat).reshape(-1, nw, nw)
        Vx = (2j * np.pi * ((pref * (R[:, :2] @ Binv[:, 0])[None, :])
                            @ Hflat)).reshape(-1, nw, nw)
        Vy = (2j * np.pi * ((pref * (R[:, :2] @ Binv[:, 1])[None, :])
                            @ Hflat)).reshape(-1, nw, nw)
        for V, col in ((Vx, 0), (Vy, 1)):
            tip = tau_frac[:, :2] @ Binv[:, col]
            V += 2j * np.pi * Hgrid * (tip[None, None, :]
                                       - tip[None, :, None])
        for i in range(len(kk)):
            ev, vec = np.linalg.eigh(Hgrid[i])
            omega[s + i] = _kubo_sum(ev, vec, Vx[i], Vy[i])[:NOCC].sum()
            gap[s + i] = ev[NOCC] - ev[NOCC - 1]
    omega = omega.reshape(nk, nk)
    gap = gap.reshape(nk, nk)
    kcart = (kf @ B2).reshape(nk, nk, 2)
    area_bz = abs(np.linalg.det(B2))
    return dict(omega=omega, gap=gap, kcart=kcart, ax=ax,
                kfrac=kf, area_bz=area_bz,
                chern_grid=float(omega.mean() * area_bz / (2 * np.pi)))


def zoom_path(model, k_star, afs, dvec=(0.0, 0.14), npt=141):
    ts = np.linspace(-1, 1, npt)
    kpts = np.array([[k_star[0] + t * dvec[0], k_star[1] + t * dvec[1],
                      0.0] for t in ts])
    evs = np.zeros((len(afs), npt, 7))     # bands 7..13 (1-based)
    szs = np.zeros((len(afs), npt, 7))
    for ia, af in enumerate(afs):
        H = get_H(af)
        for i, k in enumerate(kpts):
            ev, vec = np.linalg.eigh(H(k))
            evs[ia, i] = ev[6:13]
            v = vec[:, 6:13]
            szs[ia, i] = 0.5 * (np.sum(np.abs(v[UP]) ** 2, axis=0)
                                - np.sum(np.abs(v[DN]) ** 2, axis=0))
    # cartesian arc length relative to k*
    B = 2 * np.pi * np.linalg.inv(np.asarray(model.lattice, float)).T
    kc = kpts[:, :2] @ B[:2, :2]
    kc0 = np.array(k_star) @ B[:2, :2]
    dlen = np.linalg.norm(kc - kc0, axis=1) * np.sign(ts)
    return kpts, dlen, evs, szs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        REPO, "outputs", "BiSb", "round3_2026-12-25", "mechanism"))
    ap.add_argument("--root", default=os.path.join(
        REPO, "outputs", "BiSb", "round3_2026-12-25"))
    ap.add_argument("--nk", type=int, default=81)
    ap.add_argument("--skip-closure", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from floquet_soc.core.model_factory import build_model, load_config
    model = build_model(load_config(CFG))

    # 1. closure
    t0 = time.time()
    cpath = os.path.join(args.out, "closure.json")
    if args.skip_closure and os.path.exists(cpath):
        closure = json.load(open(cpath, encoding="utf-8"))
    else:
        closure = find_closure(args.out)
        json.dump(closure, open(cpath, "w", encoding="utf-8"), indent=2)
    k_star = closure["k_star"]
    print("closure done in %.0fs: %s" % (time.time() - t0, closure),
          flush=True)

    # 2. characters across the closure at k*
    afs_char = [0.54, 0.56, 0.575, 0.58, 0.584, 0.586, 0.588, 0.59, 0.595,
                0.60]
    rows = []
    for af in afs_char:
        H = get_H(af)
        ch = band_char(H, k_star)
        row = dict(AF=af)
        for b in (10, 11):
            for key in ("E", "Sz", "Bi_s", "Bi_p", "Sb_s", "Sb_p", "Sb_d"):
                row["b%d_%s" % (b, key)] = round(ch[b][key], 6)
        rows.append(row)
    cpath2 = os.path.join(args.out, "characters_vs_af.csv")
    with open(cpath2, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("characters saved ->", cpath2, flush=True)

    # 3. Berry curvature maps at 0.56, 0.58, 0.60
    hr_paths = {
        0.56: os.path.join(args.root, "AF0.56_right", "effective_hr.dat"),
        0.60: os.path.join(args.root, "AF0.60_right", "effective_hr.dat")}
    hr58 = os.path.join(args.out, "AF0.58_right", "effective_hr.dat")
    if not os.path.exists(hr58):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import round3_export as r3e
        r3e.run_export(0.58, args.out)
    hr_paths[0.58] = hr58
    maps = {}
    for af in (0.56, 0.58, 0.60):
        t1 = time.time()
        m = kubo_map(hr_paths[af], model, nk=args.nk)
        maps[af] = m
        print("berry map AF=%.2f  grid C=%.4f  gapmin=%.4f eV  (%.0fs)" %
              (af, m["chern_grid"], m["gap"].min(), time.time() - t1),
              flush=True)
    ax = maps[0.60]["ax"]
    # local massive-Dirac scaling at k*: Omega(k*) * gap(k*)^2 and sign flip
    from floquet_soc.observables.topology import _kubo_sum
    B2 = (2 * np.pi * np.linalg.inv(
        np.asarray(model.lattice, float)).T)[:2, :2]
    Binv = np.linalg.inv(B2)
    mass_scan = []
    for af in (0.54, 0.56, 0.575, 0.58, 0.582, 0.585, 0.588, 0.591, 0.595,
               0.60):
        H = get_H(af)
        k = np.array([k_star[0], k_star[1], 0.0])
        ev, vec = np.linalg.eigh(H(k))
        dk = 1e-4
        kc = k[:2] @ B2

        def Hc(kcart):
            kf = np.asarray(kcart) @ Binv
            return H([kf[0], kf[1], 0.0])
        vx = (Hc(kc + [dk, 0]) - Hc(kc - [dk, 0])) / (2 * dk)
        vy = (Hc(kc + [0, dk]) - Hc(kc - [0, dk])) / (2 * dk)
        w = _kubo_sum(ev, vec, vx, vy)[:NOCC].sum()
        gap = float(ev[NOCC] - ev[NOCC - 1])
        mass_scan.append(dict(AF=af, gap_ev=gap,
                              omega_kstar=float(w),
                              omega_times_gap2=float(w * gap ** 2)))
    # power-law fit |Omega| ~ gap^p over points with gap < 0.05 eV
    fit_pts = [m for m in mass_scan if 0.0005 < m["gap_ev"] < 0.03]
    lx = np.log([m["gap_ev"] for m in fit_pts])
    ly = np.log([abs(m["omega_kstar"]) for m in fit_pts])
    slope = float(np.polyfit(lx, ly, 1)[0])
    # sign change bracketed between last negative and first positive AF
    neg = [m for m in mass_scan if m["omega_kstar"] < 0]
    pos = [m for m in mass_scan if m["omega_kstar"] > 0]
    sign_flip = None
    if neg and pos:
        a0 = max(neg, key=lambda m: m["AF"])["AF"]
        a1 = min(pos, key=lambda m: m["AF"])["AF"]
        sign_flip = [a0, a1]

    np.savez_compressed(
        os.path.join(args.out, "mechanism_maps.npz"),
        ax=ax,
        omega_056=maps[0.56]["omega"], omega_058=maps[0.58]["omega"],
        omega_060=maps[0.60]["omega"],
        gap_056=maps[0.56]["gap"], gap_058=maps[0.58]["gap"],
        gap_060=maps[0.60]["gap"],
        kcart_056=maps[0.56]["kcart"])
    mech = dict(
        closure=closure,
        berry_maps={("%.2f" % af): dict(
            nk=args.nk, chern_grid=maps[af]["chern_grid"],
            note="raw curvature sum is strongly under-converged where the "
                 "hotspot width shrinks; the integer Chern is taken from "
                 "FHS plaquettes / Wilson loop (61, 72 and 120 grids) and WT",
            omega_max_abs=float(np.abs(maps[af]["omega"]).max()),
            gap_min_ev=float(maps[af]["gap"].min())) for af in maps},
        mass_signature=dict(
            formula="Omega_z(k*) * gap(k*)^2 is constant with sign = "
                    "mass term sign of the k* Dirac pair",
            points=mass_scan,
            log_slope_omega_vs_gap=slope,
            sign_flip_bracket=sign_flip),
        characters_csv=cpath2,
        note="C changes 1 -> 2 through a direct closure of bands 10/11 at "
             "k*; Omega(k*) flips sign there, adding +1/2 + 1/2 = +1")
    json.dump(mech, open(os.path.join(args.out, "mechanism.json"), "w",
                         encoding="utf-8"), indent=2)
    print("mass signature: log-slope=%.2f  sign flip between AF=%s  "
          "Omega*gap^2=%.3f/%.3f" % (
              slope, sign_flip,
              np.mean([m["omega_times_gap2"] for m in mass_scan
                       if m["omega_kstar"] < 0 and m["gap_ev"] < 0.05]),
              np.mean([m["omega_times_gap2"] for m in mass_scan
                       if m["omega_kstar"] > 0 and m["gap_ev"] < 0.05])),
          flush=True)

    # 4. zoom dispersion through k*
    afs_zoom = [0.56, round(closure["af_star"], 5), 0.60]
    kpts, dlen, evs, szs = zoom_path(model, k_star, afs_zoom)
    np.savez_compressed(
        os.path.join(args.out, "band_zoom.npz"),
        kpts=kpts, dlen=dlen, afs=np.array(afs_zoom),
        evs=evs, szs=szs, k_star=np.array(k_star),
        bands=np.arange(7, 14))
    print("zoom path saved; total %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
