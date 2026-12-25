# -*- coding: utf-8 -*-
"""Round-3: parse WannierTools outputs and compare with the Python package.

Every field directory ``outputs/BiSb/round3_2026-12-25/AF*_right`` holds

  effective_hr.dat, wt.in, wt_slab/wt.in, bands.dat, bands.png,
  wt.in outputs  : bulkek.dat, wcc.dat, Berrycurvature.dat
  slab outputs   : wt_slab/slabek.dat

This script recomputes the same quantities from the *exported* hr file with
the package's own routines (independent Fourier sum, FHS plaquettes, Kubo
curvature, layer-resolved ribbon) and writes ``comparison.json`` plus
``wt_compare_data.npz`` next to the WT outputs.

Conventions
-----------
* WT energies are E - E_FERMI (bulkek.dat / slabek.dat); the Python reference
  uses absolute E, so the comparison reports the fitted constant offset.
* WT ``Berrycurvature.dat`` columns: 1-3 k_cart, 4-6 k'_cart, then four
  (Omega_x, Omega_y, Omega_z) triplets:
    cols 7-9   sum over 1..NumOccupied bands  <- compared with Kubo
    cols 10-12 value at the NumOccupied-th band
    cols 13-15 sum below the Fermi level (Fermi-smeared)
    cols 16-18 value at the Fermi level
* WT velocity operator is the atomic-gauge derivative
  v_a = 2pi i sum_R (R + tau_j - tau_i).c_a e^{i k.R} H(R), i.e. a Cartesian
  k-derivative.  The package's ``velocity_ops`` differentiates w.r.t.
  *fractional* k, which differs by the metric factor B (2pi/a); the
  comparison therefore uses Cartesian k derivatives on both sides.
* WT ``wcc.dat`` column 3 is sum_i nu_i mod 1; its unwrapped drift along the
  Wilson-loop direction satisfies  d(sum nu)/dk = -C.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from floquet_soc.core.wannier import read_hr  # noqa: E402

NOCC = 10
EF_DEFAULT = -1.5697


def load_hr_arrays(path):
    hr = read_hr(path)
    R = hr["R"].astype(float)
    H = hr["H"] / hr["ndegen"][:, None, None]
    return hr["num_wann"], R, H


def hk_factory(R, H):
    def hk(k):
        pref = np.exp(2j * np.pi * (R @ np.asarray(k, float).reshape(3)))
        return np.einsum("r,rnm->nm", pref, H)
    return hk


def load_bulkek(path, nw=26, nseg=3, nk=61):
    lines = open(path, encoding="utf-8").read().splitlines()
    dat = np.array([list(map(float, l.split())) for l in lines
                    if l.strip() and not l.strip().startswith("#")])
    ncol = dat.shape[1]
    klen = dat[:nseg * nk, 0]
    E = dat[:, 1].reshape(nw, nseg, nk)
    return klen, E


def parse_wcc(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    dat = np.array([list(map(float, l.split())) for l in lines
                    if l.strip() and not l.strip().startswith("#")])
    k = dat[:, 0]
    largest = dat[:, 1]
    S = dat[:, 2]
    nu = dat[:, 3:]
    dS = np.diff(S)
    drift = float(np.sum(dS - np.round(dS)))
    # per-branch tracking (crossings of 0/1 are counted by wrapping)
    dnu = np.diff(nu, axis=0)
    per_branch = np.sum(dnu - np.round(dnu), axis=0)
    return dict(k=k, largest_gap=largest, sum_wcc=S, wcc=nu,
                drift=drift, chern_wt=float(-round(drift, 3)),
                per_branch=[float(v) for v in per_branch],
                n_points=int(len(k)))


def parse_berry(path):
    dat = np.loadtxt(path)
    kx, ky = dat[:, 0], dat[:, 1]
    return dict(kx=kx, ky=ky,
                omega_sum_occ=dat[:, 8],
                omega_band_occ=dat[:, 11],
                omega_below_ef=dat[:, 14],
                omega_at_ef=dat[:, 17])


def load_slab(path, nslab=30, nw=26):
    lines = open(path, encoding="utf-8").read().splitlines()
    dat = np.array([list(map(float, l.split())) for l in lines
                    if l.strip() and not l.strip().startswith("#")])
    k = dat[:, 0]
    ks = np.unique(k)
    nk = len(ks)
    nst = len(dat) // nk
    E = dat[:, 1].reshape(nst, nk)
    BS = dat[:, 2].reshape(nst, nk)
    TS = dat[:, 3].reshape(nst, nk)
    return ks, E, BS, TS


def compare_one(field_dir, cfg_path="configs/bisb_prb109.json"):
    t0 = time.time()
    meta = json.load(open(os.path.join(field_dir, "input.json"),
                          encoding="utf-8"))
    val = json.load(open(os.path.join(field_dir, "validation.json"),
                         encoding="utf-8"))
    af = float(meta["af"])
    nw, R, H = load_hr_arrays(os.path.join(field_dir, "effective_hr.dat"))
    hk = hk_factory(R, H)

    from floquet_soc.core.model_factory import build_model, load_config
    cfg = load_config(os.path.join(REPO, cfg_path))
    model = build_model(cfg)
    LAT = np.asarray(model.lattice, float)
    B = 2 * np.pi * np.linalg.inv(LAT).T
    B2 = B[:2, :2]
    Binv = np.linalg.inv(B2)
    area_bz = abs(np.linalg.det(B2))          # (2pi)^2 / A_cell
    etot = 0.0

    # ---------------------------------------------------------- 1) bulk bands
    klen_wt, E_wt = load_bulkek(os.path.join(field_dir, "bulkek.dat"))
    nodes = [(0.3333333333, 0.3333333333), (0.5, 0.0),
             (0.0, 0.0), (0.3333333333, 0.3333333333)]
    nseg, nk = 3, 61
    kfrac = []
    for s in range(nseg):
        k0 = np.array(nodes[s])
        k1 = np.array(nodes[s + 1])
        seg = klen_wt[s * nk:(s + 1) * nk]
        # linear in arc length along each segment; rescale to [0,1]
        t = (seg - seg[0]) / (seg[-1] - seg[0])
        kfrac.append(k0[None, :] + t[:, None] * (k1 - k0)[None, :])
    kfrac = np.vstack(kfrac)                   # (183, 2)
    E_py = np.zeros((nseg * nk, nw))
    for i, k in enumerate(kfrac):
        E_py[i] = np.linalg.eigvalsh(hk([k[0], k[1], 0.0]))
    E_wt_sorted = np.sort(E_wt.reshape(nw, nseg * nk).T, axis=1)
    diff = E_wt_sorted - E_py
    offset = float(np.median(diff))
    band_resid = diff - offset
    bands_cmp = dict(
        n_points=int(len(kfrac)),
        offset_wt_minus_py_ev=offset,
        expected_offset_minus_ef=-float(EF_DEFAULT),
        offset_abs_error=abs(offset + float(EF_DEFAULT)),
        max_abs_diff_ev=float(np.abs(band_resid).max()),
        rms_diff_ev=float(np.sqrt(np.mean(band_resid ** 2))),
        note="WT prints E - E_FERMI; offset should equal -E_FERMI")

    # ------------------------------------- 2) WCC / Chern from Wilson loop
    wcc = parse_wcc(os.path.join(field_dir, "wcc.dat"))

    # ----------------------------------- 3) Berry curvature grid + FHS + Kubo
    ber = parse_berry(os.path.join(field_dir, "Berrycurvature.dat"))
    nkgrid = 61
    # row = kx index, col = ky index (WT writes kx outer, ky inner)
    kxfrac = np.repeat((-0.5 + np.arange(nkgrid) / (nkgrid - 1)), nkgrid)
    kyfrac = np.tile((-0.5 + np.arange(nkgrid) / (nkgrid - 1)), nkgrid)
    kfrac_grid = np.stack([kxfrac, kyfrac], axis=1)
    kcart_grid = kfrac_grid @ B2
    grid_err = float(max(np.abs(kcart_grid[:, 0] - ber["kx"]).max(),
                         np.abs(kcart_grid[:, 1] - ber["ky"]).max()))

    # vectorised H(k) and Cartesian velocities on the 61x61 grid
    pref = np.exp(2j * np.pi * (kfrac_grid @ R[:, :2].T))    # (3721, nrpts)
    Hflat = H.reshape(len(R), nw * nw)
    Hgrid = (pref @ Hflat).reshape(-1, nw, nw)
    Vx = (2j * np.pi * ((pref * (R[:, :2] @ Binv[:, 0])[None, :]) @ Hflat)
          ).reshape(-1, nw, nw)
    Vy = (2j * np.pi * ((pref * (R[:, :2] @ Binv[:, 1])[None, :]) @ Hflat)
          ).reshape(-1, nw, nw)
    # atomic-gauge intracell position term i[H(k), tau] (tau in fractional
    # coordinates, contracted with the Cartesian metric Binv), identical to
    # WannierTools' dHdk_atomicgauge
    tau_frac = np.asarray(model.tau, float) @ np.linalg.inv(LAT)
    for V, col in ((Vx, 0), (Vy, 1)):
        tip = tau_frac[:, :2] @ Binv[:, col]
        V += 2j * np.pi * Hgrid * (tip[None, None, :] - tip[None, :, None])
    evals = np.zeros((len(kfrac_grid), nw))
    evecs_full = np.zeros((len(kfrac_grid), nw, nw), complex)
    for i in range(len(kfrac_grid)):
        ev, vec = np.linalg.eigh(Hgrid[i])
        evals[i] = ev
        evecs_full[i] = vec
    evecs = evecs_full[:, :, :NOCC]
    # Kubo curvature: total occupied Berry curvature Omega_z(k)
    from floquet_soc.observables.topology import _kubo_sum
    omega_kubo = np.zeros(len(kfrac_grid))
    for i in range(len(kfrac_grid)):
        w = _kubo_sum(evals[i], evecs_full[i], Vx[i], Vy[i])
        omega_kubo[i] = w[:NOCC].sum()
    omega_wt = ber["omega_sum_occ"]
    corr = float(np.corrcoef(omega_kubo, omega_wt)[0, 1])
    slope = float(np.dot(omega_kubo, omega_wt) / np.dot(omega_kubo, omega_kubo))
    rel_l2 = float(np.linalg.norm(omega_kubo - omega_wt) /
                   np.linalg.norm(omega_wt))
    finite = evals[:, NOCC] - evals[:, NOCC - 1]
    gap_min_grid = float(finite.min())
    # FHS plaquette Chern on the same grid (61 points incl. duplicate endpoint)
    U = evecs.reshape(nkgrid, nkgrid, nw, NOCC).transpose(1, 0, 2, 3)  # (ky, kx)
    Ub = np.roll(U, -1, axis=1)
    Uc = np.roll(np.roll(U, -1, axis=0), -1, axis=1)
    Ud = np.roll(U, -1, axis=0)
    L1 = np.einsum("ijkl,ijkm->ijlm", U.conj(), Ub)
    L2 = np.einsum("ijkl,ijkm->ijlm", Ub.conj(), Uc)
    L3 = np.einsum("ijkl,ijkm->ijlm", Uc.conj(), Ud)
    L4 = np.einsum("ijkl,ijkm->ijlm", Ud.conj(), U)
    F = -np.angle(np.linalg.det(L1 @ L2 @ L3 @ L4))
    chern_fhs = float(F.sum() / (2 * np.pi))
    c_berry_wt = float(omega_wt.mean() * area_bz / (2 * np.pi))
    c_berry_py = float(omega_kubo.mean() * area_bz / (2 * np.pi))
    berry_cmp = dict(
        grid=(nkgrid, nkgrid), grid_cartesian_alignment_max_err=grid_err,
        corr=corr, slope_wt_over_py=slope, rel_l2_diff=rel_l2,
        max_abs_wt=float(np.abs(omega_wt).max()),
        max_abs_py=float(np.abs(omega_kubo).max()),
        rms_diff=float(np.sqrt(np.mean((omega_wt - omega_kubo) ** 2))),
        omega_units="Angstrom^2",
        chern_fhs_61=float(round(chern_fhs, 3)),
        chern_integral_berry_wt=float(round(c_berry_wt, 3)),
        chern_integral_berry_py=float(round(c_berry_py, 3)),
        gap_min_on_grid_ev=gap_min_grid,
        note="WT col 7-9 = sum over 1..NumOccupied bands; WT velocity is "
             "Cartesian dH/dk, matching Python analytic Cartesian Kubo")

    # --------------------------------------------------- 4) slab edge states
    ks, E_sl, BS, TS = load_slab(os.path.join(field_dir, "wt_slab",
                                              "slabek.dat"))
    Ef = float(EF_DEFAULT)
    Erel = E_sl
    slab = dict(nk=int(len(ks)), n_states=int(E_sl.shape[0]),
                klen_max=float(ks.max()))
    for name, W in (("BS", BS), ("TS", TS)):
        slab[name] = dict(
            n_weight_gt_0p5_in_0p15eV=int(np.sum(
                (W > 0.5) & (np.abs(Erel) < 0.15))),
            n_weight_gt_0p5_in_0p05eV=int(np.sum(
                (W > 0.5) & (np.abs(Erel) < 0.05))),
            max_weight_in_0p15eV=float(W[np.abs(Erel) < 0.15].max()),
            max_weight_in_0p05eV=float(W[np.abs(Erel) < 0.05].max()))
    # projected bulk gap along the slab k direction (k along b1, k2 = 0)
    k1_frac = ks / ks.max()
    proj_gap = np.zeros(len(ks))
    for i, k1 in enumerate(k1_frac):
        ev = np.linalg.eigvalsh(hk([k1, 0.0, 0.0]))
        proj_gap[i] = ev[NOCC] - ev[NOCC - 1]
    slab["projected_bulk_gap_min_ev"] = float(proj_gap.min())
    slab["projected_bulk_gap_max_ev"] = float(proj_gap.max())

    out = dict(
        af=af, field_dir=field_dir,
        input=meta, validation=val,
        bands=bands_cmp,
        wcc=dict(n_points=wcc["n_points"],
                 sum_wcc_drift=wcc["drift"],
                 chern_from_wcc=wcc["chern_wt"],
                 per_branch_drift=wcc["per_branch"],
                 min_largest_gap=float(wcc["largest_gap"].min()),
                 relation="sum(wcc) drift = -C"),
        berry=berry_cmp,
        slab=slab,
        elapsed_s=round(time.time() - t0, 1),
    )
    with open(os.path.join(field_dir, "comparison.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    # data for figures
    np.savez_compressed(
        os.path.join(field_dir, "wt_compare_data.npz"),
        klen_wt=klen_wt, E_wt=E_wt.reshape(nw, nseg * nk).T,
        E_py=E_py, kfrac=kfrac,
        wcc_k=wcc["k"], wcc_sum=wcc["sum_wcc"], wcc=wcc["wcc"],
        berry_kcart=np.stack([ber["kx"], ber["ky"]], axis=1),
        berry_wt=omega_wt, berry_py=omega_kubo,
        berry_F=F, berry_gap=finite.reshape(nkgrid, nkgrid),
        slab_k=ks, slab_E=E_sl, slab_BS=BS, slab_TS=TS,
        slab_k1=k1_frac, slab_proj_gap=proj_gap)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",
                    default=os.path.join(REPO, "outputs", "BiSb",
                                         "round3_2026-12-25"))
    ap.add_argument("--afs", default="0,0.56,0.60")
    args = ap.parse_args()
    summary = []
    for s in args.afs.split(","):
        d = os.path.join(args.root, "AF%.2f_right" % float(s))
        r = compare_one(d)
        summary.append(r)
        b = r["bands"]
        w = r["wcc"]
        be = r["berry"]
        print("AF=%.2f  bandmax=%.2e eV (offset %.5f)  C_wcc=%.3f "
              "C_fhs=%.3f  berry corr=%.5f relL2=%.2e  "
              "C_berry(wt/py)=%.3f/%.3f  %.0fs" % (
                  r["af"], b["max_abs_diff_ev"], b["offset_wt_minus_py_ev"],
                  w["chern_from_wcc"], be["chern_fhs_61"], be["corr"],
                  be["rel_l2_diff"], be["chern_integral_berry_wt"],
                  be["chern_integral_berry_py"], r["elapsed_s"]), flush=True)
    with open(os.path.join(args.root, "comparison_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump([{k: v for k, v in r.items()
                    if k in ("af", "bands", "wcc", "berry", "slab")}
                   for r in summary], f, indent=2)


if __name__ == "__main__":
    main()
