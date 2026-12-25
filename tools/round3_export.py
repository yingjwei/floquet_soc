# -*- coding: utf-8 -*-
"""Round-3: export three right-handed light-dressed BiSb models for WT.

Fixed photon energy 8 eV, right-handed circular drive (paper eta = -1,
``Drive sign = +1``), amplitudes A_F = 0, 0.56, 0.60 1/Ang.  For every
amplitude this writes an independent directory containing

    effective_hr.dat   Wannier90-native 7-column hr file (header line,
                       15 decimals, ndegen = 1, complex, 26 x 26 x 1089)
    harmonics.npz      the photon components T_p(R) that were combined
    wt.in              WannierTools input: bulk bands + Wilson loop +
                       Berry curvature (run wt.x in the same directory)
    bands.dat          effective-model bands along K-M-G-K (also e_static)
    bands.png          same bands, restored publication style
    bands_path.npz     raw arrays (kpts, x, labels, e_static, e_eff, e_read)
    validation.json    independent read_hr() -> Fourier sum vs in-memory
                       van Vleck Hamiltonian at 24 seeded random k + nodes
    input.json         parameters, hashes, timing

A_F = 0 goes through the same van Vleck quadrature with amplitude 0, so its
export is the static Wannier model (only the q=0 component survives).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO, os.path.join(REPO, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plot_style_round2 as st  # noqa: E402

plt = st.plt

from floquet_soc.core.model_factory import build_model, load_config  # noqa: E402
from floquet_soc.core.wannier import read_hr, write_hr  # noqa: E402
from floquet_soc.drives.peierls import Drive, _hr_arrays  # noqa: E402
from floquet_soc.mnosp.bessel import floquet_phase_components  # noqa: E402
from floquet_soc.mnosp.van_vleck import cached_van_vleck_hamiltonian  # noqa: E402
from floquet_soc.solvers.effective_hr import (  # noqa: E402
    effective_real_space, estimate_bytes)

DEFAULT_OUT = os.path.join(REPO, "outputs", "BiSb", "round3_2026-12-25")
CFG_PATH = os.path.join(REPO, "configs", "bisb_prb109.json")
HW = 8.0
NQ = 2
NSTEP = 400
SIGN = +1                      # paper right-handed: A(t) = A_F(cos wt, -sin wt)
PROJECTORS = (" 4 9", "Bi s px py pz", "Sb s px py pz dxy dyz dz2 dxz dx2-y2")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def kpath_nodes(nodes, n_per):
    pts = np.asarray([p[1] for p in nodes], float)
    labels = [p[0] for p in nodes]
    kpts = []
    for a, b in zip(pts[:-1], pts[1:]):
        kpts.extend(a + t * (b - a)
                    for t in np.linspace(0, 1, n_per, endpoint=False))
    kpts.append(pts[-1].copy())
    return np.asarray(kpts, float), labels


def bands_arrays(model, Hfn, nodes, n_per):
    kp, labels = kpath_nodes(nodes, n_per)
    B = 2 * np.pi * np.linalg.inv(np.asarray(model.lattice, float)).T
    dk = np.linalg.norm(np.diff(kp @ B, axis=0), axis=1)
    x = np.concatenate([[0.0], np.cumsum(dk)])
    e = np.array([np.linalg.eigvalsh(Hfn(k)) for k in kp])
    return kp, labels, x, e


def write_bands_dat(path, kp, x, e_eff, e_static):
    nw = e_eff.shape[1]
    with open(path, "w", encoding="utf-8") as f:
        f.write("# BiSb right-handed circular drive, hbar*omega = 8 eV\n")
        f.write("# effective model = first-order van Vleck, 26 Wannier orbitals\n")
        f.write("# columns: ik kx ky kz kdist(Ang^-1) "
                "E_eff_1..E_eff_%d (eV) E_static_1..E_static_%d (eV)\n"
                % (nw, nw))
        for i, k in enumerate(kp):
            f.write("%4d %12.8f %12.8f %12.8f %12.8f"
                    % (i, k[0], k[1], k[2], x[i]))
            f.write("".join(" %14.9f" % v for v in e_eff[i]))
            f.write("".join(" %14.9f" % v for v in e_static[i]))
            f.write("\n")


def plot_bands(path, af, x, knots, labels, e_eff, e_static, ef, ylim):
    st.apply("band")
    t = st.tok("band")
    fig, ax = plt.subplots()
    for ib in range(e_static.shape[1]):
        ax.plot(x, e_static[:, ib], ls="--", lw=0.8, color="#9a9a9a",
                zorder=1, label="static Wannier90" if ib == 0 else None)
        ax.plot(x, e_eff[:, ib], ls="-", lw=1.05, color=t["blue"],
                zorder=2, label="effective (van Vleck)" if ib == 0 else None)
    ax.axhline(ef, ls="--", lw=0.8, color="#4d4d4d", zorder=0)
    for kk in knots[1:-1]:
        ax.axvline(kk, color="#c8c8c8", lw=0.6, zorder=0)
    ax.set_xticks(knots)
    ax.set_xticklabels(labels)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(*ylim)
    ax.set_ylabel("$E$ (eV)")
    ax.legend(loc="lower right", fontsize=7.6, handlelength=1.8,
              labelspacing=0.25, borderaxespad=0.4)
    ax.text(0.985, 0.985, "$A_F$ = %.2f $\\AA^{-1}$" % af,
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
    fig.tight_layout(pad=0.25)
    st.save(fig, path)
    plt.close(fig)


def wt_in_text(model, cfg, hrfile, *, slab=False, nslab=30, nk=61, nkslab=121):
    lat = np.asarray(model.lattice, float)
    tau = np.asarray(model.tau, float)
    if not slab:
        ctrl = ("&CONTROL\n"
                "  BulkBand_calc = T\n"
                "  SlabBand_calc = F\n"
                "  SlabSS_calc = F\n"
                "  Wanniercenter_calc = T\n"
                "  BerryCurvature_calc = T\n"
                "/\n")
        params = ("&PARAMETERS\n"
                  "  OmegaNum = 401\n"
                  "  OmegaMin = -3.0\n"
                  "  OmegaMax = 2.0\n"
                  "  Nk1 = %d\n"
                  "  Nk2 = %d\n"
                  "  NP = 1\n"
                  "/\n" % (nk, nk))
        kpath = ("KPATH_BULK\n"
                 "3\n"
                 " K 0.3333333333 0.3333333333 0.0  M 0.5 0.0 0.0\n"
                 " M 0.5 0.0 0.0  G 0.0 0.0 0.0\n"
                 " G 0.0 0.0 0.0  K 0.3333333333 0.3333333333 0.0\n"
                 "KPLANE_BULK\n"
                 " 0.0 0.0 0.0\n"
                 " 1.0 0.0 0.0\n"
                 " 0.0 1.0 0.0\n")
    else:
        # ribbon: periodic along a1, open along a2 (stacking direction R3'=a2);
        # k along a1 from 0 to 1 with k along the dummy a3 direction = 0.
        ctrl = ("&CONTROL\n"
                "  BulkBand_calc = F\n"
                "  SlabBand_calc = T\n"
                "  SlabSS_calc = F\n"
                "  Wanniercenter_calc = F\n"
                "  BerryCurvature_calc = F\n"
                "/\n")
        params = ("&PARAMETERS\n"
                  "  OmegaNum = 401\n"
                  "  OmegaMin = -3.0\n"
                  "  OmegaMax = 2.0\n"
                  "  Nk1 = %d\n"
                  "  Nk2 = %d\n"
                  "  NP = 1\n"
                  "/\n" % (nkslab, nkslab))
        kpath = ("SURFACE\n"
                 "1 0 0\n"
                 "0 0 1\n"
                 "0 1 0\n"
                 "KPATH_SLAB\n"
                 "1\n"
                 "0 0.0 0.0 1 1.0 0.0\n")
    out = []
    out.append("! BiSb right-handed circular drive, hbar*omega = 8 eV")
    out.append("! Generated by tools/round3_export.py")
    out.append("&TB_FILE")
    out.append("  Hrfile = '%s'" % hrfile)
    out.append("  Package = 'VASP'")
    out.append("/")
    out.append(ctrl.rstrip("\n"))
    out.append("&SYSTEM")
    out.append("  NSLAB = %d" % nslab)
    out.append("  NumOccupied = %d" % int(cfg["num_electrons"]))
    out.append("  SOC = 1")
    out.append("  E_FERMI = %.4f" % float(cfg.get("fermi_ev", 0.0)))
    out.append("/")
    out.append(params.rstrip("\n"))
    out.append("LATTICE")
    out.append("Angstrom")
    for row in lat:
        out.append("  %18.12f %18.12f %18.12f" % tuple(row))
    out.append("WANNIER_CENTRES")
    out.append("Cartesian")
    for row in tau:
        out.append("  %16.8f %16.8f %16.8f" % tuple(row))
    out.append("ATOM_POSITIONS")
    out.append(" 2")
    out.append("Direct")
    out.append(" Bi  0.333333 0.666667 0.541171")
    out.append(" Sb  0.666667 0.333333 0.458829")
    out.append("PROJECTORS")
    out.extend(PROJECTORS)
    out.append(kpath.rstrip("\n"))
    return "\n".join(out) + "\n"


def run_export(af, outroot, n_per=60):
    t0 = time.time()
    out = os.path.join(outroot, "AF%.2f_right" % af)
    os.makedirs(out, exist_ok=True)
    cfg = load_config(CFG_PATH)
    model = build_model(cfg)
    ef = float(cfg.get("fermi_ev", 0.0))
    drive = Drive(hw=HW, gamma=0.0, a_ref=1.0, amplitude=af,
                  polarization="circular", sign=SIGN)
    Rlist, HR, ndegen, _d = _hr_arrays(model)
    nw = model.nw
    phase = floquet_phase_components(model, drive, nq=NQ, n_step=NSTEP)
    den = np.ones(len(Rlist)) if ndegen is None else np.asarray(ndegen, float)
    T = {q: (np.asarray(HR) * phase[q] / den[:, None, None]) for q in phase}
    comps = {q: T[q] for q in (0, 1, -1, 2, -2)}
    est = estimate_bytes(Rlist, comps, nw, 4_000_000_000)
    R_out, T_eff = effective_real_space(Rlist, comps, HW, p_list=[1, 2],
                                        max_bytes=4_000_000_000)
    hr_path = os.path.join(out, "effective_hr.dat")
    write_hr(hr_path, nw, R_out, np.ones(len(R_out), int), T_eff, decimals=15)
    back = read_hr(hr_path)
    np.savez_compressed(
        os.path.join(out, "harmonics.npz"), R=np.asarray(Rlist, int),
        p=np.asarray(sorted(phase.keys()), int),
        T_p=np.stack([T[q] for q in sorted(phase.keys())]),
        ndegen=den, num_wann=nw, hw=HW, A0=drive.A0,
        gamma=drive.q0 * drive.a_ref, nq=NQ, n_step=NSTEP, R_out=R_out)

    Hvv = cached_van_vleck_hamiltonian(model, drive, nq=NQ, n_step=NSTEP)
    rng = np.random.default_rng(20261225)
    k_rand = np.column_stack([rng.random(24), rng.random(24), np.zeros(24)])
    k_nodes = np.asarray([[1 / 3, 1 / 3, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    k_check = np.vstack([k_rand, k_nodes, np.zeros((1, 3))])
    ph = np.exp(2j * np.pi * (k_check @ back["R"].T)) / back["ndegen"][None, :]
    H_read = np.einsum("kr,rij->kij", ph, back["H"])
    dmat = dspec = dherm = 0.0
    for ik, k in enumerate(k_check):
        Hd = Hvv(k)
        dmat = max(dmat, float(np.max(np.abs(H_read[ik] - Hd))))
        dherm = max(dherm, float(np.max(np.abs(H_read[ik]
                                               - H_read[ik].conj().T))))
        dspec = max(dspec, float(np.max(np.abs(
            np.linalg.eigvalsh(H_read[ik]) - np.linalg.eigvalsh(Hd)))))

    kp, labels, x, e_static = bands_arrays(model, model.Hk, cfg["kpath"], n_per)
    B = 2 * np.pi * np.linalg.inv(np.asarray(model.lattice, float)).T
    knots = [0.0]
    pts = np.asarray([p[1] for p in cfg["kpath"]], float)
    for a, b in zip(pts[:-1], pts[1:]):
        knots.append(knots[-1] + float(np.linalg.norm((b - a) @ B)))
    knots = np.asarray(knots)
    e_eff = e_static.copy()
    phk = np.exp(2j * np.pi * (kp @ back["R"].T)) / back["ndegen"][None, :]
    e_read = np.array([np.linalg.eigvalsh(Hk) for Hk in
                       np.einsum("kr,rij->kij", phk, back["H"])])
    for i, k in enumerate(kp):
        e_eff[i] = np.linalg.eigvalsh(Hvv(k))
    gap_static = e_static[:, 10] - e_static[:, 9]
    gap_eff = e_eff[:, 10] - e_eff[:, 9]
    gap_read = e_read[:, 10] - e_read[:, 9]
    ig = int(np.argmin(np.linalg.norm(kp, axis=1)))
    band_diff = float(np.max(np.abs(e_read - e_eff)))
    print("[AF=%.2f] dmat %.2e  dspec %.2e  dherm %.2e  band %.2e  "
          "gapGamma %.4f eV  t=%.0fs"
          % (af, dmat, dspec, dherm, band_diff,
             gap_eff[ig], time.time() - t0), flush=True)

    write_bands_dat(os.path.join(out, "bands.dat"), kp, x, e_eff, e_static)
    np.savez_compressed(os.path.join(out, "bands_path.npz"),
                        kpts=kp, x=x, knots=knots, labels=np.array(labels),
                        e_static=e_static, e_eff=e_eff, e_read=e_read)
    glabels = ["$\\Gamma$" if s == "G" else s for s in labels]
    plot_bands(os.path.join(out, "bands.png"), af, x, knots, glabels,
               e_eff, e_static, ef, (-2.6, -0.6))

    with open(os.path.join(out, "wt.in"), "w", encoding="utf-8") as f:
        f.write(wt_in_text(model, cfg, "effective_hr.dat",
                           slab=False, nslab=30, nk=61))
    os.makedirs(os.path.join(out, "wt_slab"), exist_ok=True)
    with open(os.path.join(out, "wt_slab", "wt.in"), "w", encoding="utf-8") as f:
        f.write(wt_in_text(model, cfg, "../effective_hr.dat",
                           slab=True, nslab=30, nk=61, nkslab=121))

    val = dict(
        status="PASS" if (dmat < 1e-10 and dspec < 1e-10 and dherm < 1e-10
                          and band_diff < 1e-10) else "FAIL",
        method=("independent read_hr(effective_hr.dat) Fourier sum at 24 "
                "seeded random k + path nodes + Gamma vs cached van Vleck "
                "H_eff (same quadrature components)"),
        n_kpoints=len(k_check), seed=20261225,
        max_matrix_abs_diff_ev=dmat, max_spectral_abs_diff_ev=dspec,
        max_readback_hermiticity_ev=dherm,
        max_path_band_abs_diff_ev=band_diff,
        ndegen_all_one=bool(np.all(back["ndegen"] == 1)),
        nrpts=int(len(R_out)), precision_decimals=15,
        gap_static_gamma_ev=float(gap_static[ig]),
        gap_eff_gamma_ev=float(gap_eff[ig]),
        gap_readback_gamma_ev=float(gap_read[ig]),
        gap_eff_path_min_ev=float(gap_eff.min()),
        gap_static_path_min_ev=float(gap_static.min()),
        gap_readback_path_min_ev=float(gap_read.min()),
        handedness="right-handed (paper eta=-1) -> Drive sign=+1",
    )
    with open(os.path.join(out, "validation.json"), "w", encoding="utf-8") as f:
        json.dump(val, f, indent=2)
    info = dict(af=af, hw=HW, nq=NQ, n_step=NSTEP, sign=SIGN, q0=drive.q0,
                e_peak_v_nm=drive.e_peak, a_ref=model.a_ref,
                nocc=int(cfg["num_electrons"]), fermi_ev=ef,
                files={fn: sha256(os.path.join(out, fn)) for fn in
                       ("effective_hr.dat", "harmonics.npz", "wt.in",
                        "bands.dat")},
                elapsed_s=round(time.time() - t0, 1))
    with open(os.path.join(out, "input.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("[AF=%.2f] saved %s  %.0fs" % (af, out, time.time() - t0),
          flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--afs", default="0,0.56,0.60")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--n-per", type=int, default=60)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for s in args.afs.split(","):
        run_export(float(s), args.out, args.n_per)


if __name__ == "__main__":
    main()
