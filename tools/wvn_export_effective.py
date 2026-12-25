# -*- coding: utf-8 -*-
"""Export light-dressed (van Vleck) effective Wannier Hamiltonians of VW2N3.

For every requested ``(hbar*omega, A_F)`` point the drive is a right-handed
circularly polarized laser along z (``Drive sign=+1``) and the exported
object is the first-order van Vleck effective Hamiltonian in real space,

    T_eff(R) = T_0(R) + sum_{p>0} [T_p, T_-p]/(p hbar omega)(R),

obtained with the exact padded-FFT convolution of
:func:`floquet_soc.solvers.effective_hr.effective_real_space` (same routine
as round-3 BiSb).  The Wannier-centre Peierls phases are kept
(``floquet_phase_components(..., analytic=True)``).

Each point directory contains

    wannier90_hr.dat      Wannier90-native 7-column hr file (15 decimals,
                          ndegen = 1, full 13x13 R box of the convolution)
    effective_hr.npz      the same array in binary (R, H complex128, meta)
    wannier90.win         copy of the source Wannier90 input (structure)
    wannier90_centres.xyz copy of the source Wannier centres
    wt.in                 WannierTools bulk input (bands + Wilson loop +
                          Berry curvature)
    wt_slab/wt.in         WannierTools ribbon input (SlabBand; periodic a1,
                          open a2, stacking direction R3' = a2)
    validation.json       independent read_hr() Fourier sum against the
                          in-memory van Vleck H_eff, Hermiticity, gaps
    input.json            parameters, SHA256 hashes, FHS Chern cross-ref

Only ``wannier90_hr.dat`` (or ``effective_hr.npz``) is needed to evaluate
H_eff(k); the wt.in files are ready-to-run templates for WannierTools
(``wt.x`` in the same directory).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO, os.path.join(REPO, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from floquet_soc.core.model_factory import build_model, load_config  # noqa: E402
from floquet_soc.core.wannier import read_hr, write_hr  # noqa: E402
from floquet_soc.drives.peierls import Drive, _hr_arrays  # noqa: E402
from floquet_soc.mnosp.bessel import floquet_phase_components  # noqa: E402
from floquet_soc.mnosp.van_vleck import cached_van_vleck_hamiltonian  # noqa: E402
from floquet_soc.solvers.effective_hr import (  # noqa: E402
    effective_real_space, estimate_bytes)

CFG_PATH = os.path.join(REPO, "configs", "vw2n3.json")
DEFAULT_OUT = os.path.join(REPO, "outputs", "WVN", "round4_2026-12-25",
                           "export")
DEFAULT_POINTS = "8.0:0.39,1.5:0.20"
NQ = 2
N_STEP = 400
SIGN = +1
N_PROBE = 24
SEED = 20261225
ORBITALS = {
    "N": "s px py pz",
    "V": "s px py pz dxy dyz dz2 dxz dx2-y2",
    "W": "s px py pz dxy dyz dz2 dxz dx2-y2",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_atoms(win_path):
    """(symbol, cartesian xyz) list from the ``atoms_cart`` block of ``.win``."""
    atoms, inside = [], False
    with open(win_path, encoding="utf-8") as f:
        for ln in f:
            s = ln.lower()
            if s.strip().startswith("begin atoms_cart"):
                inside = True
                continue
            if inside and s.strip().startswith("end atoms_cart"):
                break
            if inside and ln.strip():
                p = ln.split()
                atoms.append((p[0], [float(x) for x in p[1:4]]))
    return atoms


def atom_block(model, atoms):
    """ATOM_POSITIONS / PROJECTORS body for a WannierTools wt.in.

    WannierTools reads ``PROJECTORS`` per atom (one entry per row of
    ``ATOM_POSITIONS``, same order), and with ``SOC = 1`` checks
    ``sum(nprojs) == num_wann / 2``.  For VW2N3 that is 6x4 (N) + 2x9 (V)
    + 4x9 (W) = 78 orbitals -> 156 spinor Wannier functions.
    """
    lat = np.asarray(model.lattice, float)
    frac = (np.asarray([a[1] for a in atoms], float) @ np.linalg.inv(lat)) % 1.0
    out = ["ATOM_POSITIONS", " %d" % len(atoms), "Direct"]
    for (sym, _), f in zip(atoms, frac):
        out.append(" %-3s %10.6f %10.6f %10.6f" % (sym, f[0], f[1], f[2]))
    out.append("PROJECTORS")
    out.append(" " + " ".join(
        str(len(ORBITALS[sym].split())) for sym, _ in atoms))
    for sym, _ in atoms:
        out.append("%s %s" % (sym, ORBITALS[sym]))
    return out


def wt_in_text(model, cfg, atoms, hrfile, *, slab, hw, af, nslab=10):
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
                  "  OmegaMin = -80.0\n"
                  "  OmegaMax = 5.0\n"
                  "  Nk1 = 61\n"
                  "  Nk2 = 61\n"
                  "  NP = 1\n"
                  "/\n")
        kpath = ("KPATH_BULK\n"
                 "4\n"
                 " G 0.0 0.0 0.0  X 0.5 0.0 0.0\n"
                 " X 0.5 0.0 0.0  S 0.5 0.5 0.0\n"
                 " S 0.5 0.5 0.0  Y 0.0 0.5 0.0\n"
                 " Y 0.0 0.5 0.0  G 0.0 0.0 0.0\n"
                 "KPLANE_BULK\n"
                 " -0.5 -0.5 0.0\n"
                 " 1.0 0.0 0.0\n"
                 " 0.0 1.0 0.0\n")
    else:
        # ribbon: periodic along a1, open along a2 (stacking direction
        # R3' = a2), R2' = a3 (vacuum) so k_y2 = 0 and k runs along a1.
        ctrl = ("&CONTROL\n"
                "  BulkBand_calc = F\n"
                "  SlabBand_calc = T\n"
                "  SlabSS_calc = F\n"
                "  Wanniercenter_calc = F\n"
                "  BerryCurvature_calc = F\n"
                "/\n")
        params = ("&PARAMETERS\n"
                  "  OmegaNum = 401\n"
                  "  OmegaMin = -2.40\n"
                  "  OmegaMax = -2.28\n"
                  "  Nk1 = 61\n"
                  "  Nk2 = 61\n"
                  "  NP = 1\n"
                  "/\n")
        kpath = ("SURFACE\n"
                 "1 0 0\n"
                 "0 0 1\n"
                 "0 1 0\n"
                 "KPATH_SLAB\n"
                 "1\n"
                 "0 0.0 0.0 1 1.0 0.0\n")
    out = ["! VW2N3 (WVN) right-handed CPL, hbar*omega = %.2f eV, "
           "A_F = %.3f 1/Ang" % (hw, af),
           "! van Vleck effective Hamiltonian (nq=%d), "
           "generated by tools/wvn_export_effective.py" % NQ,
           "&TB_FILE",
           "  Hrfile = '%s'" % hrfile,
           "  Package = 'VASP'",
           "/", ctrl.rstrip("\n")]
    out += ["&SYSTEM",
            "  NSLAB = %d" % nslab,
            "  NumOccupied = %d" % int(cfg["num_electrons"]),
            "  SOC = 1",
            "  E_FERMI = %.4f" % float(cfg["fermi_ev"]),
            "/", params.rstrip("\n")]
    out += ["LATTICE", "Angstrom"]
    out += ["  %18.12f %18.12f %18.12f" % tuple(row) for row in lat]
    out += ["WANNIER_CENTRES", "Cartesian"]
    out += ["  %16.8f %16.8f %16.8f" % tuple(row) for row in tau]
    out += atom_block(model, atoms)
    out.append(kpath.rstrip("\n"))
    return "\n".join(out) + "\n"


def fhs_crossref(hw, af, sign):
    """[(nk, nq, C)] from summary.json for the same (hw, af, sign), if any."""
    path = os.path.join(os.path.dirname(DEFAULT_OUT), "summary.json")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        s = json.load(f)
    out = []
    if sign == +1:
        for p in s.get("verified_points", []):
            if abs(p["hw"] - hw) < 1e-9 and abs(p["af"] - af) < 1e-9:
                out += [[r["nk"], r.get("nq"), r["C"]] for r in p["runs"]]
    else:
        for p in s.get("helicity_reversed", []):
            if abs(p["hw"] - hw) < 1e-9 and abs(p["af"] - af) < 1e-9:
                out.append([p.get("nk"), p.get("nq"), p["C"]])
    return out


def run_point(model, cfg, atoms, hw, af, outroot, decimals, max_bytes):
    tag = "hw%.2f_AF%.3f" % (hw, af)
    out = os.path.join(outroot, tag)
    os.makedirs(os.path.join(out, "wt_slab"), exist_ok=True)
    t0 = time.time()
    nw = model.nw
    ef = float(cfg["fermi_ev"])
    drive = Drive(hw=hw, gamma=0.0, a_ref=1.0, amplitude=af,
                  polarization="circular", sign=SIGN)
    Rlist, HR, ndegen, _d = _hr_arrays(model)
    den = np.ones(len(Rlist)) if ndegen is None else np.asarray(ndegen, float)
    phase = floquet_phase_components(model, drive, nq=NQ, n_step=N_STEP)
    T = {q: np.asarray(HR) * phase[q] / den[:, None, None] for q in phase}
    comps = {q: T[q] for q in (0, 1, -1, 2, -2)}
    est = estimate_bytes(Rlist, comps, nw, max_bytes)
    R_out, T_eff = effective_real_space(Rlist, comps, hw, p_list=[1, 2],
                                        max_bytes=max_bytes)
    t1 = time.time()

    # Hermiticity of the real-space matrix: T_eff(R) = T_eff(-R)^dagger
    idx = {tuple(r): i for i, r in enumerate(R_out)}
    anti = 0.0
    for i, r in enumerate(R_out):
        j = idx.get(tuple(-r))
        if j is not None:
            anti = max(anti, float(np.max(np.abs(
                T_eff[i] - T_eff[j].conj().T))))

    hr_path = os.path.join(out, "wannier90_hr.dat")
    write_hr(hr_path, nw, R_out, np.ones(len(R_out), int), T_eff,
             decimals=decimals)
    np.savez(os.path.join(out, "effective_hr.npz"), R=R_out, H=T_eff,
             num_wann=nw, nocc=int(cfg["num_electrons"]), hw=hw, af=af,
             sign=SIGN, nq=NQ, n_step=N_STEP, fermi_ev=ef,
             lattice=np.asarray(model.lattice, float),
             tau=np.asarray(model.tau, float),
             eta=af * float(model.lattice[0][0]) / (2 * np.pi))
    t2 = time.time()

    # Independent readback: Fourier sum of the written file vs in-memory H_eff
    back = read_hr(hr_path)
    Hvv = cached_van_vleck_hamiltonian(model, drive, nq=NQ, n_step=N_STEP)
    rng = np.random.default_rng(SEED)
    k_rand = np.column_stack([rng.random(N_PROBE), rng.random(N_PROBE),
                              np.zeros(N_PROBE)])
    k_nodes = np.asarray([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0],
                          [0.0, 0.5, 0.0], [0.0, 0.492, 0.0]])
    k_check = np.vstack([k_rand, k_nodes])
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

    # Gaps on a 21x21 grid from the readback model
    ng = 21
    kg = np.asarray([[i / ng, j / ng, 0.0] for i in range(ng)
                     for j in range(ng)], float)
    pg = np.exp(2j * np.pi * (kg @ back["R"].T)) / back["ndegen"][None, :]
    Hg = np.einsum("kr,rij->kij", pg, back["H"])
    ev = np.linalg.eigvalsh(Hg)
    nocc = int(cfg["num_electrons"])
    gdir = ev[:, nocc] - ev[:, nocc - 1]
    ig = int(np.argmin(gdir))
    vmax, cmin = float(ev[:, nocc - 1].max()), float(ev[:, nocc].min())
    t3 = time.time()

    for fn in ("wannier90.win", "wannier90_centres.xyz"):
        shutil.copyfile(os.path.join(cfg["root"], fn),
                        os.path.join(out, fn))
    with open(os.path.join(out, "wt.in"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write(wt_in_text(model, cfg, atoms, "wannier90_hr.dat", slab=False,
                           hw=hw, af=af))
    with open(os.path.join(out, "wt_slab", "wt.in"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write(wt_in_text(model, cfg, atoms, "../wannier90_hr.dat",
                           slab=True, hw=hw, af=af))

    ok = (dmat < 1e-10 and dspec < 1e-10 and dherm < 1e-10 and anti < 1e-10)
    val = dict(
        status="PASS" if ok else "FAIL",
        method=("independent read_hr(wannier90_hr.dat) Fourier sum at "
                "%d seeded random k + 5 high-symmetry nodes vs cached "
                "van Vleck H_eff" % N_PROBE),
        n_kpoints=len(k_check), seed=SEED,
        max_matrix_abs_diff_ev=dmat, max_spectral_abs_diff_ev=dspec,
        max_readback_hermiticity_ev=dherm,
        max_real_space_hermiticity_ev=anti,
        ndegen_all_one=bool(np.all(back["ndegen"] == 1)),
        nrpts=int(len(R_out)), decimals=decimals,
        gap_direct_min_meV=float(gdir[ig] * 1000),
        gap_direct_min_k=kg[ig].tolist(),
        valence_max_ev=vmax, conduction_min_ev=cmin,
        gap_indirect_meV=float((cmin - vmax) * 1000),
        gap_grid="%dx%d" % (ng, ng),
    )
    with open(os.path.join(out, "validation.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(val, f, indent=2)

    info = dict(
        material="VW2N3 (WVN)", num_wann=int(nw), num_electrons=nocc,
        hw=hw, af=af, sign=SIGN, polarization="circular", nq=NQ,
        n_step=N_STEP,
        eta=float(af * float(model.lattice[0][0]) / (2 * np.pi)),
        e0_v_per_nm=float(hw * af * 10.0), fermi_ev=ef,
        header=("H_eff = H_0 + sum_{p>0} [H_p, H_-p]/(p hbar omega); "
                "Wannier-centre Peierls phases included"),
        fhs_chern_summary=fhs_crossref(hw, af, SIGN),
        timings_s=dict(build_eff=round(t1 - t0, 1),
                       write_hr=round(t2 - t1, 1),
                       readback=round(t3 - t2, 1)),
        files={fn: sha256(os.path.join(out, fn)) for fn in
               ("wannier90_hr.dat", "wannier90.win",
                "wannier90_centres.xyz", "wt.in",
                os.path.join("wt_slab", "wt.in"))},
    )
    info["files"]["effective_hr.npz"] = sha256(
        os.path.join(out, "effective_hr.npz"))
    with open(os.path.join(out, "input.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(info, f, indent=2)

    print("[%s] %s  dmat %.2e dspec %.2e dherm %.2e anti %.2e  "
          "gap_dir %.2f meV  gap_ind %.2f meV  %.0fs"
          % (tag, val["status"], dmat, dspec, dherm, anti,
             val["gap_direct_min_meV"], val["gap_indirect_meV"],
             time.time() - t0), flush=True)
    return out


def parse_points(s):
    pts = []
    for token in s.split(","):
        token = token.strip()
        if not token:
            continue
        hw, af = token.replace(":", " ").split()
        pts.append((float(hw), float(af)))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=DEFAULT_POINTS,
                    help="comma-separated hw:AF pairs, e.g. 8.0:0.39,1.5:0.20")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--decimals", type=int, default=15)
    ap.add_argument("--max-bytes", type=int, default=4_000_000_000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = load_config(CFG_PATH)
    model = build_model(cfg)
    atoms = read_atoms(os.path.join(cfg["root"], cfg["files"]["win"]))
    print("model loaded: nw=%d, nocc=%d, atoms=%d, R=%d"
          % (model.nw, cfg["num_electrons"], len(atoms), len(model.Rlist)),
          flush=True)
    for hw, af in parse_points(args.points):
        run_point(model, cfg, atoms, hw, af, args.out, args.decimals,
                  args.max_bytes)


if __name__ == "__main__":
    main()
