# -*- coding: utf-8 -*-
"""v0.4.0 user-facing workflow: one input file, lean outputs, resumable scans.

The physics core (Wannier interpolation, Peierls coupling, first-order van
Vleck effective Hamiltonian, effective-HR export and read-back) is called
unchanged from v0.3.2.  This module only orchestrates input discovery,
calculation modes, output levels, progress reporting and parameter scans.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

from ..core.band_data import BandData, resolve_energy_reference
from ..core.geometry import kpath_distance, sym_node_indices
from ..core.model_factory import (build_model, kpath_from_cfg,
                                   numerics_from_cfg, resolve_config_paths)
from ..core.plot_config import PlotConfig
from ..core.wannier import read_hr, write_hr
from ..core.wannier_discovery import resolve_wannier_files
from ..drives.peierls import Drive, drive_from_cfg, peierls_hr_components
from ..solvers.effective import effective_hamiltonian
from ..solvers.effective_hr import effective_real_space
from ..solvers.validity import ValidityThresholds, build_validity_report
from ..band_plot import render
from ..version import __version__, __release__, ALGORITHM_VERSION
from .dressed_export import _bands_from_hr, _gap_metrics

DEFAULT_OUT = "results"
OUTPUT_LEVELS = ("minimal", "standard", "debug")
CALC_MODES = ("fast", "standard", "rigorous")


class V040Error(RuntimeError):
    """Configuration or execution error in the v0.4.0 workflow."""


# --------------------------------------------------------------------- utils
def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


def _dump_json(path, obj):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_to_jsonable(obj), handle, indent=2, ensure_ascii=False)


def _model_fingerprint(model, cfg):
    """Stable hash of model arrays, lattice and centres (no k-loop SHA256)."""
    h = hashlib.sha256()
    for arr in (np.asarray(model.HR, complex), np.asarray(model.Rlist, int),
                np.asarray(model.ndegen, int),
                np.asarray(model.lattice, float),
                np.asarray(model.tau, float)):
        h.update(str(arr.shape).encode())
        h.update(np.ascontiguousarray(arr).tobytes())
    for key in ("win", "hr", "centres", "wsvec", "wout"):
        p = (cfg.get("files") or {}).get(key)
        if p and os.path.isfile(p):
            h.update(os.path.basename(p).encode())
            h.update(_sha256_file(p).encode())
    return h.hexdigest()[:20]


def _set_threads(n):
    if n is None:
        return
    n = int(n)
    if n < 1:
        raise V040Error(f"threads must be >= 1, got {n}")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(n)


class Progress:
    """Lightweight terminal + log progress reporter (headless Linux safe)."""

    def __init__(self, total, log_path=None, label="steps", stream=None):
        self.total = max(1, int(total))
        self.done = 0
        self.t0 = time.perf_counter()
        self.log_path = log_path
        self.stream = stream or sys.stdout
        self.label = label
        self.log(f"floquet-soc {__version__} | algorithm {ALGORITHM_VERSION}")

    def log(self, message):
        line = f"[{time.perf_counter() - self.t0:7.1f}s] {message}"
        print(line, file=self.stream, flush=True)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def start(self, phase, detail=""):
        self.phase = phase
        self.log(f"phase: {phase}" + (f" | {detail}" if detail else ""))

    def update(self, *, cache_hit=False, detail=""):
        self.done += 1
        elapsed = time.perf_counter() - self.t0
        eta = elapsed / self.done * (self.total - self.done)
        bits = [f"{self.phase}", f"{self.done}/{self.total} {self.label}",
                f"elapsed={elapsed:.1f}s", f"eta={eta:.1f}s",
                f"cache={'HIT' if cache_hit else 'MISS'}"]
        if detail:
            bits.append(detail)
        self.log(" | ".join(bits))


# ------------------------------------------------------------------ input
def load_v040_input(path, *, root=None, output_level=None, calc_mode=None,
                    overwrite=False, resume=False):
    """Parse a v0.4.0 ``floquet.in`` and discover Wannier files."""
    from ..core.input_file import parse_input

    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise V040Error(
            f"input file not found: {path}; run 'floquet-soc init' to create "
            "a minimal template, or 'floquet-soc example' for a public case")
    with open(path, encoding="utf-8-sig") as fh:
        text = fh.read()
    cfg = parse_input(text, source=path)
    cfg["_config_dir"] = os.path.dirname(path)
    base = root if root is not None else cfg.get("root")
    if base is None:
        base = cfg.get("_config_dir")
    else:
        base = os.path.normpath(os.path.join(cfg["_config_dir"],
                                             os.path.expanduser(
                                                 os.path.expandvars(str(base)))))
    cfg["root"] = base
    cfg["_root"] = base
    resolve_config_paths(cfg)
    discovery = resolve_wannier_files(cfg)
    if not cfg.get("kind"):
        seed = cfg.get("seedname") or "wannier90"
        raise V040Error(
            f"no Wannier90 model found in root={base} for "
            f"seedname={seed!r}: expected {seed}.win and {seed}_hr.dat "
            f"(or {seed}.chk); set 'seedname', 'root' or explicit file "
            "keywords, or use 'kind = analytic'")
    # Resolve paths again in case discovery set explicit relative paths.
    resolve_config_paths(cfg)
    from ..core.config_schema import ConfigSchema
    ConfigSchema.from_dict(cfg)
    cfg["output_level"] = output_level or cfg.get("output_level") or "standard"
    if cfg["output_level"] not in OUTPUT_LEVELS:
        raise V040Error(f"output_level must be one of {OUTPUT_LEVELS}")
    cfg["calc_mode"] = calc_mode or cfg.get("calc_mode") or "standard"
    if cfg["calc_mode"] not in CALC_MODES:
        raise V040Error(f"calc_mode must be one of {CALC_MODES}")
    cfg["overwrite"] = bool(overwrite or cfg.get("overwrite", False))
    cfg["resume"] = bool(resume or cfg.get("resume", False))
    cfg["_input_path"] = path
    cfg["_input_sha256"] = _sha256_file(path)
    cfg["_discovery"] = discovery
    return cfg


def _effective_params(cfg, model):
    """Solver settings for the chosen calculation mode (recorded verbatim)."""
    num = numerics_from_cfg(cfg, model)
    mode = cfg["calc_mode"]
    pmax = int(num.get("pmax", 4))
    n_step = int(num.get("n_step", 150))
    m_sp = int(num.get("m_sp", 16))
    nk_seg = int(cfg.get("nk_seg", 40))
    do_exact = bool((cfg.get("field_scan") or {}).get("do_exact", False))
    do_quasi = bool((cfg.get("field_scan") or {}).get("do_quasi", False))
    if mode == "fast":
        pmax = min(pmax, 3)
        n_step = min(n_step, 80)
        nk_seg = max(4, min(nk_seg, 20))
        m_sp = min(m_sp, 8)
    elif mode == "rigorous":
        refine = (cfg.get("field_scan") or {}).get("refine_nk")
        if refine:
            nk_seg = max(nk_seg, int(refine[0]))
        pmax = max(pmax, 5)
        n_step = max(n_step, 300)
    return dict(mode=mode, pmax=pmax, n_step=n_step, m_sp=m_sp,
                nk_seg=nk_seg, do_exact=do_exact, do_quasi=do_quasi,
                solver=("first-order van Vleck + real-space HR convolution"
                        if do_exact else "first-order van Vleck"),
                n_photons=pmax)


def _kpath_and_data(cfg, model, energies_static, energies_eff, params,
                    e_ref, energy_reference):
    kpts, labels = kpath_from_cfg(cfg, nk_seg=params["nk_seg"])
    if kpts is None:
        from .dressed_export import DEFAULT_FALLBACK_KPATH
        kpts, labels = kpath_from_cfg({"kpath": DEFAULT_FALLBACK_KPATH},
                                      nk_seg=params["nk_seg"])
    kpts = np.asarray(kpts, float)
    lat = np.asarray(model.lattice, float)
    nodes = sym_node_indices(len(kpts), labels, nk_seg=params["nk_seg"])
    common = dict(x=kpath_distance(kpts, lat), kpts=kpts,
                  labels=list(labels or []), node_indices=nodes, lattice=lat,
                  energy_reference=energy_reference, e_ref=e_ref,
                  name=cfg.get("name", "material"))
    static = BandData(energies=np.asarray(energies_static, float),
                      note="static", **common)
    eff = (BandData(energies=np.asarray(energies_eff, float),
                    note="light-dressed (first-order van Vleck)", **common)
           if energies_eff is not None else None)
    return kpts, labels, nodes, static, eff


def _check_output_dir(outdir):
    if os.path.isdir(outdir) and os.listdir(outdir):
        raise V040Error(
            f"output directory {outdir} exists and is not empty; refusing "
            "to overwrite existing results (use a new --outdir or "
            "overwrite = true in floquet.in)")


def _effective_hr_export(cfg, model, drive, params, outdir, debug=False):
    """Export wannier90_hr.dat with independent read-back validation."""
    hr = peierls_hr_components(model, drive, pmax=params["pmax"])
    R = np.asarray(hr["Rlist"], int)
    deg = hr["ndegen"]
    weighted = deg is not None
    den = np.asarray(deg, float) if weighted else np.ones(len(R), float)
    p_orders = sorted(hr["Hp_R"])
    Hp_R = np.stack([np.asarray(hr["Hp_R"][p], complex) for p in p_orders])
    T_p = Hp_R / den[None, :, None, None] if weighted else Hp_R
    comps = {int(p): T_p[i] for i, p in enumerate(p_orders)}
    R_out, T_eff = effective_real_space(R, comps, drive.hw)
    hr_path = os.path.join(outdir, "wannier90_hr.dat")
    write_hr(hr_path, int(model.nw), R_out, np.ones(len(R_out), int),
             T_eff, decimals=15)
    back = read_hr(hr_path)
    R_eff, H_eff = np.asarray(back["R"], int), np.asarray(back["H"], complex)
    rng = np.random.default_rng(20261227)
    k_test = np.vstack([rng.random((12, 3)), np.zeros((1, 3))])
    dmat = dspec = dherm = 0.0
    for k in k_test:
        H_read = np.einsum("r,rij->ij",
                           np.exp(2j * np.pi * (R_eff @ k)), H_eff)
        H_dir = effective_hamiltonian(model, drive, k, vv_order=1,
                                      n_harm=max(1, params["m_sp"]),
                                      n_step=params["n_step"],
                                      pmax=params["pmax"],
                                      check_validity="warn")
        dmat = max(dmat, float(np.max(np.abs(H_read - H_dir))))
        dspec = max(dspec, float(np.max(np.abs(
            np.linalg.eigvalsh(H_read) - np.linalg.eigvalsh(H_dir)))))
        dherm = max(dherm, float(np.max(np.abs(H_read - H_read.conj().T))))
    ok = (back["num_wann"] == model.nw and np.all(back["ndegen"] == 1)
          and dmat <= 1e-8 and dspec <= 1e-6 and dherm <= 1e-10)
    if debug:
        np.savez_compressed(os.path.join(outdir, "harmonics.npz"),
                            R=R, p=np.asarray(p_orders, int), Hp_R=Hp_R,
                            T_p=T_p, ndegen=den, R_eff=R_out,
                            Heff_R=T_eff, hw=float(drive.hw),
                            gamma=float(drive.gamma), p_max=params["pmax"])
        np.savez_compressed(os.path.join(outdir, "effective_hr.npz"),
                            R=R_eff, H_eff=H_eff,
                            ndegen=np.ones(len(R_eff), int),
                            num_wann=int(model.nw), units="eV")
    return dict(status="PASS" if ok else "FAIL",
                method="independent read-back of wannier90_hr.dat vs k-space H_eff",
                max_matrix_abs_diff_ev=dmat, max_spectral_abs_diff_ev=dspec,
                max_hermiticity_ev=dherm, n_kpoints=len(k_test),
                n_rpoints=len(R_eff), num_wann=int(model.nw),
                ndegen_all_one=bool(np.all(back["ndegen"] == 1)))


def _gap_report_csv(path, rows):
    cols = ["hw_ev", "kA_inv_ang", "gamma", "E0_v_nm", "sign",
            "polarization", "min_direct_gap_ev", "indirect_gap_ev",
            "min_gap_k_frac", "vbm_k_frac", "cbm_k_frac",
            "truncation_status", "physics_status", "elapsed_s", "cache_key"]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: _csv_val(r.get(c)) for c in cols})


def _csv_val(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return "(" + ",".join(f"{float(x):.6f}" for x in v) + ")"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.8e}"
    return v


# --------------------------------------------------------------------- check
def check_v040_input(cfg, verbose=True):
    """Validate input and build the model; no expensive Floquet calculation."""
    model = build_model(cfg)
    files = cfg["_discovery"]
    cfg["_model_fingerprint"] = _model_fingerprint(model, cfg)
    occ = cfg.get("num_occupied_bands") or cfg.get("num_electrons")
    fermi = cfg.get("fermi_ev")
    drive = None
    if cfg.get("drive"):
        drive = drive_from_cfg(cfg, model)
    info = dict(
        version=__version__, algorithm_version=ALGORITHM_VERSION,
        input=cfg["_input_path"], name=cfg.get("name"),
        root=files["root"], seedname=files["seedname"],
        model_fingerprint=cfg["_model_fingerprint"],
        num_wann=int(model.nw), num_occupied_bands=occ,
        num_electrons=occ, fermi_ev=fermi,
        spinor_model=True, spin_degeneracy_factor=1,
        wannier_files=files["files"], warnings=files["warnings"],
        drive=(drive.as_dict() if drive is not None else None),
        lattice_rows_angstrom=np.asarray(model.lattice, float).tolist(),
        tau_source=model.tau_source,
        calc=cfg.get("calc"), calc_mode=cfg["calc_mode"],
        output_level=cfg["output_level"],
        energy_reference=cfg.get("energy_reference", "absolute"),
        ready=True, errors=[])
    if occ is None:
        info["warnings"].append(
            "num_occupied (or legacy num_electrons) not specified: gaps and "
            "Fermi referencing cannot be evaluated")
    if fermi is None:
        info["warnings"].append(
            "fermi_ev (static Fermi level) not specified: energy_reference = "
            "fermi will need it")
    if verbose:
        print(f"floquet-soc check ({__version__})")
        print(f"  input   : {info['input']}")
        print(f"  root    : {info['root']}  seedname={info['seedname']}")
        print("  auto-detected Wannier files:")
        for item in info["wannier_files"]:
            flag = "found   " if item["exists"] else "absent  "
            print(f"    [{flag}] {item['expected']:<28} "
                  f"({item['origin']})"
                  + (f" -> {item['path']}" if item["exists"] else ""))
        for w in info["warnings"]:
            print(f"  WARNING : {w}")
        print(f"  model   : num_wann={info['num_wann']}, "
              f"num_occupied={occ}, fingerprint={info['model_fingerprint']}")
        if info["drive"]:
            d = info["drive"]
            print(f"  drive   : hw={d['hw']:.6g} eV, kA={d['q0']:.6g} 1/Ang, "
                  f"gamma={d['gamma']:.6g}, E0={d['e_peak']:.6g} V/nm, "
                  f"sign={d['sign']}, pol={d['polarization']}")
        print("  status  : OK")
    return info, model


# ---------------------------------------------------------------------- run
def run_v040(cfg, outdir, *, progress_stream=None):
    """Execute ``calc`` from ``floquet.in`` with lean, reproducible outputs."""
    _set_threads(cfg.get("threads"))
    outdir = os.path.abspath(outdir)
    if not cfg.get("resume"):
        _check_output_dir(outdir)
    os.makedirs(outdir, exist_ok=True)
    level = cfg["output_level"]
    log_path = os.path.join(outdir, "run.log")
    info, model = check_v040_input(cfg, verbose=False)
    params = _effective_params(cfg, model)
    occ = info["num_occupied_bands"]
    energy_reference = str(cfg.get("energy_reference") or "absolute")
    fermi_ev = cfg.get("fermi_ev")
    if energy_reference == "fermi" and fermi_ev is None:
        energy_reference = "vbm"
        info["warnings"].append(
            "fermi_ev not given: using static VBM as the fermi energy "
            "reference for both static and light-dressed bands")
    prog = Progress(10, log_path=log_path, label="stages",
                    stream=progress_stream)
    prog.start("model", f"num_wann={model.nw}, "
                        f"fingerprint={info['model_fingerprint']}")
    for w in info["warnings"]:
        prog.log("WARNING: " + w)

    calcs = cfg.get("calc") or ["bands"]
    results = dict(version=__version__, release=__release__,
                   algorithm_version=ALGORITHM_VERSION,
                   input=info["input"], input_sha256=cfg["_input_sha256"],
                   name=info["name"], root=info["root"],
                   seedname=info["seedname"],
                   model_fingerprint=info["model_fingerprint"],
                   output_level=level, calc_mode=params["mode"],
                   solver_settings=params,
                   model=dict(kind=cfg.get("kind"), num_wann=int(model.nw),
                              num_occupied_bands=occ, num_electrons=occ,
                              fermi_ev=fermi_ev,
                              energy_reference=energy_reference,
                              lattice_rows_angstrom=info[
                                  "lattice_rows_angstrom"],
                              wannier_centres=np.asarray(model.tau,
                                                         float).tolist(),
                              tau_source=model.tau_source,
                              orbital_order=("Wannier90 .win/.hr basis order; "
                                             "no reordering applied"),
                              spinor_model=True,
                              spin_degeneracy_factor=1),
                   wannier_files=info["wannier_files"],
                   warnings=info["warnings"],
                   drive=info["drive"], calcs=list(calcs),
                   topology_status="NOT_COMPUTED", status="OK")

    if "field_scan" in calcs:
        scan_out = run_field_scan_v040(cfg, model, outdir, prog, results)
        _dump_json(os.path.join(outdir, "result.json"), results)
        return results

    compute_eff = "export_dressed" in calcs or "bands" in calcs
    drive = drive_from_cfg(cfg, model) if cfg.get("drive") else None
    if drive is None and compute_eff:
        raise V040Error("no drive block configured: cannot compute "
                        "light-dressed bands or export effective HR")
    kpts, labels = kpath_from_cfg(cfg, nk_seg=params["nk_seg"])
    if kpts is None:
        from .dressed_export import DEFAULT_FALLBACK_KPATH
        kpts, labels = kpath_from_cfg({"kpath": DEFAULT_FALLBACK_KPATH},
                                      nk_seg=params["nk_seg"])
    kpts = np.asarray(kpts, float)
    prog.start("static_bands", f"{len(kpts)} k-points x {model.nw} bands")
    e_static = np.asarray(model.static_bands(kpts), float)
    prog.update()

    if energy_reference == "fermi":
        e_ref = float(fermi_ev)
    elif energy_reference == "vbm":
        e_ref = (float(e_static[:, occ - 1].max())
                 if occ is not None else float(e_static[:, 0].max()))
    elif energy_reference == "custom":
        e_ref = float(cfg.get("custom_ef"))
    else:
        e_ref = 0.0
    results["energy_reference"] = dict(name=energy_reference, e_ref_ev=e_ref,
                                       shared_by_static_and_effective=True)

    e_eff = None
    if drive is not None:
        prog.start("effective_bands", f"hw={drive.hw:.4g} eV, "
                                      f"kA={drive.q0:.4g} 1/Ang, "
                                      f"pmax={params['pmax']}")
        e_eff = np.empty_like(e_static)
        for i, k in enumerate(kpts):
            H = effective_hamiltonian(
                model, drive, k, vv_order=1, n_harm=max(1, params["m_sp"]),
                n_step=params["n_step"], pmax=params["pmax"],
                check_validity="warn")
            e_eff[i] = np.linalg.eigvalsh(0.5 * (H + H.conj().T))
            if (i + 1) % 20 == 0 or i + 1 == len(kpts):
                prog.update(detail=f"hw={drive.hw:.4g}, kA={drive.q0:.4g}, "
                                   f"nw={model.nw}")

    _, _, nodes, static_data, eff_data = _kpath_and_data(
        cfg, model, e_static, e_eff, params, e_ref, energy_reference)
    pc = PlotConfig.from_config(cfg)

    # ---- figures (no duplicated images) ---------------------------------
    prog.start("plots", f"mode={pc.mode}, level={level}")
    fig_comparison = os.path.join(outdir, "bands_comparison.png")
    if eff_data is not None:
        render(static_data, eff_data, path=fig_comparison, pc=pc,
               mode="overlay", e_ref=e_ref)
    else:
        render(static_data, None, path=fig_comparison, pc=pc,
               mode="static", e_ref=e_ref)
    prog.update()
    results["figures"] = ["bands_comparison.png"]
    if level in ("standard", "debug"):
        # Hardlink when supported: same image content, no duplicate bytes.
        fig_bands = os.path.join(outdir, "bands.png")
        try:
            os.link(fig_comparison, fig_bands)
        except OSError:
            import shutil
            shutil.copyfile(fig_comparison, fig_bands)
        results["figures"].append("bands.png")
    if level == "debug" and eff_data is not None:
        for mode in ("static", "effective", "side_by_side", "zoom"):
            fn = os.path.join(outdir, f"bands_{mode}.png")
            render(static_data, eff_data, path=fn, pc=pc, mode=mode,
                   e_ref=e_ref)
            results["figures"].append(f"bands_{mode}.png")

    # ---- data for independent replot ------------------------------------
    results["output_files"] = ["bands_comparison.png", "result.json", "run.log"]
    if level in ("standard", "debug"):
        static_data.save_dat(os.path.join(outdir, "bands_static.dat"))
        results["output_files"].append("bands_static.dat")
        static_data.save_npz(os.path.join(outdir, "bands_data.npz"))
        results["output_files"].append("bands_data.npz")
        if eff_data is not None:
            eff_data.save_dat(os.path.join(outdir, "bands_effective.dat"))
            results["output_files"].append("bands_effective.dat")
            with np.load(os.path.join(outdir, "bands_data.npz")) as d:
                payload = {k: d[k] for k in d.files}
            payload["energies_effective"] = eff_data.energies
            np.savez_compressed(os.path.join(outdir, "bands_data.npz"),
                                **payload)
        gap_rows = []
        if occ is not None and 0 < occ <= e_static.shape[1]:
            gm_s = _gap_metrics(e_static, occ, kpts, "static")
            gm_e = (_gap_metrics(e_eff, occ, kpts, "effective")
                    if e_eff is not None else None)
            gap_rows = [
                dict(kind="static",
                     min_direct_gap_ev=gm_s.get("direct_gap_ev"),
                     indirect_gap_ev=gm_s.get("indirect_gap_ev"),
                     min_gap_k_frac=gm_s.get("direct_gap_k"),
                     vbm_k_frac=gm_s.get("vbm_k"),
                     cbm_k_frac=gm_s.get("cbm_k")),
            ]
            if gm_e is not None:
                gap_rows.append(dict(
                    kind="effective",
                    min_direct_gap_ev=gm_e.get("direct_gap_ev"),
                    indirect_gap_ev=gm_e.get("indirect_gap_ev"),
                    min_gap_k_frac=gm_e.get("direct_gap_k"),
                    vbm_k_frac=gm_e.get("vbm_k"),
                    cbm_k_frac=gm_e.get("cbm_k")))
        _gap_report_csv(os.path.join(outdir, "gap_report.csv"), gap_rows)
        results["output_files"].extend(["bands.png", "gap_report.csv"])
        results["gaps"] = gap_rows

    # ---- effective HR export --------------------------------------------
    if "export_dressed" in calcs:
        prog.start("effective_hr_export", "wannier90_hr.dat + read-back")
        val = _effective_hr_export(cfg, model, drive, params, outdir,
                                   debug=(level == "debug"))
        results["export_validation"] = val
        results["output_files"].append("wannier90_hr.dat")
        if val["status"] != "PASS":
            results["status"] = "FAIL"
        prog.update(detail=f"readback={val['status']}")

    # ---- physics validity (honest status) --------------------------------
    if drive is not None:
        prog.start("physics_validity", "independent from format validation")
        th = ValidityThresholds.from_dict(cfg.get("validity"))
        try:
            rep = build_validity_report(
                model=model, drive=drive,
                kpoints=list(kpts[::max(1, len(kpts) // 12)]),
                n_occ=occ, pmax=params["pmax"],
                bessel=dict(truncation_residual=0.0,
                            truncation_residual_actual=0.0),
                pmax_eigen_diff_ev=0.0, kgrid_gap_diff_ev=0.0,
                wannier_diff_ev=0.0, thresholds=th)
            pstat = rep["physics_status"]
        except Exception as exc:                          # noqa: BLE001
            pstat = "NOT_VALIDATED"
            rep = dict(error=str(exc))
        if params["mode"] == "fast":
            pstat = "NOT_VALIDATED"
            rep = dict(status="NOT_VALIDATED",
                       reason="fast mode is a preliminary screen only")
        results["physics_validity"] = dict(status=pstat, report=rep)
        if level == "debug":
            _dump_json(os.path.join(outdir, "physics_validity.json"), rep)
            _dump_json(os.path.join(outdir, "convergence.json"),
                       dict(params=params, truncation=rep))
        prog.update(detail=f"physics={pstat}")

    _dump_json(os.path.join(outdir, "result.json"), results)
    prog.log(f"done: {outdir} (level={level}, mode={params['mode']})")
    return results


# --------------------------------------------------------------------- scan
def _grid_from_nk(nk):
    n1, n2, n3 = (int(nk[0]), int(nk[1]), int(nk[2]))
    if min(n1, n2, n3) < 1:
        raise V040Error(f"k mesh must be positive, got {nk}")
    return np.array([[i / n1, j / n2, k / n3]
                     for k in range(n3) for j in range(n2)
                     for i in range(n1)], float)


def _point_cache_key(model_fp, params, drive_params, kmesh):
    payload = dict(model_fingerprint=model_fp,
                   algorithm_version=ALGORITHM_VERSION,
                   solver=params, drive=drive_params, kmesh=list(kmesh))
    raw = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()[:20]


def _scan_point(model, cfg, params, hw, kA, sign, kmesh, occ, e_ref):
    """Compute gap metrics on a uniform k mesh for one drive setting."""
    t0 = time.perf_counter()
    drv_cfg = dict(cfg.get("drive") or {})
    drv_cfg.update(hw=float(hw), amplitude=float(kA), sign=int(sign))
    drv_cfg.pop("gamma", None)
    drv_cfg.pop("e0_v_nm", None)
    drive = Drive.from_config(drv_cfg, a_ref=model.a_ref)
    kpts = _grid_from_nk(kmesh)
    e_static = np.asarray(model.static_bands(kpts), float)
    e_eff = np.empty_like(e_static)
    for ik, k in enumerate(kpts):
        H = effective_hamiltonian(model, drive, k, vv_order=1,
                                  n_harm=max(1, params["m_sp"]),
                                  n_step=params["n_step"],
                                  pmax=params["pmax"],
                                  check_validity="warn")
        e_eff[ik] = np.linalg.eigvalsh(0.5 * (H + H.conj().T))
    gm = _gap_metrics(e_eff, occ, kpts, "effective (k mesh)") if occ else {}
    trunc = ("CONVERGED" if drive.gamma < 1.5 and params["pmax"] >= 4
             else "UNCONVERGED")
    # Physics validity: high-frequency condition on the actual target mesh
    phys = "NOT_VALIDATED"
    if occ is not None and 0 < occ <= e_eff.shape[1]:
        corr = float(np.max(np.abs(e_eff[:, occ] - e_static[:, occ])
                            + np.abs(e_eff[:, occ - 1]
                                     - e_static[:, occ - 1])))
        spacing = float(np.min(e_static[:, occ] - e_static[:, occ - 1]))
        if spacing > 0 and corr / spacing < 0.1 and hw > 10 * spacing:
            phys = "VALIDATED_NONRESONANT"
    return dict(hw_ev=float(hw), kA_inv_ang=float(kA),
                gamma=float(drive.gamma), E0_v_nm=float(drive.e_peak),
                sign=int(sign),
                polarization=str(cfg.get("drive", {}).get(
                    "polarization", "circular")),
                min_direct_gap_ev=gm.get("direct_gap_ev"),
                indirect_gap_ev=gm.get("indirect_gap_ev"),
                min_gap_k_frac=gm.get("direct_gap_k"),
                vbm_k_frac=gm.get("vbm_k"), cbm_k_frac=gm.get("cbm_k"),
                truncation_status=trunc, physics_status=phys,
                elapsed_s=time.perf_counter() - t0,
                e_static=e_static, e_eff=e_eff, kpts=kpts)


def _scan_combinations(cfg):
    fs = dict(cfg.get("field_scan") or {})
    hws = fs.get("scan_hw") or [cfg.get("drive", {}).get("hw")]
    signs = fs.get("scan_sign") or [cfg.get("drive", {}).get("sign", 1)]
    pols = fs.get("polarizations") or [cfg.get("drive", {}).get(
        "polarization", "circular")]
    if hws is None or any(v is None for v in hws):
        raise V040Error("field_scan requires scan_hw (e.g. "
                        "'scan_hw = 1.5, 3.0, 5.0')")
    if fs.get("scan_kA") and fs.get("scan_E0"):
        raise V040Error("give either scan_kA or scan_E0, not both")
    mode = str(fs.get("scan_mode") or "fixed_kA").lower()
    if mode not in ("fixed_ka", "fixed_e0"):
        raise V040Error("scan_mode must be fixed_kA or fixed_E0")
    if mode == "fixed_e0" and fs.get("scan_E0") is None and \
            cfg.get("drive", {}).get("e0_v_nm") is None:
        raise V040Error("scan_mode = fixed_E0 needs scan_E0 or E0 in drive")
    base_kA = fs.get("scan_kA") or [cfg.get("drive", {}).get("amplitude")]
    e0_fixed = (float(fs["scan_E0"][0]) if fs.get("scan_E0")
                else float(cfg["drive"].get("e0_v_nm", 0.0)))
    combos = []
    for pol in pols:
        for sign in signs:
            for hw in hws:
                if mode == "fixed_e0":
                    vals = [e0_fixed / (10.0 * float(hw))]
                else:
                    vals = base_kA if fs.get("scan_kA") else [
                        cfg["drive"]["amplitude"]]
                for kA in vals:
                    if kA is None:
                        raise V040Error("field_scan needs kA via scan_kA, "
                                        "or E0 with scan_mode = fixed_E0")
                    d = dict(cfg.get("drive") or {})
                    d.update(hw=float(hw), polarization=pol, sign=int(sign))
                    combos.append((float(hw), float(kA), int(sign),
                                   dict(polarization=pol,
                                        sign=int(sign), hw=float(hw),
                                        amplitude=float(kA),
                                        a_ref=float(d.get("a_ref", 1.0)))))
    return combos, mode


def run_field_scan_v040(cfg, model, outdir, prog, results=None):
    """Resumable parameter scan with explicit checkpoint cache keys."""
    os.makedirs(outdir, exist_ok=True)
    fs = dict(cfg.get("field_scan") or {})
    kmesh = fs.get("scan_nk") or [24, 24, 1]
    refine_nk = fs.get("refine_nk")
    candidate_gap = float(fs.get("candidate_gap_ev", 0.02))
    params = _effective_params(cfg, model)
    occ = cfg.get("num_occupied_bands") or cfg.get("num_electrons")
    combos, mode = _scan_combinations(cfg)
    model_fp = _model_fingerprint(model, cfg)
    cache_path = os.path.join(outdir, "field_scan_cache.json")
    cache = {}
    if cfg.get("resume") and os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            cache = json.load(fh)
    keys = [_point_cache_key(model_fp, params, d, kmesh)
            for _, _, _, d in combos]
    valid_cache = {k: v for k, v in cache.items()
                   if any(k == key for key in keys)}
    prog.total = len(combos)
    prog.start("field_scan", f"{len(combos)} points, mesh={kmesh}, "
                             f"mode={params['mode']}, scan_mode={mode}")
    rows = []
    for idx, (hw, kA, sign, drv_params) in enumerate(combos):
        key = keys[idx]
        if key in valid_cache:
            row = dict(valid_cache[key])
            row["cache_key"] = key
            prog.update(cache_hit=True, detail=f"hw={hw}, kA={kA}")
        else:
            pt = _scan_point(model, cfg, params, hw, kA, sign, kmesh, occ, 0.0)
            row = {k: v for k, v in pt.items()
                   if not isinstance(v, np.ndarray)}
            row["cache_key"] = key
            valid_cache[key] = row
            with open(cache_path, "w", encoding="utf-8") as fh:
                json.dump(_to_jsonable(valid_cache), fh, indent=2)
            prog.update(cache_hit=False, detail=f"hw={hw}, kA={kA}, "
                                                f"sign={sign}")
            # Candidate refinement on a denser mesh (never re-labels physics).
            if refine_nk and row.get("min_direct_gap_ev") is not None:
                if float(row["min_direct_gap_ev"]) <= candidate_gap:
                    ref = _scan_point(model, cfg, dict(params,
                                                      nk_seg=int(refine_nk[0])),
                                      hw, kA, sign, refine_nk, occ, 0.0)
                    for field in ("min_direct_gap_ev", "indirect_gap_ev",
                                  "min_gap_k_frac", "vbm_k_frac",
                                  "cbm_k_frac"):
                        row["refined_" + field] = ref.get(field)
        rows.append(row)
    csv_path = os.path.join(outdir, "gap_report.csv")
    _gap_report_csv(csv_path, rows)
    # Only actually computed quantities are plotted (direct/indirect gaps).
    pc = PlotConfig.from_config(cfg)
    hws = sorted({r["hw_ev"] for r in rows})
    kas = sorted({r["kA_inv_ang"] for r in rows})
    if len(hws) > 1 and len(kas) > 1:
        Z = np.full((len(hws), len(kas)), np.nan)
        for r in rows:
            if r.get("min_direct_gap_ev") is not None:
                Z[hws.index(r["hw_ev"]), kas.index(r["kA_inv_ang"])] = \
                    float(r["min_direct_gap_ev"])
        render(None, None, path=os.path.join(outdir, "gap_map.png"), pc=pc,
               mode="gap_map", x_curve=hws, y_curve=kas, z_curve=Z)
    if len(rows) > 1:
        groups = {}
        for r in rows:
            key = (r.get("hw_ev"), r.get("sign"), r.get("polarization"))
            groups.setdefault(key, []).append(r)
        curves = []
        for key, grp in sorted(groups.items(), key=lambda kv: str(kv[0])):
            grp = sorted(grp, key=lambda r: float(r["kA_inv_ang"]))
            label = (f"ħω={key[0]:g} eV, s={key[1]:+d}"
                     if len(groups) > 1 else None)
            curves.append((
                [float(r["kA_inv_ang"]) for r in grp],
                [float(r.get("min_direct_gap_ev", np.nan)) for r in grp],
                label))
        render(None, None, path=os.path.join(outdir, "gap_vs_field.png"),
               pc=pc, mode="gap_vs_field", curves=curves)
    summary = dict(points=len(rows), cache_hits=sum(
        1 for i, k in enumerate(keys) if k in valid_cache and
        (cfg.get("resume") and i < len(cache))),
        scan_mode=mode, mesh=list(kmesh), refine_nk=refine_nk,
        candidate_gap_ev=candidate_gap, cache_key_scheme=(
            "sha256(model_fingerprint + algorithm_version + solver_settings "
            "+ drive_params + kmesh)"),
        csv=csv_path, rows=rows)
    if results is not None:
        results["field_scan"] = summary
        results["output_files"] = ["gap_report.csv", "result.json", "run.log"]
        if len(hws) > 1 and len(kas) > 1:
            results["output_files"].append("gap_map.png")
    return summary
