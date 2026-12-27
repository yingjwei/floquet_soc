# -*- coding: utf-8 -*-
"""Input-file driven calculation runners (the ``run`` command backend).

Each ``calc`` name in the input file dispatches to one runner here.  The
runners share one material model and write self-contained output directories
``<out>/<name>/<calc>/`` with npz data, a figure, and a PASS/FAIL report
(:class:`floquet_soc.core.validation.ValidationReport`).
"""
from __future__ import annotations

import json
import os

import numpy as np

from ..core.validation import ValidationReport, PASS, WARN, FAIL, SKIP
from ..core.provenance import collect as prov_collect, write as prov_write

CALC_NAMES = ("validate", "bands", "export_dressed", "mnosp", "field_scan")


def _mesh2d(nk) -> np.ndarray:
    """Uniform 2D mesh (n1*n2, 3) in fractional coordinates, kz = 0."""
    n1, n2 = int(nk[0]), int(nk[1])
    return np.array([[x / n1, y / n2, 0.0]
                     for y in range(n2) for x in range(n1)])


def _drive(cfg, model):
    """Drive from the config, or None when no drive block is present."""
    if not cfg.get("drive"):
        return None
    from ..drives.peierls import drive_from_cfg
    return drive_from_cfg(cfg, model)


def run_calc_validate(cfg, model, outdir, input_path=None):
    """Minimal input sanity report (the model is already built by ``run``)."""
    name = cfg.get("name", "material")
    rep = ValidationReport(f"validate: {name}")
    try:
        prov_write(prov_collect(input_path or "<input>", cfg), outdir)
    except Exception:                                     # noqa: BLE001
        pass
    rep.add("model_parse", PASS,
            f"kind={cfg.get('kind')}, num_wann={getattr(model, 'nw', None)}")
    if cfg.get("kind") == "wannier90":
        herr = model.hermiticity_errors()
        rep.add("Hk_hermiticity",
                PASS if herr["Hk_hermiticity_expanded"] < 1e-10 else FAIL,
                f"max|H(k)-H(k)^dag| = {herr['Hk_hermiticity_expanded']:.2e}")
        from ..core.input_validation import inspect_wannier_input
        ia = inspect_wannier_input(cfg, model)
        fc_out = os.path.join(outdir, "input_validation.json")
        with open(fc_out, "w", encoding="utf-8") as fh:
            json.dump(ia, fh, ensure_ascii=False, indent=2)
        rep.add("spinor_identification",
                PASS if ia["num_wann"] is not None else FAIL,
                f"num_wann={ia['num_wann']}, spinors={ia['spinors']} "
                f"({ia['spinors_source']})")
        occ = ia["occupancy"]
        rep.add("occupied_band_count",
                PASS if occ["num_electrons"] is not None else WARN,
                f"num_electrons={occ['num_electrons']} -> "
                f"{occ['n_occupied_bands']} occupied spinor bands "
                f"(no division by 2)")
        km = ia["kmesh"]
        rep.add("kmesh_gamma",
                PASS if km.get("has_gamma") else WARN,
                f"n_kpts={km.get('n_kpts')}, mp_grid={km.get('mp_grid')}, "
                f"has_gamma={km.get('has_gamma')} ({km.get('source')})")
        wsv = ia["wsvec"]
        rep.add("wsvec_interpolation",
                PASS, f"present={wsv['available']}, "
                      f"use_ws_distance={wsv['use_ws_distance']}, "
                      f"applied={wsv['applied_to_model']}, "
                      f"source={wsv['source']}")
        wot = ia["wout"]
        if not wot["found"]:
            rep.add("wannier_convergence_records", WARN,
                    "wannier90 .wout missing: disentanglement/localisation "
                    "convergence not checked")
        else:
            ok_dis = wot["disentanglement"]["converged"] is not False
            ok_loc = wot["localisation"]["converged"] is not False
            rep.add("wannier_convergence_records",
                    PASS if (ok_dis and ok_loc) else WARN,
                    f"disentanglement_converged="
                    f"{wot['disentanglement']['converged']}, "
                    f"localisation_converged="
                    f"{wot['localisation']['converged']}")
        rep.add("input_completeness",
                PASS if ia["counts"]["errors"] == 0 and
                ia["counts"]["warnings"] == 0 else
                (FAIL if ia["counts"]["errors"] else WARN),
                f"status={ia['status']}; issues="
                + ("; ".join(x["code"] for x in ia["issues"]) or "none"))
    if cfg.get("drive"):
        rep.add("drive_config", PASS,
                f"hw={cfg['drive'].get('hw')}, "
                f"polarization={cfg['drive'].get('polarization')}")
    rep.print()
    rep.save(outdir, "validate")
    return rep


def run_calc_bands(cfg, model, outdir):
    """Static and light-dressed (effective) bands along the input k-path."""
    from ..core.model_factory import kpath_from_cfg, numerics_from_cfg
    from ..solvers.effective import effective_hamiltonian
    from .dressed_export import DEFAULT_FALLBACK_KPATH

    name = cfg.get("name", "material")
    rep = ValidationReport(f"bands: {name}")
    kpts, labels = kpath_from_cfg(cfg)
    kpath_source = "config kpath"
    if kpts is None:
        kpts, labels = kpath_from_cfg({"kpath": DEFAULT_FALLBACK_KPATH})
        kpath_source = "default G-X-M-G"
    kpts = np.asarray(kpts, float)
    energies = np.asarray(model.static_bands(kpts), float)
    drive = _drive(cfg, model)
    eff = None
    if drive is not None:
        num = numerics_from_cfg(cfg, model)
        n_harm = max(1, int(num.get("m_sp", 3)))
        n_step = int(num["n_step"])
        pmax = num.get("pmax")
        eff = np.empty_like(energies)
        for i, k in enumerate(kpts):
            H = effective_hamiltonian(
                model, drive, k, vv_order=1, n_harm=n_harm,
                n_step=n_step, pmax=pmax, check_validity="warn")
            eff[i] = np.linalg.eigvalsh(0.5 * (H + H.conj().T))
        rep.add("drive", PASS,
                f"effective bands with hw={drive.hw}, gamma={drive.gamma}, "
                f"n_harm={n_harm}, n_step={n_step}")
    from ..core.geometry import kpath_distance, sym_node_indices
    from ..core.band_data import BandData
    from ..core.plot_config import PlotConfig
    from ..band_plot import render

    lat = getattr(model, "lattice", None)
    lat = np.eye(3) if lat is None else np.asarray(lat, float)
    x = kpath_distance(kpts, lat)
    node_indices = sym_node_indices(len(kpts), labels,
                                    nk_seg=cfg.get("nk_seg"))

    from ..core.band_data import vbm_from_data
    occ = cfg.get("num_occupied_bands") or cfg.get("num_electrons")
    _ref_data = BandData(x=x, energies=np.asarray(energies, float),
                         metadata=dict(num_occupied_bands=occ))
    energy_reference = str(cfg.get("energy_reference") or "absolute")
    if energy_reference == "fermi":
        e_ref = (float(cfg["fermi_ev"])
                 if cfg.get("fermi_ev") is not None
                 else vbm_from_data(_ref_data))
    elif energy_reference == "vbm":
        e_ref = vbm_from_data(_ref_data)
    elif energy_reference == "custom":
        e_ref = (float(cfg["custom_ef"])
                 if cfg.get("custom_ef") is not None
                 else vbm_from_data(_ref_data))
    else:
        e_ref = 0.0
    pc = PlotConfig.from_config(cfg)
    if cfg.get("band_window") is not None and pc.window is None:
        pc = pc.replaced(emin=cfg["band_window"][0],
                         emax=cfg["band_window"][1])

    def _band_data(arr, note):
        return BandData(
            x=x, energies=np.asarray(arr, float), kpts=kpts,
            labels=list(labels or []), node_indices=node_indices,
            lattice=lat, energy_reference=energy_reference, e_ref=e_ref,
            name=name, note=note,
            metadata=dict(kpath_source=kpath_source,
                          num_wann=int(arr.shape[1]), nk=len(kpts),
                          num_occupied_bands=occ))

    def _write(fn, data):
        with open(os.path.join(outdir, fn), "w", encoding="utf-8") as f:
            f.write("# format: floquet_soc-band-v0.4-dat\n")
            f.write(f"# bands ({data.note}): x kx ky kz E1..En (eV)\n")
            f.write(f"# kpath_source: {kpath_source}\n")
            f.write("# energy_unit: eV\n")
            f.write(f"# energy_reference: {data.energy_reference}\n")
            f.write(f"# e_ref_ev: {data.e_ref:.12e}\n")
            f.write(f"# labels: {' '.join(data.labels)}\n")
            f.write("# node_indices: "
                    + " ".join(str(i) for i in data.node_indices) + "\n")
            f.write("# lattice_rows_angstrom: " + json.dumps(lat.tolist()) + "\n")
            for i, k in enumerate(kpts):
                vals = " ".join(f"{v:.12e}" for v in data.energies[i])
                f.write(f"{x[i]:.12e} {k[0]:.10f} {k[1]:.10f} {k[2]:.10f} "
                        f"{vals}\n")

    static_data = _band_data(energies, "static")
    eff_data = _band_data(eff, "first-order van Vleck") if eff is not None \
        else None
    _write("bands_static.dat", static_data)
    static_data.save_npz(os.path.join(outdir, "bands_static.band.npz"))
    if eff_data is not None:
        _write("bands_effective.dat", eff_data)
        eff_data.save_npz(os.path.join(outdir, "bands_effective.band.npz"))
    try:
        render(static_data, None, path=os.path.join(outdir, "bands_static.png"),
               pc=pc, mode="static", e_ref=e_ref)
        render(static_data, eff_data,
               path=os.path.join(outdir, "bands_comparison.png"),
               pc=pc, mode=(pc.mode if pc.mode in ("overlay", "side_by_side",
                                                   "zoom") else "overlay"),
               e_ref=e_ref, n_occ=occ)
        if eff_data is not None:
            render(static_data, eff_data,
                   path=os.path.join(outdir, "bands_effective.png"),
                   pc=pc, mode="effective", e_ref=e_ref)
        rep.add("plots", PASS,
                f"PNG bands written via shared BandData/PlotConfig "
                f"({static_data.n_bands} bands, {energy_reference} reference)")
    except Exception as exc:                              # noqa: BLE001
        rep.add("plots", WARN, f"plotting failed: {exc}")
    _write_npz(outdir, "bands.npz", dict(kpts=kpts, x=x,
                                         energies_static=energies,
                                         energies_effective=eff,
                                         labels=np.array(labels or []),
                                         node_indices=np.array(node_indices),
                                         e_ref_ev=e_ref,
                                         energy_reference=energy_reference))
    rep.add("bands_written", PASS,
            f"{len(kpts)} k points, {energies.shape[1]} bands, "
            f"kpath={kpath_source}, labels={labels}")
    rep.print()
    rep.save(outdir, "bands")
    return rep


def run_calc_export_dressed(cfg, model, outdir):
    """Run the light-dressed export (wannier90_hr.dat + reports)."""
    from .dressed_export import DressedExportError, run_export

    name = cfg.get("name", "material")
    rep = ValidationReport(f"export_dressed: {name}")
    sub = os.path.join(outdir, "export")
    cfg_path = os.path.join(outdir, "resolved_config.json")
    with open(cfg_path, "w", encoding="utf-8") as handle:
        json.dump(cfg, handle, ensure_ascii=False, indent=2, default=str)
    try:
        res = run_export(cfg_path, sub, run_id=name,
                         args_record=["floquet-soc", "run", "<input>"])
    except DressedExportError as exc:
        rep.add("export", FAIL, str(exc))
        rep.print()
        rep.save(outdir, "export_dressed")
        return rep
    val_status = res["validation"]["status"]
    rep.add("readback_validation",
            PASS if val_status == "PASS" else FAIL,
            f"wannier90_hr.dat independent read-back: {val_status}; "
            f"convergence: {res['convergence']}")
    info_ok = os.path.isfile(os.path.join(sub, "model_info.json"))
    rep.add("model_info", PASS if info_ok else FAIL,
            "model_info.json (lattice, Wannier centres, orbital order, "
            "drive and solver metadata)" if info_ok
            else "model_info.json missing")
    pstat = res.get("physics_status", "NOT_VALIDATED")
    rep.add("physics_validity",
            PASS if pstat == "VALIDATED_NONRESONANT" else WARN,
            f"physics reliability: {pstat} (separate from the format "
            f"status {val_status}; see physics_validity.json; "
            f"NOT_VALIDATED is a caveat and does not block the export)")
    tstat = res.get("tracking_status", "SKIPPED")
    rep.add("state_tracking", PASS if tstat == "OK" else WARN,
            f"Floquet state tracking (zero-field continuation): {tstat}")
    rep.print()
    rep.save(outdir, "export_dressed")
    return rep


def _plot_optics(hv, curves, outdir, filename, ylabel):
    """Publication-style response spectrum, PNG only (no PDF/SVG)."""
    from .. import plotting as P
    T = P.tokens("band")
    with P.apply("band"):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(T["fig_w"], T["fig_h"]))
        for label, y in curves:
            ax.plot(hv, np.real(np.asarray(y)), linewidth=T["band_lw"],
                    label=label)
        ax.axhline(0.0, color=T["black"], linestyle=T["kgrid_ls"],
                   linewidth=T["kgrid_lw"])
        ax.set_xlabel("Photon energy (eV)")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=T["legend_fs"])
        P.save_png(fig, os.path.join(outdir, filename))


def run_calc_mnosp(cfg, model, outdir):
    """Nonlinear optical response (``calc = mnosp``).

    Python implementation of ``Wan2Optics.m`` + the ShiftCurrent /
    InjectCurrent / SHG / OptSpintork family from mNOSP_NLOSimulPack.  The
    Fermi level is derived from ``ne_per_cell`` by
    :func:`floquet_soc.mnosp.fermi.find_fermi_level` -- it is never assumed
    to be zero (the mistake that previously mis-read the benchmark material's gap).
    """
    from ..mnosp.fermi import band_gap, find_fermi_level
    from ..mnosp.kinematics import band_kinematics
    from ..mnosp.responses import (injection_current, shift_current,
                                   shg_tensor)
    from ..mnosp.spin_torque import (optical_spin_torque_inj,
                                     optical_spin_torque_shift)

    name = cfg.get("name", "material")
    rep = ValidationReport(f"mnosp: {name}")
    block = cfg.get("optics") or {}
    nk = tuple(int(v) for v in block.get("nk", (9, 9)))
    eta = float(block.get("eta", 0.05))
    hv = np.linspace(float(block.get("hv_min", 0.1)),
                     float(block.get("hv_max", 3.0)),
                     int(block.get("n_hv", 60)))
    ne = int(block.get("ne_per_cell") or cfg.get("num_electrons") or 0)
    if ne <= 0:
        raise ValueError("opt_ne (or num_electrons) is required for "
                         "calc = mnosp")
    kpts = _mesh2d(nk)
    Enk = np.asarray(model.static_bands(kpts), float)
    mu, _gap = find_fermi_level(Enk, ne, smearing=eta)
    ginfo = band_gap(Enk, mu)
    rep.add("fermi_level", PASS,
            f"E_F = {mu:+.4f} eV from ne_per_cell = {ne} "
            f"(derived, not assumed zero)")
    rep.add("band_gap", PASS if ginfo["gap"] > 0 else WARN,
            f"{ginfo['type']} gap = {ginfo['gap']:.4f} eV "
            f"(VBM {ginfo['vbm']:+.4f}, CBM {ginfo['cbm']:+.4f}); "
            f"mesh {nk[0]}x{nk[1]} includes Gamma")

    solver = str(block.get("solver") or "static").lower()
    drive = _drive(cfg, model) if solver != "static" else None
    hk_builder = None
    if solver == "van_vleck":
        if drive is None:
            raise ValueError("opt_solver = van_vleck needs a drive block")
        from ..mnosp.van_vleck import van_vleck_hamiltonian
        nq = int(block.get("n_harm", 1))
        nstep = int(block.get("n_step", 120))

        def hk_builder(k):  # noqa: F811  (closure over drive/nq/nstep)
            return van_vleck_hamiltonian(model, drive, k, nq=nq,
                                         n_step=nstep)
    elif solver not in ("static",):
        raise ValueError(f"unknown opt_solver {solver!r} "
                         f"(static/van_vleck)")

    # (a, b, c): output direction + two polarizations. b==c -> LPL,
    # b!=c -> CPL.  Column 4 (1-based spin axis 3 = s_z) for the current
    # responses that need an explicit spin/orbital direction.
    direct = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 1], [1, 1, 0]], int)
    direct4 = np.hstack([direct, np.full((len(direct), 1), 3)])
    nk_tot = len(kpts)
    shift = np.zeros((len(direct), len(hv)), complex)
    inj_c = np.zeros_like(shift)
    inj_s = np.zeros_like(shift)
    shg_i = np.zeros((len(hv), len(direct)), complex)
    shg_c = np.zeros_like(shg_i)
    torq_inj = np.zeros_like(shift)
    torq_shift = np.zeros_like(shift)
    for k in kpts:
        kin = band_kinematics(model, k, eta=eta, ef=mu,
                              hk_builder=hk_builder)
        shift += shift_current(kin, hv, direct)[:, :, 0] / nk_tot
        inj = injection_current(kin, hv, direct4)
        inj_c += inj["charge"][:, :, 0] / nk_tot
        inj_s += inj["spin"][:, :, 0] / nk_tot
        shg = shg_tensor(kin, hv, direct)
        shg_i += shg["i"] / nk_tot
        shg_c += shg["c"] / nk_tot
        torq_inj += optical_spin_torque_inj(kin, hv, direct)[:, :, 0] / nk_tot
        torq_shift += optical_spin_torque_shift(kin, hv, direct)[:, :, 0] / nk_tot

    out = dict(hv=hv, shift=shift, injection_charge=inj_c,
               injection_spin=inj_s, shg_i=shg_i, shg_c=shg_c,
               torque_inj=torq_inj, torque_shift=torq_shift,
               fermi_level=mu, gap=ginfo["gap"], eta=eta,
               ne_per_cell=ne, nk=np.array(nk), solver=solver,
               direct=direct)
    _write_npz(outdir, "optics.npz", out)
    _plot_optics(hv, [(f"dir {tuple(int(x) for x in d)}", shift[i])
                      for i, d in enumerate(direct)], outdir,
                 "shift_current.png", "Shift current (arb.)")
    _plot_optics(hv, [("charge", inj_c[0]), ("spin", inj_s[0])], outdir,
                 "injection_current.png", "Injection current (arb.)")
    _plot_optics(hv, [("i-type (T-even)", shg_i[:, 0]),
                      ("c-type (T-odd)", shg_c[:, 0])], outdir,
                 "shg.png", "SHG tensor (arb.)")
    _plot_optics(hv, [("injection", torq_inj[0]),
                      ("shift", torq_shift[0])], outdir,
                 "spin_torque.png", "Optical spin torque (arb.)")
    arrays = [shift, inj_c, inj_s, shg_i, shg_c, torq_inj, torq_shift]
    finite = all(np.all(np.isfinite(a)) for a in arrays)
    rep.add("response_finite", PASS if finite else FAIL,
            f"all {len(arrays)} second-order spectra finite "
            f"(solver={solver}, {nk_tot} k points, {len(hv)} photon energies)")
    rep.add("plot_format", PASS,
            "4 figures written as PNG only (PDF/SVG disabled by project rule)")
    rep.print()
    rep.save(outdir, "mnosp")
    return rep


def run_calc_field_scan(cfg, model, outdir):
    """Tiered light-field gap scan + exact Floquet cross-checks."""
    from .field_gaps import (DEFAULT_GRIDS, run_field_gap_scan)
    from ..solvers.validity import ValidityThresholds

    name = cfg.get("name", "material")
    rep = ValidationReport(f"field_scan: {name}")
    block = cfg.get("field_scan") or {}
    try:
        th = ValidityThresholds.from_dict(cfg.get("validity"))
        report = run_field_gap_scan(
            cfg, model, outdir,
            grids=tuple(block.get("grids", DEFAULT_GRIDS)),
            polarizations=block.get("polarizations"),
            do_exact=bool(block.get("do_exact", True)),
            exact_points=block.get("exact_points"),
            n_exact_candidates=int(block.get("n_exact_candidates", 2)),
            exact_n_harm=int(block.get("exact_n_harm", 3)),
            exact_n_step=block.get("exact_n_step"),
            exact_n_fields=int(block.get("exact_n_fields", 4)),
            pmax=block.get("pmax"),
            candidate_gap_ev=float(block.get("candidate_gap_ev", 0.05)),
            converged_ev=float(block.get("converged_ev", 1.0e-3)),
            n_refine_centers=int(block.get("n_refine_centers", 3)),
            local_n=int(block.get("local_n", 11)),
            refinement_rounds=int(block.get("refinement_rounds", 2)),
            cache_dir=block.get("cache_dir"),
            ellipticities=tuple(block.get("ellipticities",
                                          (0.25, 0.5, 0.75, 1.0))),
            thresholds=th)
    except Exception as exc:                              # noqa: BLE001
        rep.add("field_scan", FAIL, str(exc))
        rep.print()
        rep.save(outdir, "field_scan")
        return rep
    rep.add("technical", PASS,
            f"{len(report['variants'])} polarization variant(s), grids "
            f"{report['scan_settings']['grids']}; files gap_report.json, "
            f"field_scan.csv, candidate_points.csv, convergence.json, "
            f"validation.json")
    rep.add("physics_reliability",
            PASS if report["physics_status"] == "VALIDATED_NONRESONANT"
            else WARN,
            f"{report['physics_status']}: {report['physics_description']}")
    if report.get("unresolved_gaps_near_numerical_resolution"):
        rep.add("gap_resolution", WARN,
                f"{len(report['unresolved_gaps_near_numerical_resolution'])} "
                f"exact gap(s) are comparable to the "
                f"{report['scan_settings']['numerical_resolution_ev'] * 1000:.0f}"
                f" meV numerical resolution")
    rep.add("topology", SKIP, report["topology_status"])
    rep.print()
    rep.save(outdir, "field_scan")
    return rep


_RUNNERS = {
    "validate": run_calc_validate,
    "bands": run_calc_bands,
    "export_dressed": run_calc_export_dressed,
    "field_scan": run_calc_field_scan,
    "mnosp": run_calc_mnosp,
}


def _write_npz(outdir, stem, payload):
    os.makedirs(outdir, exist_ok=True)
    np.savez_compressed(os.path.join(outdir, stem), **payload)


def _archive_input(cfg, outdir, input_path=None):
    """Make the calc folder self-contained: input file copy + config snapshot.

    Every output folder carries its own input (the keyword file and the
    resolved config), so ``outputs/<material>/<property>/`` is a complete,
    reproducible record of one calculation.
    """
    if input_path and os.path.isfile(input_path):
        dest = os.path.join(outdir, os.path.basename(input_path))
        with open(input_path, "rb") as src, open(dest, "wb") as dst:
            dst.write(src.read())
    with open(os.path.join(outdir, "config.json"), "w",
              encoding="utf-8") as handle:
        json.dump(cfg, handle, ensure_ascii=False, indent=2, default=str)


def run_all(cfg, model, outroot, input_path=None, overwrite=False):
    """Execute every calc named in ``cfg["calc"]``, in file order.

    Existing non-empty output directories are refused unless ``overwrite``
    is True: historical results are never silently overwritten.
    """
    name = cfg.get("name", "material")
    calcs = cfg.get("calc") or ["validate"]
    unknown = [c for c in calcs if c not in _RUNNERS]
    if unknown:
        raise ValueError(
            f"unknown calc name(s): {', '.join(unknown)}; known: "
            f"{', '.join(_RUNNERS)}")
    for calc in calcs:
        target = os.path.join(outroot, name, calc)
        if (not overwrite and os.path.isdir(target)
                and os.listdir(target)):
            raise ValueError(
                f"output directory {target} exists and is not empty; "
                f"refusing to overwrite (choose another --outdir or pass "
                f"overwrite explicitly)")
    reports = {}
    for calc in calcs:
        outdir = os.path.join(outroot, name, calc)
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "run.json"), "w",
                  encoding="utf-8") as handle:
            json.dump({"calc": calc, "name": name,
                       "input": input_path}, handle, ensure_ascii=False,
                      indent=2)
        _archive_input(cfg, outdir, input_path=input_path)
        if calc == "validate":
            reports[calc] = _RUNNERS[calc](cfg, model, outdir,
                                           input_path=input_path)
        else:
            reports[calc] = _RUNNERS[calc](cfg, model, outdir)
    return reports
