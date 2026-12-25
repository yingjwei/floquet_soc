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
from ..observables.topology import (TopologyError, berry_curvature_mesh,
                                    chern_states, cumulative_conductivity,
                                    hamiltonian_fn, spin_chern_states,
                                    spin_curvature_mesh, spin_operator_fn)
from ..observables.edge import edge_map
from ..observables.scan_topology import run_scan as run_topology_scan
from ..cli_plotting import (plot_berry_map, plot_conductivity,
                            plot_edge_spectrum, plot_chern_scan)

CALC_NAMES = ("validate", "topology", "edge", "scan_topology", "mnosp")


def _drive(cfg, model):
    """Drive from the config, or None when no drive block is present."""
    if not cfg.get("drive"):
        return None
    from ..drives.peierls import drive_from_cfg
    return drive_from_cfg(cfg, model)


def _default_solver(cfg, drive, block):
    solver = block.get("solver")
    if solver:
        return solver
    return "sambe" if drive is not None else "static"


def _n_occ(cfg, block):
    occ = block.get("occupied") or cfg.get("num_electrons")
    if not occ:
        raise TopologyError(
            "occupied (or num_electrons) is required for topology/edge/"
            "scan_topology calculations")
    return int(occ)


def _energy_window(cfg, block, default=(-1.0, 1.0)):
    emin = block.get("emin")
    emax = block.get("emax")
    if emin is None or emax is None:
        win = cfg.get("band_window")
        if win is None:
            return default
        return float(win[0]), float(win[1])
    return float(emin), float(emax)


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
    if cfg.get("drive"):
        rep.add("drive_config", PASS,
                f"hw={cfg['drive'].get('hw')}, "
                f"polarization={cfg['drive'].get('polarization')}")
    rep.print()
    rep.save(outdir, "validate")
    return rep


def run_calc_topology(cfg, model, outdir):
    name = cfg.get("name", "material")
    rep = ValidationReport(f"topology: {name}")
    block = cfg.get("topology") or {}
    nk = tuple(int(v) for v in block.get("nk", (101, 101)))
    drive = _drive(cfg, model)
    solver = _default_solver(cfg, drive, block)
    n_occ = _n_occ(cfg, block)
    n_harm = int(block.get("n_harm", 3))
    pmax = block.get("pmax")
    if pmax is None:
        pmax = n_harm
    hfn = hamiltonian_fn(model, drive, solver, n_harm=n_harm, pmax=pmax)
    hw = drive.hw if drive is not None else 0.0

    chern = chern_states(model, hfn, nk, n_occ, solver=solver, hw=hw,
                         n_harm=n_harm)
    rep.add("chern", PASS if abs(chern - round(chern)) < 1e-6 else WARN,
            f"C = {chern:+.6f} (mesh {nk[0]}x{nk[1]}, solver={solver}, "
            f"occupied={n_occ})")

    emin, emax = _energy_window(cfg, block)
    nE = int(block.get("nE", 201))
    res = berry_curvature_mesh(model, hfn, nk, solver=solver, hw=hw,
                               n_harm=n_harm)
    e_grid, sig_xy, omega_sum = cumulative_conductivity(res, emin, emax, nE)
    rep.add("berry_sum_rule",
            PASS if abs(omega_sum) < 1e-5 else FAIL,
            f"sum of Omega over the full mesh/2pi = {omega_sum:.2e} "
            f"(vanishes for a finite set of bands; near-degenerate pairs "
            f"are skipped, so 1e-5 is the practical zero)")
    emid = e_grid[nE // 2]
    rep.add("ahc_plateau",
            PASS if abs(sig_xy[nE // 2] - chern) < 0.05 else WARN,
            f"sigma_xy(E={emid:+.3f}) = {sig_xy[nE // 2]:+.4f} e^2/h "
            f"(Chern {chern:+.4f})")

    out = dict(chern=chern, nk=nk, solver=solver, occupied=n_occ,
               e_grid=e_grid, sigma_xy=sig_xy, omega_sum=omega_sum,
               omegas=res["omegas"], energies=res["energies"],
               kpts=res["kpts"])
    do_spin = bool(block.get("spin", True))
    if do_spin:
        try:
            sz_fn, spin_meta = spin_operator_fn(cfg, model)
        except TopologyError as exc:
            rep.add("spin_operator", SKIP, str(exc))
        else:
            basis = spin_meta.get("basis")
            rep.add("spin_operator", PASS,
                    f"basis={basis} (source {spin_meta.get('metadata', {}).get('source', '?')})")
            sc = spin_chern_states(model, hfn, nk, n_occ, sz_fn,
                                   solver=solver, hw=hw, n_harm=n_harm)
            out["spin_chern"] = sc
            if np.isfinite(sc["cs"]):
                rep.add("spin_chern",
                        PASS if abs(sc["cs"] - round(sc["cs"])) < 1e-6
                        else WARN,
                        f"C_s = {sc['cs']:+.6f} (C+={sc['c_pos']:+.3f}, "
                        f"C-={sc['c_neg']:+.3f}, spin gap {sc['spin_gap']:.2e})")
            else:
                rep.add("spin_chern", WARN,
                        "spin sectors empty on this mesh (no spin gap in the "
                        "occupied subspace)")
            sres = spin_curvature_mesh(model, hfn, nk, sz_fn, solver=solver,
                                       hw=hw, n_harm=n_harm)
            e_grid2, sig_s, omega_s = cumulative_conductivity(sres, emin,
                                                              emax, nE)
            out["e_grid_s"] = e_grid2
            out["sigma_S_xy"] = sig_s
            out["spin_omegas"] = sres["omegas"]
            cs_ref = sc["cs"] if np.isfinite(sc["cs"]) else float("nan")
            quantized = abs(sig_s[nE // 2] - cs_ref) < 0.1
            rep.add("shc_plateau",
                    PASS if np.isfinite(sig_s[nE // 2]) else WARN,
                    f"sigma_S_xy(E={e_grid2[nE // 2]:+.3f}) = "
                    f"{sig_s[nE // 2]:+.4f} e/2pi "
                    f"({'quantized = spin Chern' if quantized else 'finite response'}; "
                    f"spin Chern {cs_ref:+.4f})")
    _write_npz(outdir, "topology.npz", out)
    try:
        plot_berry_map(res, outdir, n_occ=n_occ)
        plot_conductivity(e_grid, sig_xy, outdir,
                          label="sigma_xy (e^2/h)")
        if "sigma_S_xy" in out:
            plot_conductivity(out["e_grid_s"], out["sigma_S_xy"], outdir,
                              label="sigma_S_xy (e/2pi)", stem="shc")
    except Exception as exc:                              # noqa: BLE001
        rep.add("plots", WARN, f"plotting failed: {exc}")
    else:
        rep.add("plots", PASS, "berry map + conductivity curves written")
    rep.print()
    rep.save(outdir, "topology")
    return rep


def run_calc_edge(cfg, model, outdir):
    name = cfg.get("name", "material")
    rep = ValidationReport(f"edge: {name}")
    block = cfg.get("edge") or {}
    drive = _drive(cfg, model)
    solver = _default_solver(cfg, drive, block)
    n_harm = int(block.get("n_harm", 3))
    pmax = block.get("pmax")
    if pmax is None:
        pmax = n_harm
    emin, emax = _energy_window(cfg, block)
    res = edge_map(model, drive, solver, block.get("along", "a2"),
                   int(block.get("nk", 401)), emin, emax,
                   int(block.get("nE", 1001)),
                   float(block.get("delta", 0.005)),
                   n_harm=n_harm, pmax=pmax)
    rep.add("edge_chain", PASS,
            f"solver={solver}, along={res['along']}, span={res['span']}, "
            f"surface block={res['block']}, k1 grid={len(res['k1'])}, "
            f"E grid={len(res['e'])}")
    _write_npz(outdir, "edge.npz", {k: v for k, v in res.items()
                                    if isinstance(v, np.ndarray)})
    try:
        plot_edge_spectrum(res, outdir)
    except Exception as exc:                              # noqa: BLE001
        rep.add("plots", WARN, f"plotting failed: {exc}")
    else:
        rep.add("plots", PASS, "edge spectral function written")
    rep.print()
    rep.save(outdir, "edge")
    return rep


def run_calc_scan_topology(cfg, model, outdir):
    name = cfg.get("name", "material")
    rep = ValidationReport(f"scan_topology: {name}")
    block = cfg.get("scan_topology") or {}
    param = block.get("param")
    if not param:
        rep.add("scan_param", FAIL, "scan_topology.param is required")
        rep.print()
        rep.save(outdir, "scan_topology")
        return rep
    values = np.linspace(float(block.get("from", 0.0)),
                         float(block.get("to", 1.0)),
                         int(block.get("n", 21)))
    nk = tuple(int(v) for v in block.get("nk", (101, 101)))
    drive = _drive(cfg, model)
    solver = block.get("solver") or ("sambe" if drive is not None
                                     else "static")
    n_occ = _n_occ(cfg, block)
    n_harm = int(block.get("n_harm", 3))
    pmax = block.get("pmax")
    if pmax is None:
        pmax = n_harm
    rep.add("scan_grid", PASS,
            f"param={param}, {len(values)} values in "
            f"[{values[0]:g}, {values[-1]:g}], nk={nk[0]}x{nk[1]}, "
            f"solver={solver}")
    res = run_topology_scan(cfg, model, values, solver=solver,
                            n_harm=n_harm, pmax=pmax, n_occ=n_occ, nk=nk)
    _write_npz(outdir, "scan_topology.npz", res)
    try:
        plot_chern_scan(res, outdir)
    except Exception as exc:                              # noqa: BLE001
        rep.add("plots", WARN, f"plotting failed: {exc}")
    else:
        rep.add("plots", PASS, "Chern(param) curve written")
    rep.add("chern_range", PASS,
            f"C in [{res['chern'].min():+.3f}, {res['chern'].max():+.3f}]")
    rep.print()
    rep.save(outdir, "scan_topology")
    return rep


def _plot_optics(hv, curves, outdir, filename, ylabel):
    """Publication-style response spectrum, PNG only (no PDF/SVG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13,
                         "axes.linewidth": 1.5, "xtick.direction": "in",
                         "ytick.direction": "in"})
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for label, y in curves:
        ax.plot(hv, np.real(np.asarray(y)), linewidth=1.8, label=label)
    ax.axhline(0.0, color="k", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Photon energy (eV)")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=10)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, filename), dpi=200, format="png")
    plt.close(fig)


def run_calc_mnosp(cfg, model, outdir):
    """Nonlinear optical response (``calc = mnosp``).

    Python implementation of ``Wan2Optics.m`` + the ShiftCurrent /
    InjectCurrent / SHG / OptSpintork family from mNOSP_NLOSimulPack.  The
    Fermi level is derived from ``ne_per_cell`` by
    :func:`floquet_soc.mnosp.fermi.find_fermi_level` -- it is never assumed
    to be zero (the mistake that previously mis-read BiSb's gap).
    """
    from ..mnosp.fermi import band_gap, find_fermi_level
    from ..mnosp.kinematics import band_kinematics
    from ..mnosp.responses import (injection_current, shift_current,
                                   shg_tensor)
    from ..mnosp.spin_torque import (optical_spin_torque_inj,
                                     optical_spin_torque_shift)
    from ..observables.topology import mesh2d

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
        raise TopologyError("opt_ne (or num_electrons) is required for "
                            "calc = mnosp")
    kpts = mesh2d(nk)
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
            raise TopologyError("opt_solver = van_vleck needs a drive block")
        from ..mnosp.van_vleck import van_vleck_hamiltonian
        nq = int(block.get("n_harm", 1))
        nstep = int(block.get("n_step", 120))

        def hk_builder(k):  # noqa: F811  (closure over drive/nq/nstep)
            return van_vleck_hamiltonian(model, drive, k, nq=nq,
                                         n_step=nstep)
    elif solver not in ("static",):
        raise TopologyError(f"unknown opt_solver {solver!r} "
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


_RUNNERS = {
    "validate": run_calc_validate,
    "topology": run_calc_topology,
    "edge": run_calc_edge,
    "scan_topology": run_calc_scan_topology,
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


def run_all(cfg, model, outroot, input_path=None):
    """Execute every calc named in ``cfg["calc"]``, in file order."""
    name = cfg.get("name", "material")
    calcs = cfg.get("calc") or ["validate"]
    unknown = [c for c in calcs if c not in _RUNNERS]
    if unknown:
        raise ValueError(
            f"unknown calc name(s): {', '.join(unknown)}; known: "
            f"{', '.join(_RUNNERS)}")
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
