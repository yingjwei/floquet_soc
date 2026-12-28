# -*- coding: utf-8 -*-
"""v0.4.1 regression tests for the independently reported defects.

Each test targets one concrete requirement: honest validity status, complete
scan cache fingerprints, real exact-solver switches, four-combination fixed-E0
scans, occupied-band-aware VBM, overwrite, gap scope, and Arial plotting.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
import pytest

from floquet_soc import plotting as P
from floquet_soc.band_plot import render
from floquet_soc.cli import main
from floquet_soc.core.band_data import BandData, resolve_energy_reference
from floquet_soc.core.plot_config import PlotConfig
from floquet_soc.examples import write_haldane_example
from floquet_soc.workflows.v040 import (
    CACHE_SCHEMA, V040Error, _effective_params, _model_fingerprint,
    check_v040_input, load_v040_input, run_v040,
)

CASE = os.path.join(os.path.dirname(__file__), "cases", "graphene")

TEMPLATE = """calc = {calc}
name = graphene
seedname = wannier90
root = {root}
num_occupied = {occ}
fermi_ev = 0.0
polarization = {pol}
ellipticity = {ellip}
phi_deg = {phi}
hw = 20.0 eV
kA = 0.05 1/Ang
sign = 1
kpath = G 0 0 0 ; K 0.3333333333 -0.3333333333 0 ; M 0.5 0 0 ; G 0 0 0
nk_seg = 6
pmax = 3
n_step = 60
m_sp = 4
calc_mode = {mode}
output_level = {level}
{extra}
"""


def _write_in(tmp_path, name, **kw):
    vals = dict(calc="bands", root=CASE, occ=1, pol="elliptical",
                ellip=0.2, phi=90, mode="standard", level="standard",
                extra="")
    vals.update(kw)
    p = tmp_path / (name + ".in")
    p.write_text(TEMPLATE.format(**vals), encoding="utf-8")
    return str(p)


def _run(tmp_path, name, outdir=None, **kw):
    p = _write_in(tmp_path, name, **kw)
    cfg = load_v040_input(p)
    return run_v040(cfg, str(outdir or tmp_path / name))


def _rows(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# 1. uncomputed validity never passes
def test_uncomputed_validity_never_passes(tmp_path):
    fast = _run(tmp_path, "fast", mode="fast")
    v = fast["physics_validity"]
    d = fast["validity_diagnostics"]
    assert v["status"] == "NOT_VALIDATED"
    assert v["report"]["physics_valid"] is False
    assert d["pmax_eigen_diff_ev"] is None
    assert d["kgrid_gap_diff_ev"] is None
    assert d["wannier_diff_ev"] is None
    assert d["bessel"]["truncation_residual_actual"] > 0.0
    comps = v["report"]["components"]
    assert comps["pmax_check_status"] if "pmax_check_status" in comps else True
    assert comps["k_mesh_discretization"]["status"] == "NOT_EVALUATED"

    std = _run(tmp_path, "std", mode="standard",
               calc="bands export_dressed")
    # The exported-HR read-back residual is a format check, NOT a DFT-to-
    # Wannier fitting error; without a measured fit error the wannier
    # component stays NOT_EVALUATED and the overall result is NOT_VALIDATED
    # (unmeasured components never pass automatically).
    assert std["physics_validity"]["status"] == "NOT_VALIDATED"
    assert std["validity_diagnostics"]["pmax_eigen_diff_ev"] is not None
    # standard mode samples only the requested 1D k path: reported as a
    # k-path proxy, never as full-Brillouin-zone grid convergence.
    assert std["validity_diagnostics"]["kgrid_gap_diff_ev"] is None
    assert std["validity_diagnostics"]["kpath_gap_diff_ev"] is not None
    assert std["validity_diagnostics"]["wannier_diff_ev"] is None
    assert std["validity_diagnostics"]["hr_readback"]["status"] == "PASS"
    comps_std = std["physics_validity"]["report"]["components"]
    assert comps_std["wannier_interpolation"]["status"] == "NOT_EVALUATED"
    # Without export_dressed the read-back is absent too; never fake PASS.
    std_no_export = _run(tmp_path, "std_noexp", mode="standard")
    assert std_no_export["validity_diagnostics"]["wannier_diff_ev"] is None
    assert std_no_export["validity_diagnostics"]["hr_readback"] is None
    assert std_no_export["physics_validity"]["status"] == "NOT_VALIDATED"
    rig = _run(tmp_path, "rig", mode="rigorous")
    assert rig["validity_diagnostics"]["rigorous_convergence"] is not None
    assert rig["physics_validity"]["status"] in (
        "VALIDATED_NONRESONANT", "NOT_VALIDATED")


# 2. ellipticity change invalidates cache and recomputes
def test_ellipticity_change_invalidates_scan_cache(tmp_path):
    out = tmp_path / "ellip"
    extra = "scan_hw = 20.0\nscan_kA = 0.05\nscan_nk = 6 6 1\n"
    r1 = _run(tmp_path, "e02", out, calc="field_scan", ellip=0.2, extra=extra)
    r2 = _run(tmp_path, "e08", out, calc="field_scan", ellip=0.8,
              extra=extra + "resume = true\n")
    a = r1["field_scan"]["rows"][0]
    b = r2["field_scan"]["rows"][0]
    assert a["cache_key"] != b["cache_key"]
    assert r2["field_scan"]["cache_hits"] == 0
    assert abs(float(a["min_direct_gap_ev"])
               - float(b["min_direct_gap_ev"])) > 1e-5
    assert r2["field_scan"]["cache_schema"] == CACHE_SCHEMA


def _write_4band_model(root):
    """Minimal 4-band Wannier90 model for occupied-count cache tests."""
    root = str(root)
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "wannier90.win"), "w",
              encoding="utf-8") as fh:
        fh.write("num_wann = 4\n")
        fh.write("begin unit_cell_cart\nbohr\n"
                 "5.0 0.0 0.0\n0.0 5.0 0.0\n0.0 0.0 20.0\nend unit_cell_cart\n")
        fh.write("begin atoms_cart\nang\n"
                 "A 0.0 0.0 0.0\nB 1.0 0.0 0.0\n"
                 "C 0.0 1.0 0.0\nD 1.0 1.0 0.0\nend atoms_cart\n")
    with open(os.path.join(root, "wannier90_centres.xyz"), "w",
              encoding="utf-8") as fh:
        fh.write("4\nWannier centres (Angstrom)\n"
                 "X 0.0 0.0 0.0\nX 2.645 0.0 0.0\n"
                 "X 0.0 2.645 0.0\nX 2.645 2.645 0.0\n")
    H = np.diag([-1.0, -0.5, 0.5, 1.0]).astype(complex)
    with open(os.path.join(root, "wannier90_hr.dat"), "w",
              encoding="utf-8") as fh:
        fh.write("4-band test model\n4\n1\n1\n")
        for i in range(4):
            for j in range(4):
                fh.write(f"    0    0    0 {i + 1} {j + 1} "
                         f"{H[i, j].real:.10f} {H[i, j].imag:.10f}\n")
    return root


# 3. different occupied bands never share scan results
def test_occupied_bands_separate_scan_cache(tmp_path):
    root = _write_4band_model(tmp_path / "model4")
    tpl = TEMPLATE.replace("root = {root}", f"root = {root}")
    out = tmp_path / "occ_scan"
    extra = "scan_hw = 20.0\nscan_kA = 0.05\nscan_nk = 4 4 1\n"
    vals = dict(calc="field_scan", root=root, occ=1, pol="elliptical",
                ellip=0.2, phi=90, mode="standard", level="standard",
                extra=extra)
    p1 = tmp_path / "occ1.in"
    p1.write_text(tpl.format(**vals), encoding="utf-8")
    r1 = run_v040(load_v040_input(str(p1)), str(out))
    vals.update(occ=3, extra=extra + "resume = true\n")
    p2 = tmp_path / "occ3.in"
    p2.write_text(tpl.format(**vals), encoding="utf-8")
    r2 = run_v040(load_v040_input(str(p2)), str(out))
    assert r1["field_scan"]["rows"][0]["cache_key"] != \
        r2["field_scan"]["rows"][0]["cache_key"]
    assert r2["field_scan"]["cache_hits"] == 0


# 4. two frequencies x two fields = four combinations
def test_two_hw_two_e0_generate_four_combinations(tmp_path):
    extra = ("scan_hw = 2, 4\nscan_E0 = 1, 2\n"
             "scan_mode = fixed_E0\nscan_nk = 4 4 1\n")
    r = _run(tmp_path, "four", calc="field_scan", extra=extra)
    s = r["field_scan"]
    assert s["points"] == 4
    assert sorted({x["hw_ev"] for x in s["rows"]}) == [2.0, 4.0]
    assert sorted({x["E0_v_nm"] for x in s["rows"]}) == [1.0, 2.0]
    assert s["x_field"] == "E0_v_nm"
    with open(s["csv"], encoding="utf-8") as fh:
        txt = fh.read()
    assert "Peak electric field E0 (V/nm)" not in txt
    assert (tmp_path / "four" / "gap_vs_field.png").is_file()


# 5. polarization / ellipticity / phase reach the solver
def test_polarization_params_reach_solver(tmp_path):
    extra = "scan_hw = 20.0\nscan_kA = 0.05\nscan_nk = 6 6 1\n"
    r = _run(tmp_path, "pol", calc="field_scan",
             extra=extra + "scan_phi_deg = 0, 90\n"
             "scan_polarization = circular, elliptical\n"
             "scan_ellipticity = 0.2, 0.8\n")
    rows = r["field_scan"]["rows"]
    # Deduplicated by physical drive: circular ignores r/phi so its 4 label
    # combinations collapse to 1; the 4 elliptical drives stay distinct.
    assert len(rows) == 5
    assert len({x["cache_key"] for x in rows}) == 5
    assert sum(1 for x in rows if x["polarization"] == "circular") == 1
    assert len({x["polarization"] for x in rows}) == 2
    assert len({x["ellipticity"] for x in rows}) >= 2
    assert len({x["phi_rad"] for x in rows}) == 2
    assert (tmp_path / "pol" / "gap_vs_field_elliptical.png").is_file()


# 6. refined mesh results survive resume
def test_refined_mesh_survives_resume(tmp_path):
    out = tmp_path / "ref"
    extra = ("scan_hw = 20.0\nscan_kA = 0.02:0.08:0.02\n"
             "scan_nk = 4 4 1\nrefine_nk = 8 8 1\n"
             "candidate_gap = 100.0\n")
    r1 = _run(tmp_path, "ref1", out, calc="field_scan", extra=extra)
    c1 = _rows(out / "gap_report.csv")
    assert any(x["kind"] == "refined_mesh_effective" for x in c1)
    ck = json.loads((out / "field_scan_cache.json").read_text(encoding="utf-8"))
    assert ck["schema"] == CACHE_SCHEMA
    before = {x["cache_key"]: x["min_direct_gap_ev"] for x in c1}
    r2 = _run(tmp_path, "ref2", out, calc="field_scan",
              extra=extra + "resume = true\n")
    c2 = _rows(out / "gap_report.csv")
    assert r2["field_scan"]["cache_hits"] == r1["field_scan"]["points"]
    assert sum(1 for x in c2 if x["kind"] == "refined_mesh_effective") == \
        sum(1 for x in c1 if x["kind"] == "refined_mesh_effective")
    for row in c2:
        assert before.get(row["cache_key"]) == row["min_direct_gap_ev"]


# 7. exact / quasi switches actually execute
def test_do_exact_and_do_quasi_executed(tmp_path):
    on = _run(tmp_path, "on", extra="do_exact = true\ndo_quasi = true\n")
    ex = on["exact_solvers"]
    assert ex["exact_status"] == "EXECUTED"
    assert ex["quasi_status"] == "EXECUTED"
    assert ex["max_sambe_vs_evolution_quasienergy_diff_ev"] >= 0.0
    off = _run(tmp_path, "off")
    assert off["exact_solvers"] == {"do_quasi": False, "do_exact": False,
                                    "quasi_status": "NOT_REQUESTED",
                                    "exact_status": "NOT_REQUESTED",
                                    "n_kpoints": 0}


# 8. VBM reference uses num_occupied, not band 1
def test_vbm_reference_uses_num_occupied():
    k = np.linspace(0, 1, 5)
    # 156 bands, 112 occupied: band 1 max is far below the true VBM.
    nb, occ = 156, 112
    e = np.column_stack([np.full(len(k), -10.0 + i * 0.01)
                         for i in range(nb)])
    e[:, occ - 1] = 0.25 + np.linspace(0, 0.05, len(k))
    e[:, occ] = 0.9
    s = BandData(x=k, energies=e, metadata=dict(num_occupied_bands=occ))
    _, vbm = resolve_energy_reference("vbm", data=s)
    assert np.isclose(vbm, float(e[:, occ - 1].max()))
    assert not np.isclose(vbm, float(e[:, 0].max()))
    ef = BandData(x=k, energies=e + 0.02,
                  metadata=dict(num_occupied_bands=occ))
    pc = PlotConfig.from_config(None, energy_reference="vbm")
    import tempfile
    out = os.path.join(tempfile.gettempdir(),
                       "floquet_soc_v041_vbm_overlay.png")
    render(s, ef, path=out, pc=pc, mode="overlay", n_occ=occ)
    assert os.path.isfile(out)
    os.remove(out)


# 9. overwrite really works; resume cannot bypass protection
def test_overwrite_flag_and_resume_protection(tmp_path):
    p = _write_in(tmp_path, "ow")
    out = tmp_path / "ow_out"
    cfg = load_v040_input(p)
    assert run_v040(cfg, str(out))["status"] == "OK"
    with pytest.raises(V040Error, match="refusing"):
        run_v040(load_v040_input(p), str(out))
    with pytest.raises(V040Error, match="compatible"):
        run_v040(load_v040_input(p, resume=True), str(out))
    assert run_v040(load_v040_input(p, overwrite=True),
                    str(out))["status"] == "OK"


# 10. path gap vs global mesh gap scope
def test_path_gap_vs_global_mesh_gap(tmp_path):
    r = _run(tmp_path, "scope")
    rows = _rows(tmp_path / "scope" / "gap_report.csv")
    assert {x["kind"] for x in rows} == {"path_static", "path_effective"}
    assert all("not a global" in x["scope"] for x in rows)
    assert all(x["vbm_k_frac"] and x["cbm_k_frac"] and
               x["min_gap_k_frac"] for x in rows)
    r2 = _run(tmp_path, "scope_scan", calc="field_scan",
              extra="scan_hw = 20.0\nscan_kA = 0.05\nscan_nk = 4 4 1\n")
    srows = _rows(r2["field_scan"]["csv"])
    assert {x["kind"] for x in srows} == {"uniform_mesh_effective"}
    assert all("uniform Brillouin-zone" in x["scope"] for x in srows)
    assert all(x["mesh"] == "4x4x1" for x in srows)


# 11. exported effective HR matches direct H_eff (v0.3.2 formula unchanged)
def test_effective_hr_matches_direct_hamiltonian(tmp_path):
    from floquet_soc.core.wannier import read_hr
    from floquet_soc.drives.peierls import drive_from_cfg
    from floquet_soc.solvers.effective import effective_hamiltonian

    cfg = load_v040_input(_write_in(tmp_path, "hr", calc="export_dressed"))
    res = run_v040(cfg, str(tmp_path / "hr"))
    assert res["export_validation"]["status"] == "PASS"
    back = read_hr(str(tmp_path / "hr" / "wannier90_hr.dat"))
    R, H = np.asarray(back["R"], int), np.asarray(back["H"], complex)
    model = check_v040_input(cfg, verbose=False)[1]
    drive = drive_from_cfg(cfg, model)
    params = _effective_params(cfg, model)
    worst = 0.0
    for k in (np.zeros(3), np.array([0.13, 0.27, 0.0])):
        H_read = np.einsum("r,rij->ij",
                           np.exp(2j * np.pi * (R @ k)), H)
        H_dir = effective_hamiltonian(model, drive, k, vv_order=1,
                                      n_harm=params["m_sp"],
                                      n_step=params["n_step"],
                                      pmax=params["pmax"],
                                      check_validity="warn")
        worst = max(worst, float(np.max(np.abs(H_read - H_dir))))
    assert worst <= 1e-8


# 12. Arial font baseline (v0.4.2: no panel/group figures any more)
def test_arial_font_and_no_panel_modes(tmp_path):
    assert P.BASE_RC["font.family"] == "sans-serif"
    assert P.BASE_RC["font.sans-serif"][0] == "Arial"
    pc = PlotConfig.from_config(None, ytick_step=1.0, fontfamily="Arial")
    assert pc.ytick_step == 1.0
    assert not hasattr(pc, "panel_labels")
    assert not hasattr(pc, "shared_xlabel")
    assert pc.rc_overrides()["font.sans-serif"][0] == "Arial"
    k = np.linspace(0, 1, 20)
    e = np.column_stack([-2 - k, -1 + 0.5 * k, 1 - 0.5 * k, 2 + k])
    s = BandData(x=k, energies=e, labels=["G", "X", "G"],
                 node_indices=[0, 9, 19], lattice=np.eye(3),
                 energy_reference="fermi", e_ref=0.0,
                 metadata=dict(num_occupied_bands=2))
    ef = BandData(x=k, energies=e + 0.03,
                  labels=["G", "X", "G"], node_indices=[0, 9, 19],
                  lattice=np.eye(3), energy_reference="fermi", e_ref=0.0,
                  metadata=dict(num_occupied_bands=2))
    out = tmp_path / "cmp.png"
    render(s, ef, path=str(out), pc=pc, mode="overlay", n_occ=2)
    assert out.is_file()
    with pytest.raises(ValueError, match="side_by_side"):
        render(s, ef, path=str(tmp_path / "x.png"), pc=pc,
               mode="side_by_side", n_occ=2)


# 13. unsupported calc task and invalid occupied count are rejected
def test_unsupported_calc_and_invalid_occupied_rejected(tmp_path, monkeypatch):
    p = _write_in(tmp_path, "bad", calc="nonexistent_task")
    with pytest.raises(V040Error, match="unsupported calc"):
        check_v040_input(load_v040_input(p), verbose=False)
    p2 = _write_in(tmp_path, "occ", occ=2)  # graphene has num_wann=2
    with pytest.raises(V040Error, match="invalid num_occupied"):
        check_v040_input(load_v040_input(p2), verbose=False)
    # Path spelling must not change workflow routing
    ex = write_haldane_example(str(tmp_path / "ex"))
    monkeypatch.chdir(tmp_path / "ex")
    code = main(["run", "./" + os.path.basename(ex["input_file"])])
    assert code == 0
