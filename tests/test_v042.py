# -*- coding: utf-8 -*-
"""v0.4.2 public-example, single-figure and WannierTools-boundary tests.

These tests lock in the release requirements:

* ``examples/graphene/floquet.in`` is a complete, runnable public input: every
  active line carries a Chinese trailing comment, every enabled keyword is a
  real parser keyword, quoted hex colours and semicolon-separated ``kpath``
  parse correctly, and the example runs end-to-end producing one PNG figure.
* plotting is single-axes only (no side-by-side mode, no panel labels, no
  numeric file prefixes) and uses the shared publication style.
* WannierTools verification data lives only inside the public example
  directory; the main package contains no WannierTools source/binary, never
  generates ``wt.in`` and exposes no Chern/Berry/Wilson/edge-state feature.
* version metadata is consistent at 0.4.7 with the frozen physics core.
"""
from __future__ import annotations

import json
import os
import re
import shutil

import pytest

from floquet_soc import __version__
from floquet_soc import plotting as P
from floquet_soc.band_plot import MODE_FILENAMES, PLOT_MODES, mode_filename
from floquet_soc.core.input_file import KEYWORD_LOOKUP, parse_input
from floquet_soc.core.plot_config import PlotConfig
from floquet_soc.workflows.v040 import load_v040_input, run_v040
from floquet_soc.version import ALGORITHM_VERSION

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "examples", "graphene")
WT_DIR = os.path.join(EXAMPLE, "wanniertools")
PKG_DIR = os.path.join(ROOT, "floquet_soc")
CJK = re.compile(r"[\u4e00-\u9fff]")


def _active_lines(path):
    with open(path, encoding="utf-8-sig") as fh:
        lines = fh.read().splitlines()
    return [(i + 1, ln) for i, ln in enumerate(lines)
            if ln.strip() and not ln.lstrip().startswith(("#", "!"))]


# ------------------------------------------------------------------ example
def test_example_every_active_line_has_chinese_comment():
    lines = _active_lines(os.path.join(EXAMPLE, "floquet.in"))
    assert len(lines) >= 30
    for lineno, ln in lines:
        assert "#" in ln, f"line {lineno} has no trailing comment: {ln!r}"
        head, comment = ln.rsplit("#", 1)
        assert head.split("=", 1)[0].strip(), f"line {lineno} malformed"
        assert CJK.search(comment), f"line {lineno} comment not Chinese: {ln!r}"


def test_example_enabled_keywords_are_real_parser_keywords():
    for lineno, ln in _active_lines(os.path.join(EXAMPLE, "floquet.in")):
        key = ln.rsplit("#", 1)[0].split("=", 1)[0].strip().lower()
        assert "=" in ln, f"line {lineno} missing '=': {ln!r}"
        assert key in KEYWORD_LOOKUP, f"line {lineno}: unknown keyword {key!r}"


def test_example_hex_colour_and_kpath_parse():
    with open(os.path.join(EXAMPLE, "floquet.in"), encoding="utf-8-sig") as fh:
        cfg = parse_input(fh.read(), source="floquet.in")
    assert cfg["plot"]["effective_color"] == "#C62828"
    assert cfg["drive"]["polarization"] == "circular"
    assert float(cfg["drive"]["hw"]) == 20.0
    assert cfg["drive"]["amplitude"] == pytest.approx(0.121975409)
    pts = cfg["kpath"]
    assert [p[0] for p in pts] == ["A", "K", "B"]
    assert abs(pts[1][1][0] - 1.0 / 3.0) < 1e-8
    assert abs(pts[1][1][1] + 1.0 / 3.0) < 1e-8
    assert abs(pts[0][1][0] - 0.3133333333) < 1e-9
    assert abs(pts[2][1][0] - 0.3533333333) < 1e-9

    # The quoted hex form and the semicolon kpath survive quoting variants.
    alt = parse_input(
        'calc = bands\nname = t\nkind = wannier90\nroot = .\n'
        'num_occupied = 1\npolarization = circular\nhw = 20.0 eV\n'
        'kA = 0.05 1/Ang\nsign = 1\nnk_seg = 4\n'
        'kpath = A 0.313 -0.313 0 ; K 0.333 -0.333 0 ; B 0.353 -0.353 0\n'
        'plot_effective_color = "#C62828"\n')
    assert alt["plot"]["effective_color"] == "#C62828"
    assert [p[0] for p in alt["kpath"]] == ["A", "K", "B"]


def test_example_loads_with_expected_settings():
    cfg = load_v040_input(os.path.join(EXAMPLE, "floquet.in"))
    assert cfg["calc"] == ["bands", "export_dressed"]
    assert cfg["num_occupied_bands"] == 1
    assert cfg["fermi_ev"] == 0.0
    assert cfg["drive"]["polarization"] == "circular"
    assert cfg["drive"]["sign"] == 1
    assert cfg["drive"]["hw"] == 20.0
    assert abs(cfg["drive"]["amplitude"] - 0.121975409) < 1e-12
    assert cfg["numerics"]["pmax"] == 4
    assert cfg["numerics"]["n_step"] == 300
    assert cfg["numerics"]["m_sp"] == 8
    assert cfg["nk_seg"] == 120
    assert cfg["plot"]["mode"] == "overlay"
    assert cfg["plot"]["emin"] == -0.6 and cfg["plot"]["emax"] == 0.6
    pc = PlotConfig.from_config(cfg)
    assert pc.effective_color == "#C62828"
    assert pc.static_color == "black"
    assert (pc.width, pc.height, pc.dpi) == (3.5, 3.5, 600)


def test_example_runs_end_to_end_single_png(tmp_path):
    work = tmp_path / "graphene"
    work.mkdir()
    for fn in ("floquet.in", "wannier90.win", "wannier90_hr.dat",
               "wannier90_centres.xyz"):
        shutil.copy2(os.path.join(EXAMPLE, fn), work / fn)
    cfg = load_v040_input(str(work / "floquet.in"))
    res = run_v040(cfg, str(work / "results"))
    assert res["version"] == "0.4.7"
    assert res["figures"] == ["bands_comparison.png"]
    produced = sorted(os.listdir(work / "results"))
    pngs = [f for f in produced if f.lower().endswith(".png")]
    assert pngs == ["bands_comparison.png"]
    assert not [f for f in produced if f.lower().endswith((".pdf", ".svg"))]
    assert not any(re.match(r"^\d+[_-]", f) for f in produced)
    gaps = {g["kind"]: g for g in res["gaps"]}
    assert gaps["path_static"]["min_direct_gap_ev"] < 1e-6
    assert abs(gaps["path_effective"]["min_direct_gap_ev"] - 0.0487937) < 1e-5
    assert res["export_validation"]["status"] == "PASS"
    assert res["physics_validity"]["status"] == "NOT_VALIDATED"
    # static and dressed bands share one energy reference and are symmetric
    # about E_F = 0 for particle-hole symmetric graphene
    assert gaps["path_static"]["vbm_ev"] == pytest.approx(
        -gaps["path_static"]["cbm_ev"], abs=1e-9)
    assert gaps["path_effective"]["vbm_ev"] == pytest.approx(
        -gaps["path_effective"]["cbm_ev"], abs=1e-9)
    assert gaps["path_effective"]["vbm_ev"] == pytest.approx(
        -0.04879369318267864 / 2, abs=1e-9)


def test_example_readme_and_wt_readme_exist():
    for p in (os.path.join(EXAMPLE, "README.md"),
              os.path.join(WT_DIR, "README.md")):
        assert os.path.isfile(p)
        txt = open(p, encoding="utf-8").read()
        assert "WannierTools" in txt
        assert any(v in txt for v in ("0.4.7", "0.4.6", "0.4.2"))


# --------------------------------------------------------------- single fig
def test_single_figure_modes_and_names():
    assert PLOT_MODES == ("static", "effective", "overlay", "zoom",
                          "field_compare", "gap_vs_field", "gap_map")
    assert MODE_FILENAMES == {
        "static": "bands_static.png",
        "effective": "bands_dressed.png",
        "overlay": "bands_comparison.png",
        "zoom": "bands_zoom.png",
        "field_compare": "bands_field_compare.png",
    }
    for mode in MODE_FILENAMES:
        name = mode_filename(mode)
        assert name.endswith(".png") and not re.match(r"^\d+", name)
        assert "side" not in name and "panel" not in name
    assert mode_filename("gap_vs_field") == "gap_vs_field.png"
    assert mode_filename("gap_map") == "gap_map.png"
    with pytest.raises(ValueError):
        mode_filename("side_by_side")


def test_plot_defaults_and_no_panel_fields():
    pc = PlotConfig()
    assert pc.width == 3.5 and pc.height == 3.5
    assert pc.dpi == 600
    assert pc.fontsize == 14.0 and pc.ticksize == 12.0
    assert pc.symsize == 13.0 and pc.legend_size == 11.0
    assert pc.linewidth == 1.1 and pc.framewidth == 1.2
    assert pc.static_color == "black" and pc.effective_color == "#C62828"
    assert pc.legend is True and pc.title is False
    assert pc.energy_reference == "fermi"
    for banned in ("panel_labels", "shared_xlabel", "side_by_side"):
        assert not hasattr(pc, banned)
    assert P.BASE_RC["font.family"] == "sans-serif"
    assert P.BASE_RC["font.sans-serif"][0] == "Arial"


def test_band_axis_shows_only_high_symmetry_labels():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from floquet_soc.band_plot import _style_axis
    from floquet_soc.core.band_data import BandData
    x = np.linspace(0, 1, 11)
    e = np.column_stack([-x, x])
    d = BandData(x=x, energies=e, labels=["A", "K", "B"],
                 node_indices=[0, 5, 10], lattice=np.eye(3),
                 energy_reference="fermi", e_ref=0.0,
                 metadata=dict(num_occupied_bands=1))
    fig, ax = plt.subplots()
    _style_axis(ax, d, PlotConfig())
    assert ax.get_xlabel() == ""
    texts = [t.get_text() for t in ax.get_xticklabels()]
    assert texts == ["A", "K", "B"]
    assert not any(t.replace(".", "").replace("-", "").isdigit()
                   for t in texts)
    plt.close(fig)


# --------------------------------------------------------------- wanniertools
def test_wt_example_files_and_inputs():
    required = [
        "wt.in", "wt_slab.in", "wt_berry.in", "wt_berry_kpatch.in",
        "README.md", "plot_wt_results.py", "topology_summary.json",
        "bulkek.dat", "slabek.dat", "berry_curvature.npz",
        "wanniercenter3D_Chern.dat",
        "wanniercenter3D_Chern_reverse_helicity.dat",
        "bands.png", "berry_curvature.png", "edge_states.png",
    ]
    for fn in required:
        assert os.path.isfile(os.path.join(WT_DIR, fn)), fn
    wt = open(os.path.join(WT_DIR, "wt.in"), encoding="utf-8").read()
    assert 'Hrfile = "../results/wannier90_hr.dat"' in wt
    assert "BulkBand_calc         = T" in wt
    assert "Chern_3D_calc         = T" in wt
    assert "BerryCurvature_calc   = F" in wt
    for key in ("NumOccupied = 1", "Nk1 = 121", "SOC = 0"):
        assert key in wt, key
    assert "wt.x" not in wt.lower() and "wannier_tools" not in wt.lower()
    for other in ("wt_slab.in", "wt_berry.in", "wt_berry_kpatch.in"):
        txt = open(os.path.join(WT_DIR, other), encoding="utf-8").read()
        assert "../results/wannier90_hr.dat" in txt, other
    # the example never ships executables or WannierTools sources
    for dirpath, _, files in os.walk(EXAMPLE):
        for fn in files:
            assert not fn.lower().endswith((".x", ".exe", ".f90", ".o", ".a"))
            assert fn not in ("wt.x", "wt.exe")


def test_topology_summary_values():
    s = json.load(open(os.path.join(WT_DIR, "topology_summary.json"),
                       encoding="utf-8"))
    assert s["floquet_soc"]["version"] == "0.4.2"
    # Historical 0.4.2 / WannierTools 2.7.1 provenance is immutable.
    assert s["floquet_soc"]["algorithm_version"] == "vv1-peierls-ndegen-wsvec-0.3.2"
    assert s["parameters"]["num_occupied_bands"] == 1
    assert s["parameters"]["sign"] == 1
    assert s["parameters"]["hw_eV"] == 20.0
    assert s["parameters"]["kA_inv_ang"] == pytest.approx(0.121975409)
    assert s["wanniertools"]["bands"]["n_kpoints"] == 241
    assert s["wanniertools"]["bands"]["max_abs_d_energy_eV"] < 1e-8
    c = s["wanniertools"]["chern_wilson_loop"]
    assert c["chern_sign_plus_1"] == -1
    assert c["chern_sign_minus_1"] == 1
    assert c["planes_sign_plus_1"]["k3=0"] == -1
    assert c["planes_sign_plus_1"]["k3=0.5"] == -1
    assert c["planes_sign_minus_1"]["k3=0"] == 1
    assert c["planes_sign_minus_1"]["k3=0.5"] == 1
    assert s["floquet_soc"]["hr_export_readback"]["status"] == "PASS"
    assert s["floquet_soc"]["dressed_direct_gap_eV"] == pytest.approx(
        0.04879369318267864)


# ----------------------------------------------------- package boundary only
def _package_sources():
    for dirpath, _, files in os.walk(PKG_DIR):
        if "__pycache__" in dirpath:
            continue
        for fn in files:
            yield os.path.join(dirpath, fn)


def test_package_does_not_integrate_wanniertools():
    for path in _package_sources():
        rel = os.path.relpath(path, PKG_DIR)
        assert not rel.lower().endswith((".f90", ".f", ".x", ".exe", ".o"))
        assert "wanniertools" not in rel.lower()
        txt = open(path, encoding="utf-8", errors="ignore").read()
        for token in ("wt.in", "wt.x", "Chern_3D_calc", "BerryCurvature_calc",
                      "SlabBand_calc", "wannier_tools-master"):
            assert token not in txt, (rel, token)
        # The only allowed mention of the external tool is the release note
        # string in version.py; no module may import, invoke or generate it.
        if "WannierTools" in txt:
            assert rel == "version.py", rel


def test_package_has_no_topology_calculation_api():
    banned = re.compile(
        r"def\s+\w*(chern|berry_curv|wilson_loop|edge_state|slab_band)\w*\s*\(",
        re.I)
    for path in _package_sources():
        if not path.endswith(".py"):
            continue
        txt = open(path, encoding="utf-8", errors="ignore").read()
        assert not banned.search(txt), path


def test_version_metadata_is_0_4_7():
    assert __version__ == "0.4.7"
    assert ALGORITHM_VERSION == "vv1-peierls-ndegen-wsvec-0.4.7"
    cff = open(os.path.join(ROOT, "CITATION.cff"), encoding="utf-8").read()
    assert cff.count("version: 0.4.7") >= 2
    ci = open(os.path.join(ROOT, ".github", "workflows", "ci.yml"),
              encoding="utf-8").read()
    assert 'res["version"] == "0.4.7"' in ci
