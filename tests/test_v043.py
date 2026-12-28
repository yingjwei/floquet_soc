# -*- coding: utf-8 -*-
"""v0.4.3 final-defect regression tests (kept for v0.4.6).

Covers the ten requested fixes that are not already locked by v0.4.1/v0.4.2:
safe output handling, gamma -> kA conversion and cache invalidation, scalar
E0 fixed-field scans, non-zero energy-reference zoom, truthful spinor and task
metadata, field-scan exact-solver de-duplication / refined diagnostics,
1D-kpath vs full-BZ convergence separation, and example/template consistency.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pytest

from floquet_soc import plotting as P
from floquet_soc.band_plot import render
from floquet_soc.core.band_data import BandData
from floquet_soc.core.input_file import KEYWORD_LOOKUP
from floquet_soc.core.plot_config import PlotConfig
from floquet_soc.examples import write_haldane_example, write_init_template
from floquet_soc.workflows.v040 import (
    CACHE_SCHEMA, V040Error, _load_scan_cache, _scan_combinations,
    check_v040_input, load_v040_input, run_v040,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.path.join(ROOT, "tests", "cases", "graphene")
EXAMPLE = os.path.join(ROOT, "examples", "graphene")
MODEL_FILES = ("wannier90.win", "wannier90_hr.dat",
               "wannier90_centres.xyz")


def _model_dir(tmp_path):
    d = tmp_path / "model"
    d.mkdir(parents=True, exist_ok=True)
    for fn in MODEL_FILES:
        shutil.copy2(os.path.join(CASE, fn), d / fn)
    return d


def _write_input(d, body):
    p = d / "floquet.in"
    p.write_text(body, encoding="utf-8")
    return str(p)


def _hash_dir(d):
    out = {}
    for name in sorted(os.listdir(d)):
        p = d / name
        if p.is_file():
            out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


BASE = """calc = {calc}
name = graphene
kind = wannier90
root = .
seedname = wannier90
num_occupied = 1
fermi_ev = 0.0
polarization = circular
{hw_line}
{kA_line}
sign = 1
kpath = A 0.3133333333 -0.3133333333 0 ; K 0.3333333333 -0.3333333333 0 ; B 0.3533333333 -0.3533333333 0
nk_seg = 4
pmax = 3
n_step = 40
m_sp = 4
calc_mode = standard
output_level = standard
{extra}
"""


# 1. safe output handling: inputs/unrelated files are never deleted
def test_output_safety_overwrite_and_conflicts(tmp_path, monkeypatch):
    d = _model_dir(tmp_path)
    inp = _write_input(d, BASE.format(
        calc="validate bands export_dressed", hw_line="hw = 20.0 eV",
        kA_line="kA = 0.05 1/Ang", extra=""))
    before = _hash_dir(d)

    # (a) output directory == input/config directory: explicit conflict,
    #     and the 4 input files must survive untouched.
    with pytest.raises(V040Error, match="input directory|path conflict"):
        run_v040(load_v040_input(inp, overwrite=True), str(d))
    assert _hash_dir(d) == before
    for fn in ("floquet.in",) + MODEL_FILES:
        assert (d / fn).is_file()

    # (b) output path itself is an input file
    with pytest.raises(V040Error, match="not a directory|path conflict"):
        run_v040(load_v040_input(inp), str(d / inp.split(os.sep)[-1]))
    assert _hash_dir(d) == before

    # (c) input validation fails before any output file may be removed
    out = d / "results"
    out.mkdir()
    (out / "notes.txt").write_text("user notes", encoding="utf-8")
    (out / "bands_comparison.png").write_bytes(b"stale software output")
    bad_cfg = load_v040_input(inp, overwrite=True)
    bad_cfg["num_occupied_bands"] = 99
    bad_cfg["num_electrons"] = 99
    with pytest.raises(V040Error, match="num_occupied|path conflict"):
        run_v040(bad_cfg, str(out))
    assert (out / "notes.txt").read_text(encoding="utf-8") == "user notes"
    assert (out / "bands_comparison.png").read_bytes() == \
        b"stale software output"
    assert not (out / "result.json").exists()

    # (d) valid overwrite removes only software outputs, keeps user files
    res = run_v040(load_v040_input(inp, overwrite=True), str(out))
    assert res["status"] == "OK"
    assert (out / "notes.txt").read_text(encoding="utf-8") == "user notes"
    assert (out / "result.json").is_file()
    assert (out / "bands_comparison.png").stat().st_size > 1000
    assert _hash_dir(d) == before

    # (e) symlink output directory is rejected before any deletion
    link = tmp_path / "link_out"
    try:
        os.symlink(d, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        # Windows without symlink privilege: exercise the same rejection
        # branch through a path reported as a symbolic link.
        import floquet_soc.workflows.v040 as v040_mod
        real_islink = os.path.islink
        fake = str(tmp_path / "fake_symlink_out")
        monkeypatch.setattr(
            v040_mod.os.path, "islink",
            lambda p: True if os.path.abspath(str(p)) == fake
            else real_islink(p))
        with pytest.raises(V040Error, match="symbolic link|path conflict"):
            run_v040(load_v040_input(inp, overwrite=True), fake)
        link = None
    if link is not None:
        with pytest.raises(V040Error, match="symbolic link|path conflict"):
            run_v040(load_v040_input(inp, overwrite=True), str(link))
    assert _hash_dir(d) == before


# 2. gamma = kA * a_ref  =>  kA = gamma / a_ref for every photon energy
def test_scan_gamma_conversion_and_old_cache_invalidated(tmp_path):
    d = _model_dir(tmp_path)
    inp = _write_input(d, BASE.format(
        calc="field_scan", hw_line="", kA_line="",
        extra=("scan_hw = 1.5, 3.0, 20.0\n"
               "scan_gamma = 0.1\n"
               "scan_nk = 4 4 1\n")))
    cfg = load_v040_input(inp)
    _, model = check_v040_input(cfg, verbose=False)
    combos, mode = _scan_combinations(cfg, model)
    assert mode == "fixed_ka"
    expected = 0.1 / 2.4595121467478056  # 0.04065847 1/Ang
    assert len(combos) == 3
    for hw, kA, e0, sign, pol, drv in combos:
        assert kA == pytest.approx(expected, rel=1e-12)
        assert e0 == pytest.approx(10.0 * hw * kA, rel=1e-10)
        assert drv["gamma"] == pytest.approx(0.1, rel=1e-12)

    # legacy v0.4.1/v0.4.2 checkpoints are ignored and never reused
    old_cache = tmp_path / "old_cache.json"
    old_cache.write_text(json.dumps({
        "schema": "floquet_soc.v041.scan/1", "version": 1,
        "points": {"deadbeef": {"min_direct_gap_ev": 1.0}}}),
        encoding="utf-8")
    assert _load_scan_cache(str(old_cache)) == {}
    old_out = d / "old_out"
    old_out.mkdir()
    shutil.copy2(old_cache, old_out / "field_scan_cache.json")
    with pytest.raises(V040Error, match="compatible"):
        run_v040(load_v040_input(inp, resume=True), str(old_out))

    res = run_v040(load_v040_input(inp), str(d / "gamma_out"))
    s = res["field_scan"]
    assert s["cache_schema"] == CACHE_SCHEMA == "floquet_soc.v043.scan/1"
    assert len(s["rows"]) == 3
    for row in s["rows"]:
        assert row["kA_inv_ang"] == pytest.approx(expected, rel=1e-12)
        assert row["gamma"] == pytest.approx(0.1, rel=1e-12)
        assert row["E0_v_nm"] == pytest.approx(
            10.0 * row["hw_ev"] * row["kA_inv_ang"], rel=1e-10)


# 3. fixed_E0 with scalar E0 and scan_hw = [2, 4]
def test_fixed_e0_scalar_and_conflict_errors(tmp_path):
    d = _model_dir(tmp_path)
    inp = _write_input(d, BASE.format(
        calc="field_scan", hw_line="", kA_line="",
        extra=("scan_mode = fixed_E0\n"
               "scan_hw = 2, 4\n"
               "E0 = 1 V/nm\n"
               "scan_nk = 4 4 1\n")))
    cfg = load_v040_input(inp)
    assert cfg["drive"]["e0_v_nm"] == pytest.approx(1.0)
    res = run_v040(cfg, str(d / "fixed_out"))
    rows = {r["hw_ev"]: r for r in res["field_scan"]["rows"]}
    assert set(rows) == {2.0, 4.0}
    assert rows[2.0]["kA_inv_ang"] == pytest.approx(0.05, rel=1e-12)
    assert rows[4.0]["kA_inv_ang"] == pytest.approx(0.025, rel=1e-12)
    for r in rows.values():
        assert r["E0_v_nm"] == pytest.approx(1.0, rel=1e-12)
    assert res["field_scan"]["x_field"] == "E0_v_nm"

    def combos_of(extra):
        p = _write_input(d, BASE.format(
            calc="field_scan", hw_line="", kA_line="", extra=extra))
        c = load_v040_input(p)
        _, m = check_v040_input(c, verbose=False)
        return _scan_combinations(c, m)

    with pytest.raises(V040Error, match="conflicting E0"):
        combos_of("scan_mode = fixed_E0\nscan_hw = 2, 4\n"
                  "scan_E0 = 1, 2\nE0 = 1 V/nm\nscan_nk = 4 4 1\n")
    with pytest.raises(V040Error, match="requires scan_mode = fixed_E0"):
        combos_of("scan_hw = 2, 4\nscan_E0 = 1, 2\nscan_nk = 4 4 1\n")
    with pytest.raises(V040Error, match="conflicting scan field axes"):
        combos_of("scan_hw = 2, 4\nscan_kA = 0.05\n"
                  "scan_gamma = 0.1\nscan_nk = 4 4 1\n")
    with pytest.raises(V040Error, match="conflicts with scan_kA/scan_gamma"):
        combos_of("scan_mode = fixed_E0\nscan_hw = 2, 4\n"
                  "scan_kA = 0.05\nE0 = 1 V/nm\nscan_nk = 4 4 1\n")


# 4. zoom window follows the shifted reference for Eref = 0, -2.3, +5.0 eV
def test_zoom_uses_shifted_reference(tmp_path, monkeypatch):
    captured = {}
    orig_save = P.save_png

    def spy_save(fig, path, **kw):
        captured["ylim"] = tuple(float(v) for v in fig.axes[0].get_ylim())
        captured["naxes"] = len(fig.axes)
        return orig_save(fig, path, **kw)

    monkeypatch.setattr(P, "save_png", spy_save)
    x = np.linspace(0.0, 1.0, 9)
    off = np.linspace(-0.04, 0.04, 9)
    for eref in (0.0, -2.3, 5.0):
        energies = np.column_stack([
            eref - 0.10 + off, eref + 0.10 - off])
        meta = dict(num_occupied_bands=1)
        s = BandData(x=x, energies=energies, labels=["A", "K", "B"],
                     node_indices=[0, 4, 8], lattice=np.eye(3),
                     energy_reference="custom", e_ref=eref, metadata=meta)
        e = BandData(x=x, energies=energies + 0.005, labels=["A", "K", "B"],
                     node_indices=[0, 4, 8], lattice=np.eye(3),
                     energy_reference="custom", e_ref=eref, metadata=meta)
        out = tmp_path / f"zoom_{eref}.png"
        render(s, e, path=str(out), pc=PlotConfig(), mode="zoom",
               energy_reference="custom", custom_ev=eref, n_occ=1)
        assert out.is_file() and captured["naxes"] == 1
        lo, hi = captured["ylim"]
        assert lo < hi, (eref, captured["ylim"])
        assert lo < -0.09 and hi > 0.09, (eref, captured["ylim"])
        assert abs(lo) < 0.5 and abs(hi) < 0.5, (eref, captured["ylim"])
    # Data entirely above the shifted reference must still never invert ylim.
    energies = np.column_stack([3.2 + off, 3.4 - off])
    meta = dict(num_occupied_bands=1)
    s = BandData(x=x, energies=energies, labels=["A", "K", "B"],
                 node_indices=[0, 4, 8], lattice=np.eye(3),
                 energy_reference="custom", e_ref=3.0, metadata=meta)
    e = BandData(x=x, energies=energies + 0.005, labels=["A", "K", "B"],
                 node_indices=[0, 4, 8], lattice=np.eye(3),
                 energy_reference="custom", e_ref=3.0, metadata=meta)
    render(s, e, path=str(tmp_path / "zoom_far.png"), pc=PlotConfig(),
           mode="zoom", energy_reference="custom", custom_ev=3.0, n_occ=1)
    lo, hi = captured["ylim"]
    assert lo < hi and abs(lo) <= 0.5 and abs(hi) <= 0.5


# 5. spinor metadata reflects the actual .win (false for graphene), tasks
#    are all recorded, and field_scan cannot silently drop other tasks
def test_spinor_metadata_and_task_recording(tmp_path):
    d = _model_dir(tmp_path)
    inp = _write_input(d, BASE.format(
        calc="validate", hw_line="hw = 20.0 eV", kA_line="kA = 0.05 1/Ang",
        extra=""))
    res = run_v040(load_v040_input(inp), str(d / "val_out"))
    assert res["model"]["spinor_model"] is False
    assert res["model"]["spinors"] is False
    assert res["tasks_executed"] == ["validate"]
    disk = json.loads((d / "val_out" / "result.json").read_text(
        encoding="utf-8"))
    assert disk["model"]["spinor_model"] is False

    inp2 = _write_input(d, BASE.format(
        calc="validate bands export_dressed", hw_line="hw = 20.0 eV",
        kA_line="kA = 0.05 1/Ang", extra=""))
    res2 = run_v040(load_v040_input(inp2), str(d / "tasks_out"))
    assert res2["tasks_executed"] == ["validate", "bands",
                                      "export_dressed"]
    # standard mode: k-path proxy only, never reported as a full-BZ grid
    diag = res2["validity_diagnostics"]
    assert diag["kgrid_gap_diff_ev"] is None
    assert diag["kpath_gap_diff_ev"] is not None
    assert diag["hr_readback"]["status"] == "PASS"
    assert diag["wannier_diff_ev"] is None
    comps = res2["physics_validity"]["report"]["components"]
    assert comps["k_mesh_discretization"]["status"] == "NOT_EVALUATED"
    assert comps["wannier_interpolation"]["status"] == "NOT_EVALUATED"

    inp3 = _write_input(d, BASE.format(
        calc="field_scan bands", hw_line="hw = 20.0 eV",
        kA_line="kA = 0.05 1/Ang", extra=""))
    with pytest.raises(V040Error, match="cannot be combined"):
        check_v040_input(load_v040_input(inp3), verbose=False)

    hald = write_haldane_example(str(tmp_path / "haldane"))
    hp = tmp_path / "haldane" / "floquet.in"
    hp.write_text(hp.read_text(encoding="utf-8").replace(
        "calc = bands export_dressed", "calc = validate"), encoding="utf-8")
    hres = run_v040(load_v040_input(str(hp)), str(tmp_path / "haldane_out"))
    assert hres["model"]["spinor_model"] is True
    assert hres["model"]["spinors"] is True


# 6. field_scan exact solver runs once per evaluated point, its result feeds
#    the validity report, and refined-mesh diagnostics are stored separately
def test_field_scan_exact_once_and_refined_diagnostics(tmp_path, monkeypatch):
    import floquet_soc.workflows.v040 as v040_mod
    import floquet_soc.workflows.validity_diag as vd_mod

    calls = {"v040": 0, "vd": 0}
    orig_v = v040_mod.compute_exact_solvers
    orig_d = vd_mod.compute_exact_solvers

    def wrap_v(*a, **k):
        calls["v040"] += 1
        return orig_v(*a, **k)

    def wrap_d(*a, **k):
        calls["vd"] += 1
        return orig_d(*a, **k)

    monkeypatch.setattr(v040_mod, "compute_exact_solvers", wrap_v)
    monkeypatch.setattr(vd_mod, "compute_exact_solvers", wrap_d)

    d = _model_dir(tmp_path)
    inp = _write_input(d, BASE.format(
        calc="field_scan", hw_line="", kA_line="",
        extra=("scan_hw = 20.0\n"
               "scan_kA = 0.05\n"
               "scan_nk = 4 4 1\n"
               "refine_nk = 8 8 1\n"
               "candidate_gap = 100.0 eV\n"
               "do_exact = true\n")))
    res = run_v040(load_v040_input(inp), str(d / "exact_out"))
    row = res["field_scan"]["rows"][0]
    assert row["exact_status"] == "EXECUTED"
    assert row["exact_solver_status"] in ("PASS", "FAIL",
                                          "UNVERIFIED", "NOT_EVALUATED")
    assert row["refined_mesh"] == "8x8x1"
    assert row["refined_exact_status"] == "EXECUTED"
    assert row["refined_exact_solvers"]["exact_status"] == "EXECUTED"
    assert row["refined_exact_kpoints"]
    assert row["refined_physics_status"]
    assert row["refined_exact_solver_status"] in (
        "PASS", "FAIL", "UNVERIFIED", "NOT_EVALUATED")
    # one exact-solver call for the coarse point, one for the refined point;
    # evaluate_validity must never repeat the call.
    assert calls["vd"] == 0
    assert calls["v040"] == 2
    ck = json.loads((d / "exact_out" / "field_scan_cache.json").read_text(
        encoding="utf-8"))
    assert ck["schema"] == CACHE_SCHEMA
    refined_keys = [k for k, v in ck["points"].items()
                    if v.get("kind") == "refined_mesh_effective"]
    assert len(refined_keys) == 1
    rk = ck["points"][refined_keys[0]]
    assert rk["exact_status"] == "EXECUTED"
    assert rk["truncation_status"] and rk["physics_status"]
    with open(d / "exact_out" / "gap_report.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    refined = [r for r in rows if r["kind"] == "refined_mesh_effective"]
    assert refined and refined[0]["exact_solver_status"]


# 7. public example E0 metadata and full template keywords
def test_example_e0_comment_and_template_keywords(tmp_path):
    txt = open(os.path.join(EXAMPLE, "floquet.in"), encoding="utf-8").read()
    assert "# E0 = 24.3950818 V/nm" in txt
    assert "8.13169393" not in txt
    assert "单轴峰值电场" in txt
    out = write_init_template(str(tmp_path / "tpl"), full=True)
    ftxt = open(out["path"], encoding="utf-8").read()
    assert "mnosp" not in ftxt
    assert "Floquet-SOC 0.4.9" in ftxt
    for line in ftxt.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        head = s.split("#", 1)[0]
        if "=" not in head:
            continue
        key = head.split("=", 1)[0].strip().lower()
        assert key in KEYWORD_LOOKUP, f"template keyword not parsed: {key!r}"
