# -*- coding: utf-8 -*-
"""v0.4.5 maintenance-patch regression tests.

Covers: multi-polarization/handedness scan grouping and output bookkeeping,
visible single-point curve markers, complete scan/occupancy/mesh preflight
shared by check and run, concise CLI input errors, bounded stage progress
separated from k-point sampling, and sanitized public example metadata.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil

import numpy as np
import pytest

from floquet_soc import plotting as P
from floquet_soc import band_plot
from floquet_soc.cli import main
from floquet_soc.workflows.v040 import (
    Progress, V040Error, _scan_combinations, load_v040_input, run_v040,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.path.join(ROOT, "tests", "cases", "graphene")
MODEL_FILES = ("wannier90.win", "wannier90_hr.dat",
               "wannier90_centres.xyz")

BASE = """calc = {calc}
name = graphene
kind = wannier90
root = .
seedname = wannier90
{occ_line}
fermi_ev = 0.0
polarization = {pol}
{extra}
kpath = A 0.3133333333 -0.3133333333 0 ; K 0.3333333333 -0.3333333333 0
nk_seg = {nk_seg}
pmax = 2
n_step = 40
m_sp = 3
calc_mode = fast
output_level = standard
"""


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


def _config(d, *, calc="field_scan", occ_line="num_occupied = 1",
            pol="circular", extra="", nk_seg=4):
    return _write_input(d, BASE.format(
        calc=calc, occ_line=occ_line, pol=pol, extra=extra, nk_seg=nk_seg))


def _capture_figures(monkeypatch):
    """Capture line metadata (label, x, marker) before PNG bytes are closed."""
    seen = {}
    orig = P.save_png

    def spy(fig, path, dpi=None, **kw):
        name = os.path.basename(str(path))
        lines = []
        for ax in fig.axes:
            for ln in ax.get_lines():
                lines.append(dict(
                    label=ln.get_label(),
                    x=list(np.asarray(ln.get_xdata(), float)),
                    marker=ln.get_marker(),
                    markersize=float(ln.get_markersize())))
        seen[name] = lines
        return orig(fig, path, dpi=dpi, **kw)

    monkeypatch.setattr(P, "save_png", spy)
    monkeypatch.setattr(band_plot.P, "save_png", spy)
    return seen


def _run_scan(tmp_path, name, extra, monkeypatch=None):
    d = _model_dir(tmp_path)
    inp = _config(d, extra=extra)
    stream = io.StringIO()
    res = run_v040(load_v040_input(inp), str(tmp_path / name),
                   progress_stream=stream)
    return res, d, stream.getvalue()


# 1. polarization/handedness grouping, physical names, output_files, markers
def test_multipolar_scan_grouping_and_output_files(tmp_path, monkeypatch):
    figs = _capture_figures(monkeypatch)
    extra = ("scan_hw = 20, 30\nscan_kA = 0.02, 0.04\n"
             "scan_polarization = linear, circular\nscan_nk = 2 2 1\n")
    res, d, log = _run_scan(tmp_path, "pol_a", extra)
    out = tmp_path / "pol_a"
    files = set(os.listdir(out))
    assert set(res["output_files"]) == files
    on_disk = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert set(on_disk["output_files"]) == files
    assert "gap_map.png" not in files
    assert "gap_map_circular_plus.png" in files
    assert "gap_map_linear.png" in files
    assert "gap_vs_field_circular.png" in files
    assert "gap_vs_field_linear.png" in files

    # The circular sub-panel contains only the two circular-frequency curves,
    # and the linear sub-panel only the two linear-frequency curves.
    circ = figs["gap_vs_field_circular.png"]
    assert len(circ) == 2
    assert all("circular" in ln["label"] for ln in circ)
    assert not any("linear" in ln["label"] for ln in circ)
    assert {ln["label"].split(",")[0].strip() for ln in circ} == {
        "ħω=20 eV", "ħω=30 eV"}
    assert all(len(ln["x"]) == 2 for ln in circ)

    lin = figs["gap_vs_field_linear.png"]
    assert len(lin) == 2
    assert all("linear" in ln["label"] for ln in lin)
    assert not any("circular" in ln["label"] for ln in lin)
    assert {ln["label"].split(",")[0].strip() for ln in lin} == {
        "ħω=20 eV", "ħω=30 eV"}
    assert all(len(ln["x"]) == 2 for ln in lin)

    # Reversing the input order of scan_polarization must not change which
    # curves appear in each polarization panel.
    figs.clear()
    extra_rev = ("scan_hw = 20, 30\nscan_kA = 0.02, 0.04\n"
                 "scan_polarization = circular, linear\nscan_nk = 2 2 1\n")
    res2, _, _ = _run_scan(tmp_path, "pol_b", extra_rev)
    out2 = tmp_path / "pol_b"
    assert set(res2["output_files"]) == set(os.listdir(out2))
    assert "gap_map_circular_plus.png" in res2["output_files"]
    assert "gap_map_linear.png" in res2["output_files"]
    assert {ln["label"].split(",")[0].strip()
            for ln in figs["gap_vs_field_circular.png"]} == {
        "ħω=20 eV", "ħω=30 eV"}
    assert all("circular" in ln["label"]
               for ln in figs["gap_vs_field_circular.png"])
    assert len([ln for ln in figs["gap_vs_field_circular.png"]
                if len(ln["x"]) == 2]) == 2

    # Field-scan stage progress never exceeds its point total.
    prog_lines = [ln for ln in log.splitlines() if "scan points" in ln]
    assert len(prog_lines) == 8
    assert "(100%)" in prog_lines[-1] and "eta=0.0s" in prog_lines[-1]
    assert "eta=-" not in log


def test_single_field_curve_uses_visible_marker(tmp_path, monkeypatch):
    figs = _capture_figures(monkeypatch)
    extra = ("scan_hw = 20, 30\nscan_kA = 0.02\n"
             "scan_polarization = linear, circular\nscan_nk = 2 2 1\n")
    res, _, _ = _run_scan(tmp_path, "single_field", extra)
    out = tmp_path / "single_field"
    assert set(res["output_files"]) == set(os.listdir(out))
    for name in ("gap_vs_field_circular.png", "gap_vs_field_linear.png"):
        lines = figs[name]
        assert len(lines) == 2
        for ln in lines:
            assert len(ln["x"]) == 1
            assert ln["marker"] == "o"
            assert ln["markersize"] >= 4.0


def test_multisign_and_elliptic_gap_map_names(tmp_path):
    # Two handedness branches produce two physical circular map files.
    extra = ("scan_hw = 20, 30\nscan_kA = 0.02, 0.04\n"
             "scan_sign = -1, 1\nscan_polarization = circular\n"
             "scan_nk = 2 2 1\n")
    res, _, _ = _run_scan(tmp_path, "signs", extra)
    out = tmp_path / "signs"
    assert set(res["output_files"]) == set(os.listdir(out))
    assert "gap_map_circular_plus.png" in res["output_files"]
    assert "gap_map_circular_minus.png" in res["output_files"]
    assert "gap_map.png" not in res["output_files"]

    # Ellipticity and phase are identified explicitly in map filenames.
    extra_e = ("scan_hw = 20, 30\nscan_kA = 0.02, 0.04\n"
               "scan_polarization = elliptical\n"
               "scan_ellipticity = 0.2, 0.8\nscan_phi_deg = 0, 90\n"
               "scan_nk = 2 2 1\n")
    res_e, _, _ = _run_scan(tmp_path, "ellip", extra_e)
    names = set(res_e["output_files"])
    assert set(names) == set(os.listdir(tmp_path / "ellip"))
    assert any("r0p2" in n and "phi0deg" in n for n in names)
    assert any("r0p8" in n and "phi90deg" in n for n in names)
    assert all(not re.search(r"gap_map_\d+\.png", n) for n in names)


# 2. preflight: scan values, occupancy/VBM rules, shared by check and run
def _assert_preserved_error(tmp_path, mutate, match):
    d = _model_dir(tmp_path)
    out = d / "old"
    out.mkdir()
    (out / "result.json").write_text("old result", encoding="utf-8")
    (out / "gap_report.csv").write_text("old gap", encoding="utf-8")
    base_extra = ("scan_hw = 20\nscan_kA = 0.02\nscan_nk = 2 2 1\n")
    inp = _config(d, extra=base_extra)
    cfg = load_v040_input(inp, overwrite=True)
    mutate(cfg)
    with pytest.raises(V040Error, match=match):
        run_v040(cfg, str(out))
    assert (out / "result.json").read_text(encoding="utf-8") == "old result"
    assert (out / "gap_report.csv").read_text(encoding="utf-8") == "old gap"


@pytest.mark.parametrize("mutate,match", [
    (lambda c: (c["field_scan"].pop("scan_hw", None),
                c["drive"].pop("hw", None)),
     "photon energy"),
    (lambda c: c["field_scan"].update(scan_hw=[]), "photon energy"),
    (lambda c: c["field_scan"].update(scan_hw=[float("nan")]), "finite"),
    (lambda c: c["field_scan"].update(scan_hw=[0.0]), "> 0"),
    (lambda c: c["field_scan"].update(scan_kA=[-0.02]), ">= 0"),
    (lambda c: c["field_scan"].update(polarizations=[]),
     "scan_polarization"),
    (lambda c: c["field_scan"].update(scan_sign=[0]), "-1 or \\+1"),
    (lambda c: c["field_scan"].update(scan_ellipticities=[]),
     "scan_ellipticity"),
    (lambda c: c["field_scan"].update(scan_phis=[float("inf")]), "finite"),
    (lambda c: c["field_scan"].update(scan_nk=[4.5, 4, 1]),
     "positive integers"),
    (lambda c: c["field_scan"].update(scan_nk=[0, 4, 1]),
     "positive integers"),
    (lambda c: c["field_scan"].update(scan_nk=[4, "x", 1]),
     "positive integers"),
    (lambda c: c["field_scan"].update(refine_nk=[4, 4.5, 1]),
     "positive integers"),
    (lambda c: c["field_scan"].update(candidate_gap_ev=-0.01), ">= 0"),
])
def test_scan_preflight_rejects_bad_values_without_cleanup(
        tmp_path, mutate, match):
    _assert_preserved_error(tmp_path, mutate, match)


def test_scan_zero_points_rejected():
    cfg = dict(calc=["field_scan"],
               drive=dict(hw=20.0, polarization="circular", sign=1),
               field_scan=dict(scan_hw=[20.0], scan_kA=[0.02],
                               polarizations=[]),
               calc_mode="fast", output_level="standard")
    with pytest.raises(V040Error, match="scan_polarization"):
        _scan_combinations(cfg, model=None)


def test_occupancy_requirements_and_non_gap_bands_allowed(tmp_path):
    d = _model_dir(tmp_path)
    # field_scan needs num_occupied/num_electrons for band-gap evaluation.
    inp = _config(d, occ_line="", extra=(
        "scan_hw = 20\nscan_kA = 0.02\nscan_nk = 2 2 1\n"))
    with pytest.raises(V040Error, match="field_scan requires num_occupied"):
        run_v040(load_v040_input(inp), str(tmp_path / "no_occ_scan"))
    # VBM reference needs occupied band count.
    inp_vbm = _config(d, calc="bands", occ_line="",
                      extra="energy_reference = vbm\n")
    with pytest.raises(V040Error, match="vbm requires num_occupied"):
        run_v040(load_v040_input(inp_vbm), str(tmp_path / "no_occ_vbm"))
    # Bands and HR export with a non-VBM reference must not demand occupancy.
    inp_bands = _config(d, calc="bands export_dressed", occ_line="",
                        extra="hw = 20\ngamma = 0.1\n")
    res = run_v040(load_v040_input(inp_bands), str(tmp_path / "no_occ_bands"))
    assert res["status"] == "OK"
    assert res["model"]["num_occupied_bands"] is None
    assert set(res["output_files"]) == set(os.listdir(tmp_path / "no_occ_bands"))
    assert res["export_validation"]["status"] == "PASS"


def test_cli_check_and_run_share_preflight_without_traceback(
        tmp_path, capsys):
    d = _model_dir(tmp_path)
    out = d / "old"
    out.mkdir()
    (out / "result.json").write_text("old result", encoding="utf-8")

    # Invalid scan mesh: both check and run fail concisely; old output stays.
    inp_bad = _config(d, extra=(
        "scan_hw = 20\nscan_kA = 0.02\nscan_nk = 0 2 1\n"))
    rc = main(["check", inp_bad])
    captured = capsys.readouterr()
    assert rc == 2
    assert "check failed:" in captured.err
    assert "Traceback" not in captured.err + captured.out
    rc = main(["run", inp_bad, "--outdir", str(out), "--overwrite"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "input/model error:" in captured.err
    assert "Traceback" not in captured.err + captured.out
    assert (out / "result.json").read_text(encoding="utf-8") == "old result"

    # Missing photon energy and missing occupancy are concise input errors.
    inp_hw = _config(d, extra="scan_kA = 0.02\nscan_nk = 2 2 1\n")
    assert main(["check", inp_hw]) == 2
    captured = capsys.readouterr()
    assert "photon energy" in captured.err and "Traceback" not in captured.err
    inp_occ = _config(d, occ_line="", extra=(
        "scan_hw = 20\nscan_kA = 0.02\nscan_nk = 2 2 1\n"))
    assert main(["run", inp_occ, "--outdir", str(d / "new_out")]) == 2
    captured = capsys.readouterr()
    assert "num_occupied" in captured.err and "Traceback" not in captured.err
    assert not (d / "new_out").exists()

    # Valid input: check passes and the documented run command form works.
    inp_ok = _config(d, extra=(
        "scan_hw = 20\nscan_kA = 0.02\nscan_nk = 2 2 1\n"))
    assert main(["check", inp_ok]) == 0
    capsys.readouterr()
    rc = main(["run", inp_ok, "--outdir", str(d / "results_ok")])
    assert rc == 0
    assert (d / "results_ok" / "result.json").is_file()


def test_debug_run_output_files_match_disk(tmp_path):
    d = _model_dir(tmp_path)
    inp = _write_input(d, BASE.format(
        calc="bands export_dressed", occ_line="num_occupied = 1",
        pol="circular", extra="hw = 20\ngamma = 0.1\n", nk_seg=4)
        .replace("output_level = standard", "output_level = debug"))
    res = run_v040(load_v040_input(inp), str(tmp_path / "debug_out"))
    out = tmp_path / "debug_out"
    assert set(res["output_files"]) == set(os.listdir(out))
    for name in ("harmonics.npz", "effective_hr.npz",
                 "physics_validity.json", "convergence.json",
                 "bands_static.png", "bands_dressed.png",
                 "bands_zoom.png", "bands_comparison.png"):
        assert name in res["output_files"]
        assert (out / name).is_file()


# 3. bounded stage progress distinct from k-point sampling
def test_progress_stage_total_and_sampling_are_separate(tmp_path):
    d = _model_dir(tmp_path)
    inp = _config(d, calc="bands export_dressed",
                  extra="hw = 20\ngamma = 0.1\n", nk_seg=30)
    stream = io.StringIO()
    res = run_v040(load_v040_input(inp), str(tmp_path / "progress"),
                   progress_stream=stream)
    assert res["status"] == "OK"
    text = stream.getvalue()
    pat = re.compile(
        r"\] \w+ \| (\d+)/(\d+) stages \((\d+)%\) \| elapsed=[\d.]+s "
        r"\| eta=(-?[\d.]+)s")
    stages = pat.findall(text)
    assert stages, text
    total = int(stages[0][1])
    assert len(stages) == total
    assert [int(s[0]) for s in stages] == list(range(1, total + 1))
    assert all(int(s[0]) <= int(s[1]) == total for s in stages)
    assert stages[-1][2] == "100"
    assert all(float(s[3]) >= 0 for s in stages)
    assert "eta=-" not in text
    sample = re.findall(
        r"\] effective_bands \| sampling (\d+)/(\d+) k-points \((\d+)%\)",
        text)
    assert len(sample) >= 2
    assert sample[-1][0] == sample[-1][1]
    assert sample[-1][2] == "100"
    # Sampling lines never masquerade as stage updates.
    assert len(stages) == int(stages[0][1])
    assert "17/10" not in text


def test_progress_update_cannot_exceed_total():
    stream = io.StringIO()
    prog = Progress(2, label="stages", stream=stream)
    prog.phase = "demo"
    prog.update()
    prog.update()
    prog.update()
    assert prog.done == 2
    text = stream.getvalue()
    assert "3/2" not in text and "(100%)" in text
    assert "eta=-" not in text


# 4. sanitized public example outputs and honest WT provenance
def test_public_example_results_are_portable_and_current():
    res_dir = os.path.join(ROOT, "examples", "graphene", "results")
    data = json.loads(open(os.path.join(res_dir, "result.json"),
                           encoding="utf-8").read())
    assert data["version"] == "0.4.9"
    assert data["input"] == "floquet.in"
    assert data["root"] == "."
    for item in data["wannier_files"]:
        path = item.get("path")
        if path:
            assert not os.path.isabs(path)
            assert ":" not in path and "\\\\" not in path
    forbidden = [r"[A-Za-z]:[\\/]", r"15756", r"_v043_tmp", r"v044_review",
                 r"WorkBuddy", r"Desktop"]
    text_files = [f for f in os.listdir(res_dir)
                  if f.endswith((".json", ".csv", ".dat", ".log"))]
    for fn in text_files:
        txt = open(os.path.join(res_dir, fn), encoding="utf-8",
                   errors="replace").read()
        for pat in forbidden:
            assert not re.search(pat, txt), (fn, pat)
    assert sorted(f for f in os.listdir(res_dir) if f.endswith(".png")) == [
        "bands_comparison.png", "bands_dressed.png", "bands_static.png"]
    assert not [f for f in os.listdir(res_dir)
                if f.lower().endswith((".pdf", ".svg"))]
    # result.json lists the files written by `run`; the two extra single
    # figures in the published directory come from the separate plot step.
    assert set(data["output_files"]) == (
        set(os.listdir(res_dir)) - {"bands_static.png", "bands_dressed.png"})


def test_wanniertools_provenance_records_original_and_review_versions():
    p = os.path.join(ROOT, "examples", "graphene", "wanniertools",
                     "topology_summary.json")
    doc = json.loads(open(p, encoding="utf-8").read())
    prov = doc["provenance"]
    assert prov["original_floquet_soc_version"] == "0.4.2"
    assert prov["original_wanniertools_version"] == "2.7.1"
    assert prov["review_floquet_soc_version"] == "0.4.5"
    assert prov["raw_wanniertools_recomputed_in_review"] is False
