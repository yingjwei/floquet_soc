# -*- coding: utf-8 -*-
"""v0.4.4 stability-patch regression tests.

Covers the three requested fixes:
1. explicit user ``a_ref`` has priority over the lattice reference in both
   single-point and parameter-scan drives (gamma / a_ref = kA);
2. all input, scan-combination and output-path checks finish before old
   results are removed, and both overwrite and resume reject symlinked
   software outputs;
3. exact quasienergy comparisons use one-to-one periodic matching for
   equal-dimension spectra and physical-branch selection for the Sambe
   extended space, marking unreliable matches as unverified.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

from floquet_soc.solvers.sambe import match_sambe_quasienergies
from floquet_soc.solvers.validity import build_validity_report
from floquet_soc.workflows import validity_diag as vd
from floquet_soc.workflows.v040 import (
    CACHE_SCHEMA, V040Error, load_v040_input, run_v040,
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
num_occupied = 1
fermi_ev = 0.0
polarization = circular
{hw_line}
{field_line}
{aref_line}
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


def _force_symlink(monkeypatch, link, target=None, stub=""):
    """Create a real symlink, or emulate one when the OS denies the privilege.

    On Windows without developer mode ``os.symlink`` raises WinError 1314;
    the fallback writes the stub file and monkeypatches ``os.path.islink``
    so the production symlink-rejection branch is still exercised.
    """
    link = os.path.abspath(str(link))
    try:
        if os.path.lexists(link):
            os.unlink(link)
        os.symlink(target if target is not None else link + ".target", link)
        return True
    except (OSError, NotImplementedError):
        with open(link, "w", encoding="utf-8") as fh:
            fh.write(stub)
        real_islink = os.path.islink

        def _fake_islink(p):
            return os.path.abspath(str(p)) == link or real_islink(p)

        monkeypatch.setattr(os.path, "islink", _fake_islink)
        return False


# 1. custom a_ref priority: single point and scan both give gamma/a_ref
@pytest.mark.parametrize("use_custom", [True, False])
def test_custom_a_ref_single_point_and_scan(tmp_path, use_custom):
    d = _model_dir(tmp_path)
    aref = "a_ref = 5.0 Ang" if use_custom else ""
    expected = (0.1 / 5.0 if use_custom else 0.1 / 2.4595121467478056)
    if use_custom:
        assert expected == pytest.approx(0.02, rel=1e-14)

    inp = _write_input(d, BASE.format(
        calc="bands", hw_line="hw = 20.0 eV", field_line="gamma = 0.1",
        aref_line=aref, extra=""))
    res = run_v040(load_v040_input(inp), str(d / "single"))
    assert res["drive"]["a_ref"] == pytest.approx(5.0 if use_custom
                                                  else 2.4595121467478056)
    assert res["drive"]["gamma"] == pytest.approx(0.1)
    assert res["drive"]["q0"] == pytest.approx(expected, rel=1e-12)
    assert res["drive"]["e_peak"] == pytest.approx(10.0 * 20.0 * expected,
                                                   rel=1e-10)

    inp2 = _write_input(d, BASE.format(
        calc="field_scan", hw_line="", field_line="",
        aref_line=aref,
        extra="scan_hw = 2, 4\nscan_gamma = 0.1\nscan_nk = 4 4 1\n"))
    res2 = run_v040(load_v040_input(inp2), str(d / "scan"))
    rows = res2["field_scan"]["rows"]
    assert len(rows) == 2
    for row in rows:
        assert row["kA_inv_ang"] == pytest.approx(expected, rel=1e-12)
        assert row["gamma"] == pytest.approx(0.1)
        assert row["E0_v_nm"] == pytest.approx(
            10.0 * row["hw_ev"] * expected, rel=1e-10)


# 2. complete preflight before cleanup and symlink conflicts
def test_preflight_errors_never_delete_existing_results(tmp_path):
    d = _model_dir(tmp_path)
    out = d / "old_results"
    out.mkdir()
    (out / "result.json").write_text("old result", encoding="utf-8")
    (out / "gap_report.csv").write_text("old gap", encoding="utf-8")
    (out / "notes.txt").write_text("user notes", encoding="utf-8")

    def snapshot():
        return {fn: (out / fn).read_text(encoding="utf-8")
                for fn in ("result.json", "gap_report.csv", "notes.txt")}

    before = snapshot()

    # (a) invalid scan combination with overwrite = true
    inp_scan = _write_input(d, BASE.format(
        calc="field_scan", hw_line="", field_line="", aref_line="",
        extra=("scan_hw = 2, 4\nscan_kA = 0.05 1/Ang\n"
               "scan_gamma = 0.1\nscan_nk = 4 4 1\n")))
    with pytest.raises(V040Error, match="conflicting scan field axes"):
        run_v040(load_v040_input(inp_scan, overwrite=True), str(out))
    assert snapshot() == before

    # (b) invalid scan mesh and conflicting fixed_E0 definitions
    inp_mesh = _write_input(d, BASE.format(
        calc="field_scan", hw_line="", field_line="", aref_line="",
        extra=("scan_hw = 2, 4\nscan_kA = 0.05 1/Ang\n"
               "scan_nk = 0 4 1\n")))
    with pytest.raises(V040Error, match="no drive block|k mesh|positive|"
                                        "path conflict|scan"):
        run_v040(load_v040_input(inp_mesh, overwrite=True), str(out))
    assert snapshot() == before

    # (c) bands task without a drive block: must fail before cleanup
    inp_bands = _write_input(d, BASE.format(
        calc="bands", hw_line="", field_line="", aref_line="", extra=""))
    cfg = load_v040_input(inp_bands, overwrite=True)
    cfg.pop("drive", None)
    with pytest.raises(V040Error, match="no drive block configured"):
        run_v040(cfg, str(out))
    assert snapshot() == before


def test_overwrite_and_resume_reject_symlinked_software_outputs(
        tmp_path, monkeypatch):
    d = _model_dir(tmp_path)
    inp = _write_input(d, BASE.format(
        calc="field_scan", hw_line="", field_line="", aref_line="",
        extra="scan_hw = 2\nscan_kA = 0.05\nscan_nk = 4 4 1\n"))

    # overwrite: result.json is a symlink to a protected external file
    target = tmp_path / "protected_target.txt"
    target.write_text("do not touch", encoding="utf-8")
    out = d / "overwrite_symlink"
    out.mkdir()
    (out / "gap_report.csv").write_text("stale gap", encoding="utf-8")
    _force_symlink(monkeypatch, out / "result.json", str(target),
                   stub="stale result")
    with pytest.raises(V040Error, match="symbolic link"):
        run_v040(load_v040_input(inp, overwrite=True), str(out))
    assert target.read_text(encoding="utf-8") == "do not touch"
    assert (out / "gap_report.csv").read_text(encoding="utf-8") == "stale gap"

    # resume: another software output (result.json) is a symlink
    out2 = d / "resume_symlink"
    out2.mkdir()
    cache_doc = json.dumps(dict(schema=CACHE_SCHEMA, version=1,
                                n_points=0, points={}))
    (out2 / "field_scan_cache.json").write_text(cache_doc, encoding="utf-8")
    _force_symlink(monkeypatch, out2 / "result.json", str(target),
                   stub="stale result")
    with pytest.raises(V040Error, match="symbolic link"):
        run_v040(load_v040_input(inp, resume=True), str(out2))
    assert (out2 / "field_scan_cache.json").read_text(
        encoding="utf-8") == cache_doc
    assert target.read_text(encoding="utf-8") == "do not touch"

    # resume: the checkpoint file itself is a symlink
    out3 = d / "resume_cache_symlink"
    out3.mkdir()
    ext_cache = tmp_path / "external_cache.json"
    ext_cache.write_text(cache_doc, encoding="utf-8")
    _force_symlink(monkeypatch, out3 / "field_scan_cache.json",
                   str(ext_cache), stub=cache_doc)
    with pytest.raises(V040Error, match="symbolic link"):
        run_v040(load_v040_input(inp, resume=True), str(out3))
    assert ext_cache.read_text(encoding="utf-8") == cache_doc


# 3. one-to-one periodic matching and Sambe physical-branch selection
def test_one_to_one_periodic_spectrum_matching():
    # Old nearest-neighbour lookup matched both zeros of a to b[0] -> 0.0.
    assert vd._wrap_diff([0.0, 0.0], [0.0, 0.01], 10.0) == pytest.approx(
        0.01, abs=1e-15)
    # Periodic folding: -0.02 is 0.98 on the circle modulo 1.0.
    assert vd._wrap_diff([-0.02, 0.02], [0.98, 0.01], 1.0) == pytest.approx(
        0.01, abs=1e-15)
    # Different dimensions cannot be matched one-to-one -> unverified (None).
    assert vd._wrap_diff([0.0, 0.2], [0.0], 1.0) is None
    assert vd._wrap_diff([0.0, np.nan], [0.0, 0.0], 1.0) is None


def test_sambe_physical_branch_selection_and_dark_states():
    hw = 1.0
    # Two physical modes at 0.1 and 0.4, each split over three photon
    # replicas (m0 weights sum to one per physical cluster), plus a dark
    # Sambe state at 0.25 with zero physical weight.
    ev = np.array([0.1, 1.1, -0.9, 0.4, 1.4, -0.6, 0.25])
    w = np.array([1 / 3] * 3 + [1 / 3] * 3 + [0.0])
    sam = dict(eigenvalues=ev, m0_weights=w,
               edge_weights=np.zeros_like(w), pmax_sufficient=True)
    res = match_sambe_quasienergies([0.1, 0.4], sam, hw, n_phys=2)
    assert res["status"] == "MATCHED"
    assert res["validated"] is True
    assert res["max_mismatch_ev"] == pytest.approx(0.0, abs=1e-12)
    assert len(res["sambe_modes_ev"]) == 2
    assert sorted(res["sambe_modes_ev"]) == pytest.approx([0.1, 0.4])
    assert res["sambe_dark_clusters"] == 1

    # Ambiguous physical weights cannot identify the branches reliably.
    sam_bad = dict(eigenvalues=np.array([0.1, 0.3, 0.55]),
                   m0_weights=np.array([0.2, 0.3, 0.5]),
                   edge_weights=np.zeros(3), pmax_sufficient=True)
    bad = match_sambe_quasienergies([0.1, 0.2], sam_bad, hw, n_phys=2)
    assert bad["status"] == "AMBIGUOUS_MODES"
    assert bad["validated"] is False
    assert bad["reasons"]


class _DummyModel:
    nw = 2


class _DummyDrive:
    hw = 1.0


def test_unreliable_exact_match_is_marked_unverified(monkeypatch):
    def fake_evo(*args, **kwargs):
        eps = np.array([0.1, 0.2])
        return dict(eps=eps, eps_u=eps)

    def fake_sam(*args, **kwargs):
        return dict(eigenvalues=np.array([0.1, 0.3, 0.55]),
                    m0_weights=np.array([0.2, 0.3, 0.5]),
                    edge_weights=np.zeros(3), pmax_sufficient=True)

    monkeypatch.setattr(vd, "floquet_modes", fake_evo)
    monkeypatch.setattr(vd, "sambe_modes", fake_sam)
    out = vd.compute_exact_solvers(
        _DummyModel(), _DummyDrive(), np.array([[0.0, 0.0, 0.0]]),
        pmax=3, n_step=40, m_sp=4, do_quasi=True, n_harm=1, max_points=1)
    assert out["quasi_status"] == "EXECUTED"
    assert out["sambe_match_status"] == "UNVERIFIED"
    assert out["sambe_unverified_reasons"]
    assert "max_sambe_vs_evolution_quasienergy_diff_ev" not in out

    rep = build_validity_report(exact_solvers=out)
    comp = rep["components"]["exact_solver_check"]
    assert comp["status"] == "NOT_EVALUATED"
    assert comp["metrics"]["solver_consistency_ev"] is None
    assert comp["match_status"]["sambe_vs_evolution"] == "UNVERIFIED"

    # The rigorous convergence check applies the same rule.
    out2 = vd.compute_rigorous_convergence(
        _DummyModel(), _DummyDrive(), np.array([[0.0, 0.0, 0.0]]),
        pmax=3, n_step=40, m_sp=4, n_harm=1)
    assert out2["time_step"]["status"] == "PASS"
    assert out2["time_step"]["max_quasienergy_diff_ev"] == pytest.approx(0.0)
    assert out2["photon_sectors"]["status"] == "UNVERIFIED"
    assert out2["photon_sectors"]["change_ev"] is None
    assert out2["photon_sectors"]["max_mismatch_vs_evolution_ev"] == {
        "1": None, "2": None}
