# -*- coding: utf-8 -*-
"""v0.4.6 maintenance-patch regression tests.

Covers: physical-drive deduplication in field_scan (linear/handedness and
equivalent circular/elliptical drives), consistent cache/progress/resume/output
bookkeeping after dedup, and CSV/JSON status ordering and vocabulary for exact
solver diagnostics (local k-point verification, never a whole-BZ PASS).
"""
from __future__ import annotations

import csv
import io
import json
import os
import shutil

import pytest

from floquet_soc.solvers.validity import STATUS_VOCABULARY, normalize_status
from floquet_soc.workflows.v040 import (
    Progress, _drive_physical_key, _scan_combinations,
    load_v040_input, run_v040,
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
polarization = {pol}
hw = 20
kA = 0.05
{extra}
kpath = A 0.3133333333 -0.3133333333 0 ; K 0.3333333333 -0.3333333333 0
nk_seg = 4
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


def _config(d, *, calc="field_scan", pol="circular", extra=""):
    p = d / "floquet.in"
    p.write_text(BASE.format(calc=calc, pol=pol, extra=extra),
                 encoding="utf-8")
    return str(p)


def _rows(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _run(tmp_path, name, *, calc="field_scan", extra="", resume=False):
    d = _model_dir(tmp_path)
    out = tmp_path / name
    body = extra + ("resume = true\n" if resume else "")
    inp = _config(d, calc=calc, extra=body)
    stream = io.StringIO()
    res = run_v040(load_v040_input(inp), str(out), progress_stream=stream)
    return res, out, stream.getvalue()


# 1. linear polarization is not duplicated over scan_sign
def test_linear_scan_deduplicated_over_sign(tmp_path):
    extra = ("scan_hw = 20, 30\n"
             "scan_kA = 0.02, 0.04\n"
             "scan_polarization = linear, circular\n"
             "scan_sign = -1, 1\n"
             "scan_nk = 2 2 1\n")
    res, out, log = _run(tmp_path, "dedup", extra=extra)
    rows = res["field_scan"]["rows"]
    # 2 hw x 2 kA x (2 linear + 2 circular signs) = 12 distinct drives
    assert len(rows) == 12
    assert res["field_scan"]["points"] == 12
    assert sum(1 for r in rows if r["polarization"] == "linear") == 4
    assert sum(1 for r in rows if r["polarization"] == "circular") == 8
    assert len({r["cache_key"] for r in rows}) == 12
    assert len({_drive_physical_key(
        {"hw": r["hw_ev"], "q0": r["kA_inv_ang"], "ratio": r["ellipticity"],
         "phi": r["phi_rad"], "e1": (1, 0, 0), "e2": (0, 1, 0)})
        for r in rows}) == 12
    scan_lines = [ln for ln in log.splitlines() if "12 scan points" in ln]
    assert len(scan_lines) == 12
    assert "(100%)" in scan_lines[-1] and "eta=0.0s" in scan_lines[-1]
    assert "eta=-" not in log
    ck = json.loads((out / "field_scan_cache.json").read_text(
        encoding="utf-8"))
    assert ck["n_points"] == 12
    files = set(os.listdir(out))
    assert set(res["output_files"]) == files
    assert "gap_report.csv" in files
    assert "gap_map_linear.png" in files
    assert "gap_map_circular_plus.png" in files
    assert "gap_map_circular_minus.png" in files
    assert "gap_map_linear_plus.png" not in files
    assert "gap_map_linear_minus.png" not in files

    # Resume uses the same deduplicated 12-point checkpoint list.
    res2, _, _ = _run(tmp_path, "dedup", extra=extra, resume=True)
    assert res2["field_scan"]["points"] == 12
    assert res2["field_scan"]["cache_hits"] == 12
    crows = _rows(out / "gap_report.csv")
    assert len(crows) == 12
    assert len({x["cache_key"] for x in crows}) == 12


# 2. equivalent circular / elliptical drives collapse to one physical task
def test_equivalent_circular_and_elliptical_drives_dedup(tmp_path):
    extra = ("scan_hw = 20\n"
             "scan_kA = 0.02, 0.04\n"
             "scan_polarization = circular, elliptical\n"
             "scan_ellipticity = 1.0, 0.2\n"
             "scan_phi_deg = 90, 0\n"
             "scan_nk = 2 2 1\n")
    d = _model_dir(tmp_path)
    combos, _ = _scan_combinations(
        load_v040_input(_config(d, extra=extra)), None)
    # circular sign=+1 equals elliptical (r=1, phi=90deg), so that
    # elliptical label is absorbed; 2 kA x 4 physical drives remain.
    assert len(combos) == 8
    pols = [c[5]["polarization"] for c in combos]
    assert pols.count("circular") == 2
    assert pols.count("elliptical") == 6
    res, out, _ = _run(tmp_path, "equiv", extra=extra)
    assert res["field_scan"]["points"] == 8
    assert set(res["output_files"]) == set(os.listdir(out))


# 3. CSV is written after diagnostics: do_exact status matches result.json
def test_exact_status_csv_json_consistent(tmp_path):
    extra = "do_exact = true\ndo_quasi = true\n"
    res, out, _ = _run(tmp_path, "exact", calc="bands", extra=extra)
    ex = res["exact_solvers"]
    assert ex["exact_status"] == "EXECUTED"
    assert ex["quasi_status"] == "EXECUTED"
    assert ex["exact_kpoints"]
    rows = _rows(out / "gap_report.csv")
    assert len(rows) == 2
    for row in rows:
        assert row["exact_status"] == "EXECUTED"
        assert row["exact_solver_status"] in STATUS_VOCABULARY
        assert row["exact_solver_status"] == normalize_status(
            res["physics_validity"]["report"]["components"][
                "exact_solver_check"]["status"])
        assert row["validity_status"] in ("PASS", "NOT_VALIDATED")
        assert row["exact_kpoints"]
        assert "not whole Brillouin-zone PASS" in row["exact_validation_scope"]
    doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
    for row, jrow in zip(rows, doc["gaps"]):
        assert row["exact_status"] == jrow["exact_status"]
        assert row["exact_solver_status"] == jrow["exact_solver_status"]
        assert row["validity_status"] == jrow["validity_status"]


# 4. field_scan exact diagnostics use the same status vocabulary
def test_field_scan_exact_status_and_kpoints(tmp_path):
    extra = ("scan_hw = 20\nscan_kA = 0.05\nscan_nk = 2 2 1\n"
             "do_exact = true\n")
    res, out, _ = _run(tmp_path, "scan_exact", extra=extra)
    assert res["field_scan"]["exact_solvers"]["exact_status"] == "EXECUTED"
    assert res["field_scan"]["exact_solvers"]["exact_kpoints"]
    rows = _rows(out / "gap_report.csv")
    assert len(rows) == 1
    row = rows[0]
    assert row["exact_status"] == "EXECUTED"
    assert row["exact_solver_status"] in STATUS_VOCABULARY
    assert row["exact_kpoints"]
    assert "not whole Brillouin-zone PASS" in row["exact_validation_scope"]
    jrow = res["field_scan"]["rows"][0]
    assert row["exact_status"] == jrow["exact_status"]
    assert row["exact_solver_status"] == jrow["exact_solver_status"]
    assert row["validity_status"] == jrow["validity_status"]


# 5. status vocabulary helper
def test_status_vocabulary_normalization():
    assert normalize_status(None) == "NOT_EVALUATED"
    assert normalize_status("PASS") == "PASS"
    assert normalize_status("FAIL") == "FAIL"
    assert normalize_status("WARN") == "UNVERIFIED"
    assert normalize_status("UNVERIFIED") == "UNVERIFIED"
    assert normalize_status("NOT_REQUESTED") == "NOT_REQUESTED"
    assert normalize_status("NOT_EVALUATED") == "NOT_EVALUATED"
    assert normalize_status("NOT_VALIDATED") == "NOT_VALIDATED"
    assert normalize_status("VALIDATED_NONRESONANT") == "VALIDATED_NONRESONANT"
