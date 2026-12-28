# -*- coding: utf-8 -*-
"""v0.4.7 scientific-correctness regression tests (frozen in 0.4.8).

Covers:
* explicit ``pmax`` is independent of ``m_sp`` / ``n_harm`` and ``n_step``
  across every first-order van Vleck path;
* ``pmax`` and ``pmax+2`` are genuinely independent calculations;
* Sambe construction keeps its own ``pmax >= 2*n_harm`` completeness rule;
* algorithm and cache fingerprint versions are bumped;
* pre-export resource estimation and strict-zero R-block audit;
* explicit ``use_ws_distance=false`` overrides automatic wsvec discovery.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np

from floquet_soc.core.fingerprint import ALGORITHM_VERSION as FP_VERSION
from floquet_soc.core.model_factory import build_model
from floquet_soc.core.wannier import estimate_hr_export_resources, write_hr
from floquet_soc.drives.peierls import Drive
from floquet_soc.solvers.effective import effective_hamiltonian
from floquet_soc.solvers.sambe import fourier_components, sambe_modes
from floquet_soc.version import ALGORITHM_VERSION, __version__
from floquet_soc.workflows.v040 import load_v040_input, run_v040

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.path.join(ROOT, "tests", "cases", "graphene")
MODEL_FILES = ("wannier90.win", "wannier90_hr.dat", "wannier90_centres.xyz")
K = np.array([0.13, 0.27, 0.0])


def _setup(tmp_path):
    for fn in MODEL_FILES:
        shutil.copy2(os.path.join(CASE, fn), tmp_path / fn)
    (tmp_path / "floquet.in").write_text(
        "calc = bands\nname = graphene\nkind = wannier90\nroot = .\n"
        "num_occupied = 1\nfermi_ev = 0.0\npolarization = circular\n"
        "hw = 8.0 eV\nkA = 0.5 1/Ang\npmax = 2\nn_step = 150\nm_sp = 8\n"
        "kpath = G 0 0 0 ; K 0.3333333333 0.3333333333 0\n",
        encoding="utf-8")
    cfg = load_v040_input(str(tmp_path / "floquet.in"))
    model = build_model(cfg)
    drive = Drive.from_config(
        {"hw": 8.0, "amplitude": 0.5, "polarization": "circular", "sign": 1})
    return cfg, model, drive


def test_explicit_pmax_independent_of_m_sp(tmp_path):
    _cfg, model, drive = _setup(tmp_path)
    for pmax in (2, 4, 6):
        ref = effective_hamiltonian(model, drive, K, pmax=pmax,
                                    n_harm=3, n_step=200,
                                    check_validity=False)
        for m_sp in (8, 32):
            h = effective_hamiltonian(model, drive, K, pmax=pmax,
                                      n_harm=m_sp, n_step=200,
                                      check_validity=False)
            assert np.max(np.abs(h - ref)) == 0.0
    e2 = np.linalg.eigvalsh(effective_hamiltonian(
        model, drive, K, pmax=2, n_harm=32, check_validity=False))
    e4 = np.linalg.eigvalsh(effective_hamiltonian(
        model, drive, K, pmax=4, n_harm=32, check_validity=False))
    assert float(np.max(np.abs(e2 - e4))) > 1e-12


def test_sambe_construction_keeps_independent_completeness_rule(tmp_path):
    _cfg, model, drive = _setup(tmp_path)
    hp = fourier_components(model, drive, K, n_harm=4, pmax=2)
    assert hp["pmax"] == 4
    sam = sambe_modes(model, drive, K, n_harm=3)
    assert sam["pmax"] == 6
    assert sam["pmax_sufficient"] is True


def test_algorithm_and_fingerprint_versions_bumped():
    assert __version__ == "0.4.8"
    assert ALGORITHM_VERSION == "vv1-peierls-ndegen-wsvec-0.4.7"
    assert FP_VERSION == "floquet_soc.effective_hr.sha256.v3"


def test_hr_export_resource_estimate_and_zero_blocks(tmp_path):
    mdir = tmp_path / "model"
    mdir.mkdir()
    _cfg, model, _drive = _setup(mdir)
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], int)
    H = np.zeros((3, model.nw, model.nw), dtype=complex)
    H[1, 0, 1] = 0.2
    H[2] = H[1].conj().T
    est = estimate_hr_export_resources(model.nw, R, H, decimals=15, pmax=3)
    assert est["strictly_zero_r_blocks"] == 1
    assert est["r_minus_r_paired"] is True
    assert est["compaction_enabled"] is False
    assert est["lossy_truncation_enabled"] is False
    assert est["decimals"] == 15
    p = str(tmp_path / "wannier90_hr.dat")
    write_hr(p, model.nw, R, np.ones(len(R), int), H, decimals=15)
    assert abs(os.path.getsize(p) - est["estimated_file_bytes"]) < 100


def test_explicit_wsvec_false_overrides_auto_discovery(tmp_path):
    for fn in MODEL_FILES:
        shutil.copy2(os.path.join(CASE, fn), tmp_path / fn)
    # A wsvec file present in the folder must NOT activate wsvec when false.
    shutil.copy2(os.path.join(CASE, "wannier90_hr.dat"),
                 tmp_path / "wannier90_wsvec.dat")
    with open(os.path.join(CASE, "floquet.in"), encoding="utf-8") as fh:
        txt = fh.read()
    txt += "\nuse_ws_distance = false\n"
    (tmp_path / "floquet.in").write_text(txt, encoding="utf-8")
    cfg = load_v040_input(str(tmp_path / "floquet.in"))
    assert bool(build_model(cfg).use_ws_distance) is False
    txt2 = txt.replace("use_ws_distance = false", "use_ws_distance = true")
    (tmp_path / "floquet.in").write_text(txt2, encoding="utf-8")
    cfg2 = load_v040_input(str(tmp_path / "floquet.in"))
    assert cfg2["files"]["wsvec_use_ws_distance"] is True


def test_workflow_end_to_end_pmax_not_overridden_by_m_sp(tmp_path):
    for fn in MODEL_FILES:
        shutil.copy2(os.path.join(CASE, fn), tmp_path / fn)
    with open(os.path.join(CASE, "floquet.in"), encoding="utf-8") as fh:
        txt = fh.read()
    import re
    txt = re.sub(r"^pmax\s*=\s*\S+", "pmax = 2", txt, flags=re.M)
    txt = re.sub(r"^m_sp\s*=\s*\S+", "m_sp = 32", txt, flags=re.M)
    (tmp_path / "floquet.in").write_text(txt, encoding="utf-8")
    cfg = load_v040_input(str(tmp_path / "floquet.in"))
    res = run_v040(cfg, str(tmp_path / "results"))
    assert res["solver_settings"]["pmax"] == 2
    assert res["solver_settings"]["m_sp"] == 32
    assert res["version"] == "0.4.8"
