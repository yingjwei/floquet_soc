# -*- coding: utf-8 -*-
"""Public validation case C: real spinor SOC Wannier model (MoS2-1Tp).

The raw dataset is not redistributed with the MIT package (GPL-3.0 upstream);
download instructions are in ``tests/cases/soc_material/README.md``.  When
the two files are absent, this module is skipped with an explicit reason.
When they are present, an autouse fixture verifies their SHA-256 digests
against ``reference.json`` automatically.

Scope: the model uses the atomic-position approximation for the Wannier
centres; the tests validate reading the real SOC Hamiltonian, numerical
evaluation and HR export read-back.  ``num_electrons = 28`` is a
band-selection input index, not evidence of the physical filling of a real
material, and this case does not validate light-induced topological phases.

Reference static eigenvalues in ``reference.json`` were computed with the
independent ``tbmodels`` package, not with ``floquet_soc``.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from floquet_soc.core.wannier import WannierModel
from floquet_soc.drives.peierls import Drive, peierls_fourier_components
from floquet_soc.solvers.effective import effective_hamiltonian
from floquet_soc.solvers.evolution import floquet_modes
from floquet_soc.workflows.dressed_export import run_export

CASE = Path(__file__).resolve().parent / "cases" / "soc_material"
REF = json.loads((CASE / "reference.json").read_text(encoding="utf-8"))
WIN = CASE / "wannier90.win"
HR = CASE / "wannier90_hr.dat"

pytestmark = [
    pytest.mark.external_data,
    pytest.mark.skipif(
        not (WIN.is_file() and HR.is_file()),
        reason="SOC dataset not downloaded into tests/cases/soc_material/ "
               "(download wannier90.win and wannier90_hr.dat from the pinned "
               "WannierTools commit; see tests/cases/soc_material/README.md)"),
]


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@pytest.fixture(scope="module", autouse=True)
def _verify_external_dataset_checksums():
    """Automatically check downloaded SOC files against reference.json."""
    if not (WIN.is_file() and HR.is_file()):
        return
    for name, path in (("wannier90.win", WIN),
                       ("wannier90_hr.dat", HR)):
        expected = REF["dataset"]["files"][name]["sha256"]
        actual = _sha256_file(path)
        if actual != expected:
            pytest.fail(
                f"SHA-256 mismatch for external dataset file {name}: "
                f"expected {expected}, got {actual}; re-download the pinned "
                f"WannierTools copy described in "
                f"tests/cases/soc_material/README.md")


def _model() -> WannierModel:
    return WannierModel.from_files(str(WIN), str(HR), None)


def _independent_parse_hr(path):
    lines = [ln.strip() for ln in Path(path).read_bytes().decode().splitlines()
             if ln.strip()]
    assert b"\r" not in Path(path).read_bytes()
    nw, nrpts = int(lines[1]), int(lines[2])
    idx = 3
    deg = []
    while len(deg) < nrpts:
        deg.extend(int(x) for x in lines[idx].split())
        idx += 1
    deg = np.asarray(deg[:nrpts], int)
    R = np.zeros((nrpts, 3), int)
    H = np.zeros((nrpts, nw, nw), complex)
    for ir in range(nrpts):
        for k in range(nw * nw):
            q = lines[idx].split()
            idx += 1
            assert len(q) == 7
            r = tuple(int(x) for x in q[:3])
            if k == 0:
                R[ir] = r
            else:
                assert tuple(R[ir]) == r
            H[ir, int(q[3]) - 1, int(q[4]) - 1] = complex(
                float(q[5]), float(q[6]))
    assert idx == len(lines)
    return nw, nrpts, deg, R, H


def test_dataset_metadata_and_reading():
    model = _model()
    assert model.nw == REF["model"]["num_wann"] == 48
    assert model.nrpts == REF["model"]["nrpts"] == 45
    assert model.win.get("num_bands") == REF["model"]["num_bands"] == 144
    assert model.win.get("spinors") is True
    assert model.ndegen.tolist().count(1) == 21
    assert model.ndegen.tolist().count(2) == 20
    assert model.ndegen.tolist().count(4) == 4
    assert model.wsvec_path is None and model.HR_full is None
    # real-space Hermiticity under R -> -R
    herr = model.hermiticity_errors()
    assert herr["HR_hermiticity_folded"] < 1e-14
    assert herr["n_unpaired_R"] == 0
    # displacement tensor from the atomic-position fallback centres
    assert model.tau_source.startswith("atomic-positions")
    d = model.displacement_tensor()
    assert d.shape == (model.nrpts, model.nw, model.nw, 3)
    assert np.all(np.isfinite(d))


def test_static_bands_match_independent_tbmodels_reference():
    model = _model()
    rng = np.random.default_rng(20261227)
    for k in rng.uniform(-0.5, 0.5, size=(25, 3)):
        H = model.Hk(k)
        assert np.max(np.abs(H - H.conj().T)) < 1e-12
        assert np.all(np.isfinite(H))
    for name, rd in REF["static_reference"]["high_symmetry_points"].items():
        k = {"G": [0, 0, 0], "X": [0.5, 0, 0], "S": [0.5, 0.5, 0],
             "Y": [0, 0.5, 0], "K": [1 / 3, 1 / 3, 0]}[name]
        ev = np.linalg.eigvalsh(model.Hk(np.asarray(k, float)))
        ref = np.asarray(rd["eigenvalues_ev"], float)
        assert np.max(np.abs(ev - ref)) < REF["tolerances"]["static_eigenvalue_ev"]
        assert abs(ev[28] - ev[27] - rd["gap_band28_29_ev"]) < 1e-10
    assert REF["static_reference"]["min_direct_gap_ev"] > 0.5


def test_nonzero_field_spectrum_and_export_readback(tmp_path):
    model = _model()
    drive = Drive(hw=REF["drive"]["hw_ev"], gamma=REF["drive"]["gamma"],
                  a_ref=model.a_ref, polarization="circular", sign=-1)
    kf = np.zeros(3)
    Heff = effective_hamiltonian(model, drive, kf, pmax=3, n_step=60,
                                 check_validity=False)
    assert np.max(np.abs(Heff - Heff.conj().T)) < 1e-11
    ev = np.linalg.eigvalsh(Heff)
    assert np.all(np.isfinite(ev))
    fm = floquet_modes(model, drive, kf, n_step=60, m_sp=8, pmax=3)
    assert fm["unitarity_error"] < 1e-10
    assert fm["herm_max"] < 1e-10

    cfg = {
        "name": "soc_material", "kind": "wannier90", "root": str(CASE),
        "files": {"win": "wannier90.win", "hr": "wannier90_hr.dat"},
        "num_electrons": 28,
        "kpath": [["G", [0, 0, 0]], ["X", [0.5, 0, 0]]],
        "nk_seg": 2,
        "drive": {"hw": REF["drive"]["hw_ev"],
                  "gamma": REF["drive"]["gamma"],
                  "polarization": "circular", "sign": -1},
        "numerics": {"n_step": 40, "pmax": 3, "m_sp": 4},
    }
    cfg_path = tmp_path / "soc.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    out = tmp_path / "export"
    res = run_export(str(cfg_path), str(out), run_id="soc", pmax=3,
                     nk_seg=2, n_step=40, do_quasi=False, seed=5)
    assert res["status"] == "PASS"
    val = json.loads((out / "validation.json").read_text())
    assert val["status"] == "PASS"
    assert val["format_correctness"]["status"] == "PASS"
    assert val["max_matrix_abs_diff_ev"] < REF["tolerances"]["export_readback_ev"]
    assert val["max_spectral_abs_diff_ev"] < REF["tolerances"]["export_readback_ev"]
    assert val["zero_field_regression_max_diff_ev"] < 1e-10
    assert val["effective_hr_ndegen_all_one"] is True
    assert val["exported_hr_file"] == "wannier90_hr.dat"
    # independent parser of the exported HR
    nw, nrpts, deg, R, H = _independent_parse_hr(out / "wannier90_hr.dat")
    assert nw == 48 and np.all(deg == 1)
    assert np.all(np.isfinite(H))
    ridx = {tuple(r): i for i, r in enumerate(R.tolist())}
    for i, r in enumerate(R.tolist()):
        j = ridx[tuple(-np.asarray(r, int))]
        assert np.max(np.abs(H[i] - H[j].conj().T)) < 1e-11
    rng = np.random.default_rng(9)
    dmat = 0.0
    for k in rng.random((20, 3)):
        H_read = np.einsum("r,rij->ij", np.exp(2j * np.pi * (R @ k)), H)
        Hp = peierls_fourier_components(model, drive, k, pmax=3)
        H_dir = np.array(Hp[0], complex)
        for p in range(1, 4):
            H_dir += (Hp[p] @ Hp[-p] - Hp[-p] @ Hp[p]) / (p * drive.hw)
        dmat = max(dmat, float(np.max(np.abs(H_read - H_dir))))
    assert dmat < REF["tolerances"]["export_readback_ev"]
    # PNG only, no wt.in
    assert list(out.glob("*.png"))
    assert not list(out.glob("*.pdf")) and not list(out.glob("*.svg"))
    assert not (out / "wt.in").exists()
