# -*- coding: utf-8 -*-
"""v0.4.9 frozen-core release regressions.

An external independent re-computation performed with the released 0.4.8
wheel (Linux) established for the exchange_rashba four-band magnetic model:

* M = +0.3 eV  ->  C = -2;  M = -0.3 eV  ->  C = +2;
* reversing magnetisation, light helicity and k *simultaneously* leaves the
  spectrum unchanged to about 1e-14 eV.

Those six magnetic cases (M = +-0.3, zero field, helicity +-1) are kept here
as a permanent algebraic regression.  No topology is computed in the main
program: Wilson-loop/edge-state calculations live only in the external
verification bundle, and no wt.in is generated here.
"""
from __future__ import annotations

import os
import shutil

import numpy as np

from floquet_soc.core.fingerprint import ALGORITHM_VERSION as FP_VERSION
from floquet_soc.core.model_factory import build_model
from floquet_soc.drives.peierls import Drive
from floquet_soc.solvers.effective import effective_hamiltonian
from floquet_soc.version import ALGORITHM_VERSION, __version__
from floquet_soc.workflows.v040 import load_v040_input

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.path.join(ROOT, "examples", "exchange_rashba")
MODEL_FILES = ("wannier90.win", "wannier90_hr.dat",
               "wannier90_centres.xyz", "floquet.in")

KPTS = np.array([
    [0.0, 0.0, 0.0],
    [0.13, 0.27, 0.0],
    [0.5, 0.5, 0.0],
    [0.317, -0.083, 0.0],
])


def _copy_case(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    for fn in MODEL_FILES:
        shutil.copy2(os.path.join(CASE, fn), tmp_path / fn)
    return tmp_path / "floquet.in"


def _flip_magnetisation(path):
    """Reverse the on-site exchange field M = +-0.3 eV in the R=0 block.

    This mirrors the external verification procedure: only the four diagonal
    M sigma_z terms of the zero R block change sign.  No symmetrisation, no
    occupation change and no parameter tuning is applied.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    assert int(lines[1]) == 4 and int(lines[2]) == 5
    count = 0
    for i in range(4, len(lines)):
        a = lines[i].split()
        if a[:3] == ["0"] * 3 and a[3] == a[4]:
            assert abs(float(a[5])) == 0.3
            a[5] = str(-float(a[5]))
            lines[i] = " ".join(a)
            count += 1
    assert count == 4
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _model(tmp_path, m_sign):
    inp = _copy_case(tmp_path)
    if m_sign < 0:
        _flip_magnetisation(tmp_path / "wannier90_hr.dat")
    cfg = load_v040_input(str(inp))
    return build_model(cfg)


def _drive(sign):
    return Drive.from_config({
        "hw": 20.0,
        "amplitude": 0.05 if sign else 0.0,
        "polarization": "circular",
        "sign": sign or 1,
    })


def _spectrum(model, sign, kpts, pmax=5):
    drv = _drive(sign)
    return np.array([
        np.linalg.eigvalsh(
            effective_hamiltonian(model, drv, k, pmax=pmax,
                                  n_harm=8, n_step=200,
                                  check_validity=False))
        for k in kpts])


def test_version_and_frozen_algorithm():
    assert __version__ == "0.4.9"
    assert ALGORITHM_VERSION == "vv1-peierls-ndegen-wsvec-0.4.7"
    assert FP_VERSION == "floquet_soc.effective_hr.sha256.v3"


def test_magnetic_six_cases_reversal_correspondence(tmp_path):
    """E_{M,s}(k) == E_{-M,-s}(-k) for all six (M, s) cases."""
    rng = np.random.default_rng(49)
    kpts = np.vstack([KPTS, np.c_[rng.random((16, 2)), np.zeros(16)]])
    models = {m: _model(tmp_path / ("M%+d" % m), m) for m in (1, -1)}
    worst = 0.0
    for m in (1, -1):
        for s in (1, -1, 0):
            a = _spectrum(models[m], s, kpts)
            b = _spectrum(models[-m], -s, -kpts)
            worst = max(worst, float(np.max(np.abs(a - b))))
    assert worst < 1e-8, worst


def test_magnetic_zero_field_recovers_static(tmp_path):
    """Zero-field van Vleck Hamiltonian equals the static H(k)."""
    for m in (1, -1):
        model = _model(tmp_path / ("static_M%+d" % m), m)
        drv = _drive(0)
        for k in KPTS:
            heff = effective_hamiltonian(model, drv, k, pmax=5,
                                         n_harm=8, n_step=200,
                                         check_validity=False)
            assert np.max(np.abs(heff - model.Hk(k))) < 1e-10


def test_magnetisation_reversal_is_not_trivial(tmp_path):
    """M and -M are genuinely different Hamiltonians (guards a vacuous test).

    The zero-field spectra are identical because the M sigma_z term only
    flips the spin sectors; the Chern number changes through the eigenvectors,
    which is why topology is *not* inferred from spectra and is computed only
    by the external verification bundle.
    """
    models = {m: _model(tmp_path / ("diff_M%+d" % m), m) for m in (1, -1)}
    h1 = models[1].Hk(KPTS[1])
    h2 = models[-1].Hk(KPTS[1])
    assert np.max(np.abs(h1 - h2)) > 0.1
