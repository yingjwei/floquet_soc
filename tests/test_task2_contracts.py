# -*- coding: utf-8 -*-
"""Contract tests for the final-remediation fixes (TASK 2).

Covers: wsvec-expanded static_hr, full-content cache fingerprints, effective
HR cache key/solver/algorithm metadata, zero-field effective HR, and the
replica-aware Sambe comparison failure state.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from floquet_soc.benchmarks.two_level import RotatingTwoLevelModel
from floquet_soc.core.fingerprint import ALGORITHM_VERSION, model_content_key
from floquet_soc.core.wannier import WannierModel, write_hr
from floquet_soc.drives.peierls import Drive
from floquet_soc.solvers.sambe import compare_sambe_to_evolution
from floquet_soc.workflows import field_gaps as fg
from floquet_soc.workflows.field_gaps import (_model_key, effective_hr_cached,
                                              static_hr)

R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], int)
H = np.array([
    [[0.2, 0.1 + 0.05j], [0.1 - 0.05j, -0.2]],
    [[-0.1, 0.03 + 0.02j], [0.04 - 0.01j, 0.12]],
    [[-0.1, 0.04 + 0.01j], [0.03 - 0.02j, 0.12]],
], complex)
DEG = np.array([1, 2, 2], int)


def test_full_content_fingerprint_covers_all_arrays():
    base = dict(kind="wannier90", nw=2, Rlist=R.copy(), ndegen=DEG.copy(),
                HR=H.copy(), Rlist_full=None, HR_full=None,
                lattice=np.eye(3), tau=np.zeros((2, 3)))
    ref = _model_key(SimpleNamespace(**base))
    assert len(ref) == 64
    assert model_content_key(SimpleNamespace(**base)) == ref
    # the fingerprint is recomputed from the current arrays on every call
    # (no stale model-instance memoisation after in-place edits)
    obj = SimpleNamespace(**base)
    k1 = _model_key(obj)
    assert len(k1) == 64
    assert not hasattr(obj, "_floquet_content_fingerprint")
    obj.HR[0, 0, 0] += 1e-12
    k2 = _model_key(obj)
    assert k2 != k1, "in-place HR edit must invalidate the fingerprint"
    obj.tau[0, 0] += 0.25
    k3 = _model_key(obj)
    assert k3 != k2, "in-place Wannier-centre edit must invalidate it"
    obj.Rlist[1, 0] += 1
    assert _model_key(obj) != k3

    variants = []
    for name, change in (
            ("HR", dict(HR=H * (1 + 1e-12))),
            ("Rlist", dict(Rlist=R + np.array([[0, 0, 0], [1, 0, 0],
                                               [-1, 0, 1]]))),
            ("ndegen", dict(ndegen=np.array([1, 1, 2]))),
            ("lattice", dict(lattice=np.eye(3) * 1.001)),
            ("tau", dict(tau=np.array([[0, 0, 0], [0.1, 0, 0]]))),
            ("nw", dict(nw=3)),
            ("expanded", dict(Rlist_full=R.copy(), HR_full=H.copy() / 2)),
    ):
        d = dict(base)
        d.update(change)
        variants.append((name, _model_key(SimpleNamespace(**d))))
    seen = {ref}
    for name, key in variants:
        assert key not in seen, f"{name} change did not change the fingerprint"
        seen.add(key)
    # expanded arrays themselves are hashed
    d = dict(base, Rlist_full=R.copy(), HR_full=H.copy())
    k_a = _model_key(SimpleNamespace(**d))
    d2 = dict(d, HR_full=H.copy() * 1.0000001)
    k_b = _model_key(SimpleNamespace(**d2))
    assert k_a != k_b
    # missing optional attributes (old lightweight test stubs) still work
    stub = SimpleNamespace(Rlist=R, HR=H, ndegen=DEG, lattice=np.eye(3),
                           nw=2)
    assert len(_model_key(stub)) == 64


def _toy_model(tmp_path) -> WannierModel:
    a = 10.0
    hr = tmp_path / "toy_hr.dat"
    write_hr(str(hr), 2, R, DEG, H, decimals=15)
    win = tmp_path / "toy.win"
    win.write_text(
        "num_wann = 2\nnum_bands = 2\nspinors = .true.\n"
        "begin unit_cell_cart\nAngstrom\n"
        f"{a} 0 0\n0 {a} 0\n0 0 {a}\nend unit_cell_cart\n"
        "begin kpoints\n0 0 0\nend kpoints\n", encoding="utf-8")
    cen = tmp_path / "toy_centres.xyz"
    cen.write_text("2\ncentres\nX 0.0 0.0 0.0\nX 1.0 0.5 0.0\n",
                   encoding="utf-8")
    return WannierModel.from_files(str(win), str(hr), str(cen))


def test_static_hr_folded_and_wsvec_expanded_match_model_Hk(tmp_path):
    model = _toy_model(tmp_path)
    rng = np.random.default_rng(3)
    kpts = rng.uniform(-0.5, 0.5, size=(25, 3))
    # folded representation: H/ndegen must Fourier-sum to model.Hk
    R_f, H_f = static_hr(model)
    assert np.allclose(H_f, H / DEG[:, None, None])
    for k in kpts:
        Hk = np.einsum("r,rij->ij", np.exp(2j * np.pi * (R_f @ k)), H_f)
        assert np.max(np.abs(Hk - model.Hk(k))) < 1e-12
    # wsvec-expanded representation: weights are already folded into HR_full;
    # static_hr must not divide by ndegen again
    R_full = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0],
                       [2, 0, 0], [-2, 0, 0]], int)
    H_full = np.zeros((5, 2, 2), complex)
    H_full[0] = H[0] / 2
    H_full[1] = H[1] / 2
    H_full[2] = H[1].conj().T / 2
    C = 0.07 * H[0]
    H_full[3] = C
    H_full[4] = C.conj().T
    model.Rlist_full = R_full
    model.HR_full = H_full
    R_s, H_s = static_hr(model)
    assert np.array_equal(R_s, R_full)
    assert np.array_equal(H_s, H_full)
    for k in kpts:
        Hk = np.einsum("r,rij->ij", np.exp(2j * np.pi * (R_s @ k)), H_s)
        assert np.max(np.abs(Hk - model.Hk(k))) < 1e-12
        e_s = np.linalg.eigvalsh(Hk)
        e_m = np.linalg.eigvalsh(model.Hk(k))
        assert np.max(np.abs(e_s - e_m)) < 1e-12


def test_effective_hr_cache_content_key_and_zero_field(tmp_path):
    model = _toy_model(tmp_path)
    drive = Drive.from_config({"hw": 2.0, "gamma": 0.4,
                               "polarization": "circular", "sign": 1},
                              a_ref=model.a_ref)
    cache = tmp_path / "cache"
    e1 = effective_hr_cached(model, drive, 3, cache_dir=str(cache))
    assert e1["cached"] is False
    assert e1["meta"]["algorithm"] == ALGORITHM_VERSION
    assert e1["meta"]["model_fingerprint"] == _model_key(model)
    assert e1["key"]["solver"] == "first-order-van-vleck-real-space"
    assert e1["key"]["algorithm"] == ALGORITHM_VERSION
    assert e1["key"]["model"] == _model_key(model)
    # a fresh model instance with identical content hits the disk cache
    model2 = _toy_model(tmp_path)
    e2 = effective_hr_cached(model2, drive, 3, cache_dir=str(cache))
    assert e2["cached"] is True
    assert e2["key"] == e1["key"]
    assert np.max(np.abs(e1["H"] - e2["H"])) < 1e-14
    # a tiny content change in the wsvec-expanded HR misses the cache
    model3 = _toy_model(tmp_path)
    model3.Rlist_full = np.array([[0, 0, 0]], int)
    model3.HR_full = np.array([[[0.0, 0.05], [0.05, 0.0]]], complex)
    e3 = effective_hr_cached(model3, drive, 3, cache_dir=str(cache))
    assert e3["cached"] is False
    assert e3["key"]["model"] != e1["key"]["model"]
    assert e3["meta"]["model_fingerprint"] != e1["meta"]["model_fingerprint"]
    # in-place edits on the same model instance must miss the old cache too
    # (fingerprint is not memoised: no stale key for modified HR or centres)
    model4 = _toy_model(tmp_path)
    ea = effective_hr_cached(model4, drive, 3, cache_dir=str(cache))
    model4.HR[0, 0, 0] += 1e-6
    eb = effective_hr_cached(model4, drive, 3, cache_dir=str(cache))
    assert eb["cached"] is False
    assert eb["key"]["model"] != ea["key"]["model"]
    model4.tau[0, 0] += 0.1
    ec = effective_hr_cached(model4, drive, 3, cache_dir=str(cache))
    assert ec["cached"] is False
    assert ec["key"]["model"] != eb["key"]["model"]
    # zero-field effective HR is the static Wannier HR
    drive0 = Drive.from_config({"hw": 2.0, "gamma": 0.0,
                                "polarization": "circular", "sign": 1},
                               a_ref=model.a_ref)
    e0 = effective_hr_cached(model, drive0, 3)
    for k in np.random.default_rng(4).uniform(-0.5, 0.5, size=(12, 3)):
        Hk = np.einsum("r,rij->ij", np.exp(2j * np.pi * (e0["R"] @ k)),
                       e0["H"])
        assert np.max(np.abs(Hk - model.Hk(k))) < 1e-13


def test_sambe_comparison_reports_truncation_as_ambiguous():
    model = RotatingTwoLevelModel(g=0.1, q0=1.0)
    drive = Drive(hw=2.0, gamma=1.0, a_ref=1.0, polarization="circular",
                  sign=1)
    good = compare_sambe_to_evolution(
        model, drive, np.zeros(3), n_harm=2, n_step_sambe=300,
        n_step_evo=300, pmax=8, pmax_components=8)
    assert good["status"] == "MATCHED"
    assert good["validated"] is True
    bad = compare_sambe_to_evolution(
        model, drive, np.zeros(3), n_harm=3, n_step_sambe=300,
        n_step_evo=300, pmax=8, pmax_components=3)
    assert bad["status"] == "AMBIGUOUS_MODES"
    assert bad["validated"] is False
    assert any("truncation" in r for r in bad["reasons"])
    # an unconverged evolution time step must be flagged, not certified OK
    loose = compare_sambe_to_evolution(
        model, drive, np.zeros(3), n_harm=2, n_step_sambe=300,
        n_step_evo=4, pmax=8, pmax_components=8, tol=1e-3)
    assert loose["status"] in ("MISMATCH", "AMBIGUOUS_MODES")
    assert loose["validated"] is False
