# -*- coding: utf-8 -*-
"""Public validation case B: graphene under a circularly polarized field.

The static model is built independently from the nearest-neighbour honeycomb
formula and compared with the shipped Wannier90 ``wannier90_hr.dat``.  The
high-frequency circular-drive gap is checked against the Oka-Aoki Dirac mass
``2 (v_F A0)^2 / (hbar omega)``, its handedness sign and quadratic field
scaling; the exported effective ``wannier90_hr.dat`` is read back with an
independent parser and compared with the direct k-space van Vleck operator.
See ``tests/cases/graphene/reference.json``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from floquet_soc.core.wannier import WannierModel, read_hr, write_hr
from floquet_soc.drives.peierls import Drive, peierls_fourier_components
from floquet_soc.solvers.effective import effective_hamiltonian
from floquet_soc.solvers.evolution import floquet_modes
from floquet_soc.solvers.sambe import compare_sambe_to_evolution
from floquet_soc.workflows.dressed_export import run_export

CASE = Path(__file__).resolve().parent / "cases" / "graphene"
REF = json.loads((CASE / "reference.json").read_text(encoding="utf-8"))
T = REF["model"]["t_ev"]
A_CC = REF["model"]["c_cc_ang"]
LAT = np.asarray(REF["model"]["lattice_vectors_ang"], float)
VF = REF["model"]["v_f_ev_ang"]
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.diag([1.0, -1.0]).astype(complex)


def _model() -> WannierModel:
    return WannierModel.from_files(
        str(CASE / "wannier90.win"), str(CASE / "wannier90_hr.dat"),
        str(CASE / "wannier90_centres.xyz"))


def _drive(hw=20.0, gamma=0.1, sign=1, polarization="circular") -> Drive:
    return Drive(hw=hw, gamma=gamma, a_ref=_model().a_ref,
                 polarization=polarization, sign=sign)


def _independent_H(k_cart: np.ndarray) -> np.ndarray:
    """Graphene two-band Bloch Hamiltonian from the independent formula."""
    delta = np.array([[0.0, A_CC, 0.0],
                      [-np.sqrt(3) / 2 * A_CC, -A_CC / 2, 0.0],
                      [np.sqrt(3) / 2 * A_CC, -A_CC / 2, 0.0]])
    f = np.sum(np.exp(1j * (delta @ np.asarray(k_cart, float))), axis=0)
    return -T * np.array([[0.0, f], [np.conj(f), 0.0]], complex)


def _frac_to_cart(k_frac: np.ndarray) -> np.ndarray:
    return 2.0 * np.pi * np.asarray(k_frac, float) @ np.linalg.inv(LAT).T


def test_static_model_matches_independent_honeycomb_formula():
    model = _model()
    assert model.nw == 2
    rng = np.random.default_rng(20261227)
    for kf in rng.uniform(-0.5, 0.5, size=(20, 3)):
        kc = _frac_to_cart(kf)
        e_model = np.linalg.eigvalsh(model.Hk(kf))
        e_ref = np.linalg.eigvalsh(_independent_H(kc))
        assert np.max(np.abs(e_model - e_ref)) < 1e-12
    # Dirac points are gapless; Dirac cone slope is 2 v_F
    for kf in REF["static"]["dirac_points_frac"]:
        e = np.linalg.eigvalsh(model.Hk(kf))
        assert e[1] - e[0] < 1e-12
    kg = np.array([0.0, 0.0, 0.0])
    assert np.linalg.eigvalsh(model.Hk(kg)) == pytest.approx(
        REF["static"]["gamma_point_energies_ev"], abs=1e-12)
    km = np.array([0.5, 0.0, 0.0])
    assert np.linalg.eigvalsh(model.Hk(km)) == pytest.approx(
        REF["static"]["m_point_energies_ev"], abs=1e-12)
    # slope near K along Cartesian x
    kfK = np.array(REF["static"]["dirac_points_frac"][0])
    dk = 1e-4
    q = np.array([dk, 0.0, 0.0])
    dkf = (q @ LAT.T) / (2.0 * np.pi)
    ep = np.linalg.eigvalsh(model.Hk(kfK + dkf))
    em = np.linalg.eigvalsh(model.Hk(kfK - dkf))
    slope = (ep[1] - ep[0]) / dk
    assert slope == pytest.approx(2.0 * VF, rel=2e-4)
    assert slope == pytest.approx(
        REF["static"]["dirac_slope_2vf_ev_ang"], rel=2e-4)


def test_fourier_harmonics_bessel_and_hermiticity():
    model = _model()
    drive = _drive()
    kfK = np.array(REF["static"]["dirac_points_frac"][0])
    Hp = peierls_fourier_components(model, drive, kfK, pmax=4)
    for p in range(1, 5):
        assert np.max(np.abs(Hp[p] - Hp[-p].conj().T)) < 1e-14
    # leading circular-light harmonic is off-diagonal with equal magnitude
    assert abs(Hp[1][0, 0]) < 1e-14 and abs(Hp[1][1, 1]) < 1e-14
    assert abs(Hp[1][0, 1]) > 1e-3
    assert np.max(np.abs(Hp[0] - Hp[0].conj().T)) < 1e-14


def test_circular_gap_matches_oka_aoki_formula_and_handedness():
    model = _model()
    kfK = np.array(REF["static"]["dirac_points_frac"][0])
    formula = REF["high_frequency"]["circular_gap_ev"]
    vv_gaps, ex_gaps = {}, {}
    for sign in (+1, -1):
        drive = _drive(sign=sign)
        Heff = effective_hamiltonian(model, drive, kfK, pmax=4,
                                     n_step=400, check_validity=False)
        ev, vec = np.linalg.eigh(Heff)
        vv_gap = float(ev[1] - ev[0])
        vv_gaps[sign] = vv_gap
        # mass term is diagonal and flips sign with handedness
        mass = float(np.real(Heff[0, 0] - Heff[1, 1]) / 2)
        assert mass == pytest.approx(sign * formula / 2, rel=2e-3)
        lower_sz = float(np.real(vec[:, 0].conj() @ SZ @ vec[:, 0]))
        assert np.sign(lower_sz) == -sign
        assert abs(abs(lower_sz) - 1.0) < 1e-10
        fm = floquet_modes(model, drive, kfK, n_step=300, m_sp=16,
                           pmax=4)
        eps = np.sort(np.real(fm["eps_u"]))
        ex_gap = float(eps[1] - eps[0])
        ex_gaps[sign] = ex_gap
        assert fm["unitarity_error"] < 1e-12
        # high-frequency van Vleck vs exact Floquet
        assert abs(ex_gap - vv_gap) < 2.0e-6
        # formula agrees to O((v_F A0 / hbar omega)^2)
        assert ex_gap == pytest.approx(formula, rel=2e-3)
        assert vv_gap == pytest.approx(formula, rel=2e-3)
    assert vv_gaps[+1] == pytest.approx(vv_gaps[-1], rel=1e-10)
    assert ex_gaps[+1] == pytest.approx(ex_gaps[-1], rel=1e-6)


def test_circular_gap_has_quadratic_field_scaling():
    model = _model()
    kfK = np.array(REF["static"]["dirac_points_frac"][0])
    gamma0 = REF["drive"]["gamma"]
    gaps = []
    for factor in (0.5, 1.0, 2.0):
        drive = _drive(gamma=gamma0 * factor)
        Heff = effective_hamiltonian(model, drive, kfK, pmax=4,
                                     n_step=400, check_validity=False)
        gaps.append(float(np.ptp(np.linalg.eigvalsh(Heff))))
    assert gaps[1] / gaps[0] == pytest.approx(4.0, rel=2e-2)
    assert gaps[2] / gaps[1] == pytest.approx(4.0, rel=2e-2)
    # exact evolution follows the same scaling at high frequency
    exact = []
    for factor in (0.5, 1.0):
        drive = _drive(gamma=gamma0 * factor)
        eps = np.sort(np.real(floquet_modes(
            model, drive, kfK, n_step=300, m_sp=16,
            pmax=4)["eps_u"]))
        exact.append(float(eps[1] - eps[0]))
    assert exact[1] / exact[0] == pytest.approx(4.0, rel=2e-2)


def test_linear_polarization_keeps_a_gapless_dirac_point():
    model = _model()
    kfK = np.array(REF["static"]["dirac_points_frac"][0])
    drive = _drive(polarization="linear")

    def gap_at_shift(qx):
        q = np.array([qx, 0.0, 0.0])
        kf = kfK + (q @ LAT.T) / (2.0 * np.pi)
        H = effective_hamiltonian(model, drive, kf, pmax=5, n_step=400,
                                  check_validity=False)
        ev = np.linalg.eigvalsh(H)
        return float(ev[1] - ev[0])

    # At the high-symmetry K point the field only shifts the Dirac point;
    # the minimum gap over k vanishes (unlike the circular-light mass gap).
    res = minimize_scalar(gap_at_shift,
                          bracket=(1e-4, 0.0003, 5e-4), method="brent",
                          options={"xtol": 1e-12})
    assert res.fun < REF["tolerances"]["linear_min_gap_ev"]
    shift_ref = REF["high_frequency"]["linear_polarization"][
        "shifted_dirac_point_qx_inv_ang"]
    assert abs(res.x - shift_ref) / shift_ref < 1e-3


def test_high_frequency_validity_at_dirac_point_not_misjudged():
    """The gapless Dirac point must not fail the 1/omega validity check.

    H_0(k=K) is degenerate (zero level spacing inside the target subspace);
    the van Vleck correction is what opens the gap there.  The validity
    diagnostics must treat the near-degenerate subspace separately from
    higher-order/gap risk, and the default check_validity="warn" path must
    not emit a bogus HighFrequencyWarning.
    """
    import warnings
    from floquet_soc.solvers.validity import build_validity_report
    from floquet_soc.solvers.vv import HighFrequencyWarning, high_frequency_check

    model = _model()
    drive = _drive()
    kfK = np.array(REF["static"]["dirac_points_frac"][0])
    Hp = peierls_fourier_components(model, drive, kfK, pmax=4)
    H0 = 0.5 * (Hp[0] + Hp[0].conj().T)
    corr = sum((Hp[p] @ Hp[-p] - Hp[-p] @ Hp[p]) / (p * drive.hw)
               for p in range(1, 5))
    assert np.ptp(np.linalg.eigvalsh(H0)) < 1e-12
    info = high_frequency_check(H0, corr, hw=drive.hw)
    assert info["near_degenerate"] is True
    assert info["gap_criterion"] == "not_applicable"
    assert info["ratio"] is None
    assert info["ratio_hw"] < 1e-3
    assert info["valid"] is True and info["status"] == "PASS"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Heff = effective_hamiltonian(model, drive, kfK, pmax=4, n_step=400)
    assert not [w for w in caught
                if issubclass(w.category, HighFrequencyWarning)]
    Heff_off = effective_hamiltonian(model, drive, kfK, pmax=4,
                                     n_step=400, check_validity=False)
    # validity diagnostics never alter the effective Hamiltonian
    assert np.max(np.abs(Heff - Heff_off)) == 0.0
    assert float(np.ptp(np.linalg.eigvalsh(Heff))) == pytest.approx(
        REF["high_frequency"]["circular_gap_ev"], rel=2e-3)

    rep = build_validity_report(
        model=model, drive=drive,
        kpoints=[kfK, np.zeros(3), np.array([0.5, 0.0, 0.0])],
        n_occ=1, pmax=4,
        bessel=dict(truncation_residual=0.0,
                    truncation_residual_actual=0.0),
        pmax_eigen_diff_ev=0.0, kgrid_gap_diff_ev=0.0,
        wannier_diff_ev=0.0)
    hf = rep["components"]["high_frequency_expansion"]
    assert hf["status"] == "PASS"
    assert hf["n_points_near_degenerate_subspace"] >= 1
    assert all(h["status"] == "PASS" for h in hf["details"])
    at_k = [h for h in hf["details"]
            if h["near_degenerate_subspace"]]
    assert at_k and at_k[0]["gap_criterion"] == "not_applicable"
    # the Dirac degeneracy is reported as a separate diagnostic, not as a
    # photon resonance; no genuine resonance channel is present
    pr = rep["components"]["photon_resonance"]
    assert pr["n_near_degenerate_pairs"] >= 1
    assert pr["n_strong_resonance_channels"] == 0
    assert pr["status"] == "PASS"
    assert rep["physics_status"] == "VALIDATED_NONRESONANT"


def test_high_frequency_validity_at_dirac_point_not_misjudged():
    """The gapless Dirac point must not fail the 1/omega validity check.

    H_0(k=K) is degenerate (zero level spacing inside the target subspace);
    the van Vleck correction is what opens the gap there.  The validity
    diagnostics must treat the near-degenerate subspace separately from
    higher-order/gap risk, and the default check_validity="warn" path must
    not emit a bogus HighFrequencyWarning.
    """
    import warnings
    from floquet_soc.solvers.validity import build_validity_report
    from floquet_soc.solvers.vv import HighFrequencyWarning, high_frequency_check

    model = _model()
    drive = _drive()
    kfK = np.array(REF["static"]["dirac_points_frac"][0])
    Hp = peierls_fourier_components(model, drive, kfK, pmax=4)
    H0 = 0.5 * (Hp[0] + Hp[0].conj().T)
    corr = sum((Hp[p] @ Hp[-p] - Hp[-p] @ Hp[p]) / (p * drive.hw)
               for p in range(1, 5))
    assert np.ptp(np.linalg.eigvalsh(H0)) < 1e-12
    info = high_frequency_check(H0, corr, hw=drive.hw)
    assert info["near_degenerate"] is True
    assert info["gap_criterion"] == "not_applicable"
    assert info["ratio"] is None
    assert info["ratio_hw"] < 1e-3
    assert info["valid"] is True and info["status"] == "PASS"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Heff = effective_hamiltonian(model, drive, kfK, pmax=4, n_step=400)
    assert not [w for w in caught
                if issubclass(w.category, HighFrequencyWarning)]
    Heff_off = effective_hamiltonian(model, drive, kfK, pmax=4,
                                     n_step=400, check_validity=False)
    # validity diagnostics never alter the effective Hamiltonian
    assert np.max(np.abs(Heff - Heff_off)) == 0.0
    assert float(np.ptp(np.linalg.eigvalsh(Heff))) == pytest.approx(
        REF["high_frequency"]["circular_gap_ev"], rel=2e-3)

    rep = build_validity_report(
        model=model, drive=drive,
        kpoints=[kfK, np.zeros(3), np.array([0.5, 0.0, 0.0])],
        n_occ=1, pmax=4,
        bessel=dict(truncation_residual=0.0,
                    truncation_residual_actual=0.0),
        pmax_eigen_diff_ev=0.0, kgrid_gap_diff_ev=0.0,
        wannier_diff_ev=0.0)
    hf = rep["components"]["high_frequency_expansion"]
    assert hf["status"] == "PASS"
    assert hf["n_points_near_degenerate_subspace"] >= 1
    assert all(h["status"] == "PASS" for h in hf["details"])
    at_k = [h for h in hf["details"]
            if h["near_degenerate_subspace"]]
    assert at_k and at_k[0]["gap_criterion"] == "not_applicable"
    # the Dirac degeneracy is reported as a separate diagnostic, not as a
    # photon resonance; no genuine resonance channel is present
    pr = rep["components"]["photon_resonance"]
    assert pr["n_near_degenerate_pairs"] >= 1
    assert pr["n_strong_resonance_channels"] == 0
    assert pr["status"] == "PASS"
    assert rep["physics_status"] == "VALIDATED_NONRESONANT"


def test_sambe_and_evolution_agree_for_graphene():
    model = _model()
    kfK = np.array(REF["static"]["dirac_points_frac"][0])
    drive = _drive()
    cmp = compare_sambe_to_evolution(
        model, drive, kfK, n_harm=2, n_step_sambe=300, n_step_evo=300,
        pmax=8, pmax_components=8, cluster_tol=1e-3, tol=1e-3)
    assert cmp["status"] == "MATCHED", cmp["reasons"]
    assert cmp["max_mismatch_ev"] < 1e-5
    assert cmp["sambe_total_m0_weight"] == pytest.approx(2.0, abs=1e-6)


def _independent_parse_hr(path):
    """Minimal standalone parser for the seven-column _hr.dat format."""
    raw = Path(path).read_bytes()
    assert b"\r" not in raw
    lines = [ln.strip() for ln in raw.decode().splitlines() if ln.strip()]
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


def test_expected_hr_readback_and_export_reproducibility(tmp_path):
    model = _model()
    drive = _drive()
    nw, nrpts, deg, R, H = _independent_parse_hr(
        CASE / "expected" / "wannier90_hr.dat")
    assert nw == model.nw
    assert np.all(deg == 1)
    # real-space Hermiticity
    ridx = {tuple(r): i for i, r in enumerate(R.tolist())}
    for i, r in enumerate(R.tolist()):
        j = ridx[tuple(-np.asarray(r, int))]
        assert np.max(np.abs(H[i] - H[j].conj().T)) < 1e-12
    rng = np.random.default_rng(7)
    kpts = rng.random((24, 3))
    dmat = dspec = 0.0
    for k in kpts:
        H_read = np.einsum(
            "r,rij->ij", np.exp(2j * np.pi * (R @ k)), H)
        H_dir = effective_hamiltonian(model, drive, k, pmax=4,
                                      n_step=400, check_validity=False)
        dmat = max(dmat, float(np.max(np.abs(H_read - H_dir))))
        dspec = max(dspec, float(np.max(np.abs(
            np.linalg.eigvalsh(H_read) - np.linalg.eigvalsh(H_dir)))))
    assert dmat < REF["tolerances"]["export_readback_ev"]
    assert dspec < REF["tolerances"]["export_readback_ev"]
    # zero field recovers the static Wannier Hamiltonian
    zero = np.einsum(
        "r,rij->ij", np.exp(2j * np.pi * (R @ kpts[0])), H)
    # The exported HR is the driven effective one; its zero-field first
    # component is checked through run_export's validation report below.

    # Reproduce the export through the public workflow and compare the file.
    cfg = {
        "name": "graphene", "kind": "wannier90", "root": str(CASE),
        "files": {"win": "wannier90.win", "hr": "wannier90_hr.dat",
                  "centres": "wannier90_centres.xyz"},
        "num_electrons": 1,
        "kpath": [["G", [0, 0, 0]], ["K", [1/3, -1/3, 0]],
                  ["M", [0.5, 0, 0]], ["G", [0, 0, 0]]],
        "nk_seg": 6,
        "drive": {"hw": 20.0, "gamma": 0.1, "polarization": "circular",
                  "sign": 1},
        "numerics": {"n_step": 120, "pmax": 4, "m_sp": 8},
    }
    cfg_path = tmp_path / "graphene.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    out = tmp_path / "export"
    res = run_export(str(cfg_path), str(out), run_id="graphene", pmax=4,
                     nk_seg=6, n_step=120, do_quasi=False, seed=3)
    assert res["status"] == "PASS"
    val = json.loads((out / "validation.json").read_text())
    assert val["status"] == "PASS"
    assert val["max_matrix_abs_diff_ev"] < 1e-10
    assert val["max_spectral_abs_diff_ev"] < 1e-10
    assert val["zero_field_regression_max_diff_ev"] < 1e-10
    assert val["effective_hr_ndegen_all_one"] is True
    assert val["exported_hr_file"] == "wannier90_hr.dat"
    new_text = (out / "wannier90_hr.dat").read_text()
    exp_text = (CASE / "expected" / "wannier90_hr.dat").read_text()
    assert new_text.splitlines()[0] == exp_text.splitlines()[0]
    assert len(new_text.splitlines()) == len(exp_text.splitlines())
    # Compare by value: the last-bit sign of zero can differ between BLAS
    # builds, which is irrelevant to the exported Hamiltonian.
    nw_new, nr_new, deg_new, R_new, H_new = _independent_parse_hr(
        out / "wannier90_hr.dat")
    nw_exp, nr_exp, deg_exp, R_exp, H_exp = _independent_parse_hr(
        CASE / "expected" / "wannier90_hr.dat")
    assert (nw_new, nr_new) == (nw_exp, nr_exp)
    assert np.array_equal(deg_new, deg_exp)
    assert np.array_equal(R_new, R_exp)
    assert np.max(np.abs(H_new - H_exp)) < 1e-12
    # PNG-only figures
    assert list(out.glob("*.png"))
    assert not list(out.glob("*.pdf")) and not list(out.glob("*.svg"))
    assert not (out / "wt.in").exists()
