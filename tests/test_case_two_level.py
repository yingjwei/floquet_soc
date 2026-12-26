# -*- coding: utf-8 -*-
"""Public validation case A: rotating-field two-level analytic model.

Independent references come from the closed-form rotating-frame solution and
from a bare NumPy/SciPy ``expm`` propagation (no package code); see
``tests/cases/two_level/reference.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from floquet_soc.benchmarks.two_level import RotatingTwoLevelModel
from floquet_soc.core.model_factory import build_model
from floquet_soc.core.input_file import load_input_file
from floquet_soc.drives.peierls import Drive, hkt, peierls_sample
from floquet_soc.solvers.effective import effective_hamiltonian
from floquet_soc.solvers.evolution import floquet_modes, hkt_components
from floquet_soc.solvers.sambe import compare_sambe_to_evolution

CASE = Path(__file__).resolve().parent / "cases" / "two_level"
REF = json.loads((CASE / "reference.json").read_text(encoding="utf-8"))
G = REF["model"]["g_ev"]
W = REF["model"]["hbar_omega_ev"]
DELTA = REF["analytic"]["delta_ev"]
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.diag([1.0, -1.0]).astype(complex)


def _drive(sign: int) -> Drive:
    return Drive(hw=W, gamma=1.0, a_ref=1.0, polarization="circular",
                 sign=sign)


def _model(sign: int = 1) -> RotatingTwoLevelModel:
    return RotatingTwoLevelModel(g=G, q0=1.0, sign=sign)


@pytest.mark.parametrize("sign", [1, -1])
def test_driven_hamiltonian_and_fourier_harmonics(sign):
    model = _model()
    drive = _drive(sign)
    k = np.zeros(3)
    # H(k,t) equals the analytic target at arbitrary times
    for t in np.linspace(0.0, drive.period, 7, endpoint=False):
        target = G * (np.cos(W * t) * SX + sign * np.sin(W * t) * SY)
        assert np.max(np.abs(hkt(model, drive, k, t) - target)) < 1e-15
    Hp = hkt_components(model, drive, k, pmax=4)
    key1 = ("fourier_H1_drive_sign_plus" if sign > 0
            else "fourier_H1_drive_sign_minus")
    keym = ("fourier_Hm1_drive_sign_plus" if sign > 0
            else "fourier_Hm1_drive_sign_minus")
    assert np.max(np.abs(Hp[1] - np.asarray(REF["analytic"][key1]))) < 1e-12
    assert np.max(np.abs(Hp[-1] - np.asarray(REF["analytic"][keym]))) < 1e-12
    # H_0 = 0 and all higher harmonics vanish for the linear model
    assert np.max(np.abs(Hp[0])) < 1e-12
    for p in (2, 3, 4, -2, -3, -4):
        assert np.max(np.abs(Hp[p])) < 1e-10
    # conjugate symmetry H_p^dag = H_{-p}
    for p in range(1, 5):
        assert np.max(np.abs(Hp[p] - Hp[-p].conj().T)) < 1e-12
    # reconstruct H(t) from the truncated Fourier series
    ts = np.linspace(0.0, drive.period, 9, endpoint=False)
    for t in ts:
        target = G * (np.cos(W * t) * SX + sign * np.sin(W * t) * SY)
        Hrec = peierls_sample(model, drive, k, float(t), Hp=Hp)
        assert np.max(np.abs(Hrec - target)) < 1e-12


def test_van_vleck_commutator_and_handedness():
    k = np.zeros(3)
    for sign in (+1, -1):
        model = _model()
        drive = _drive(sign)
        Hp = hkt_components(model, drive, k, pmax=4)
        vv_explicit = (Hp[1] @ Hp[-1] - Hp[-1] @ Hp[1]) / W
        key = ("van_vleck_H_drive_sign_plus_ev" if sign > 0
               else "van_vleck_H_drive_sign_minus_ev")
        expected = np.asarray(REF["analytic"][key], complex)
        assert np.max(np.abs(vv_explicit - expected)) < 1e-15
        Heff = effective_hamiltonian(model, drive, k, pmax=4,
                                     n_step=400, check_validity=False)
        assert np.max(np.abs(Heff - expected)) < 1e-14
        # first-order mass gap is 2 g^2 / hbar omega, not the exact one
        gap_vv = float(np.ptp(np.linalg.eigvalsh(Heff)))
        assert abs(gap_vv - REF["analytic"]["van_vleck_gap_ev"]) < 1e-14
        # the first-order effective Hamiltonian is diagonal in sigma_z:
        # its lower state has <sigma_z> = +-1 exactly
        ev, vec = np.linalg.eigh(Heff)
        lower = vec[:, 0]
        sz = float(np.real(lower.conj() @ SZ @ lower))
        assert abs(abs(sz) - 1.0) < 1e-12
        assert np.sign(sz) == sign
        # the exact Floquet state is slightly tilted by the counter-rotating
        # term: <sigma_z> = sign * W / sqrt(W^2 + 4 g^2)
        fm = floquet_modes(model, drive, k, n_step=800, m_sp=16, pmax=4)
        w, v = np.linalg.eig(fm["U"])
        eps_phase = -np.angle(w) * W / (2 * np.pi)
        j = int(np.argmin(np.abs(eps_phase - (-DELTA))))
        u = v[:, j] / np.linalg.norm(v[:, j])
        sz_exact = float(np.real(u.conj() @ SZ @ u))
        want = REF["analytic"][
            "lower_state_sz_drive_sign_plus" if sign > 0
            else "lower_state_sz_drive_sign_minus"]
        assert abs(sz_exact - want) < 1e-5
        # sign flip flips the mass term
    Hp = hkt_components(_model(), _drive(1), k, pmax=4)
    Hm = hkt_components(_model(), _drive(-1), k, pmax=4)
    assert np.max(np.abs(Hp[1] - Hm[-1])) < 1e-14


@pytest.mark.parametrize("sign", [1, -1])
def test_high_frequency_validity_for_rotating_two_level(sign):
    """The degenerate H_0=0 target subspace must pass the 1/omega check.

    First-order van Vleck gives the mass +-g^2/(hbar*omega); the zero
    splitting of the time-averaged Hamiltonian is the target subspace being
    split by the drive, not a high-frequency failure.
    """
    import warnings
    from floquet_soc.solvers.validity import build_validity_report
    from floquet_soc.solvers.vv import HighFrequencyWarning, high_frequency_check

    model = _model()
    drive = _drive(sign)
    k = np.zeros(3)
    Hp = hkt_components(model, drive, k, pmax=8)
    H0 = 0.5 * (Hp[0] + Hp[0].conj().T)
    corr = sum((Hp[p] @ Hp[-p] - Hp[-p] @ Hp[p]) / (p * W)
               for p in range(1, 9))
    assert np.ptp(np.linalg.eigvalsh(H0)) < 1e-12
    info = high_frequency_check(H0, corr, hw=W)
    assert info["near_degenerate"] is True
    assert info["gap_criterion"] == "not_applicable"
    assert info["status"] == "PASS" and info["valid"] is True
    assert info["ratio_hw"] == pytest.approx(
        REF["analytic"]["van_vleck_mass_ev"] / W, rel=1e-10)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Heff = effective_hamiltonian(model, drive, k, pmax=4, n_step=400)
    assert not [w for w in caught
                if issubclass(w.category, HighFrequencyWarning)]
    # the effective Hamiltonian itself is unchanged
    assert np.max(np.abs(Heff - np.asarray(
        REF["analytic"][
            "van_vleck_H_drive_sign_plus_ev" if sign > 0
            else "van_vleck_H_drive_sign_minus_ev"], complex))) < 1e-14

    rep = build_validity_report(
        model=model, drive=drive, kpoints=[k], n_occ=1, pmax=8,
        bessel=dict(truncation_residual=0.0,
                    truncation_residual_actual=0.0),
        pmax_eigen_diff_ev=0.0, kgrid_gap_diff_ev=0.0,
        wannier_diff_ev=0.0)
    comps = rep["components"]
    assert comps["high_frequency_expansion"]["status"] == "PASS"
    hf = comps["high_frequency_expansion"]["details"][0]
    assert hf["near_degenerate_subspace"] is True
    assert hf["gap_criterion"] == "not_applicable"
    assert comps["photon_resonance"]["status"] == "PASS"
    assert rep["physics_status"] == "VALIDATED_NONRESONANT"


@pytest.mark.parametrize("sign", [1, -1])
def test_high_frequency_validity_for_rotating_two_level(sign):
    """The degenerate H_0=0 target subspace must pass the 1/omega check.

    First-order van Vleck gives the mass +-g^2/(hbar*omega); the zero
    splitting of the time-averaged Hamiltonian is the target subspace being
    split by the drive, not a high-frequency failure.
    """
    import warnings
    from floquet_soc.solvers.validity import build_validity_report
    from floquet_soc.solvers.vv import HighFrequencyWarning, high_frequency_check

    model = _model()
    drive = _drive(sign)
    k = np.zeros(3)
    Hp = hkt_components(model, drive, k, pmax=8)
    H0 = 0.5 * (Hp[0] + Hp[0].conj().T)
    corr = sum((Hp[p] @ Hp[-p] - Hp[-p] @ Hp[p]) / (p * W)
               for p in range(1, 9))
    assert np.ptp(np.linalg.eigvalsh(H0)) < 1e-12
    info = high_frequency_check(H0, corr, hw=W)
    assert info["near_degenerate"] is True
    assert info["gap_criterion"] == "not_applicable"
    assert info["status"] == "PASS" and info["valid"] is True
    assert info["ratio_hw"] == pytest.approx(
        REF["analytic"]["van_vleck_mass_ev"] / W, rel=1e-10)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Heff = effective_hamiltonian(model, drive, k, pmax=4, n_step=400)
    assert not [w for w in caught
                if issubclass(w.category, HighFrequencyWarning)]
    # the effective Hamiltonian itself is unchanged
    assert np.max(np.abs(Heff - np.asarray(
        REF["analytic"][
            "van_vleck_H_drive_sign_plus_ev" if sign > 0
            else "van_vleck_H_drive_sign_minus_ev"], complex))) < 1e-14

    rep = build_validity_report(
        model=model, drive=drive, kpoints=[k], n_occ=1, pmax=8,
        bessel=dict(truncation_residual=0.0,
                    truncation_residual_actual=0.0),
        pmax_eigen_diff_ev=0.0, kgrid_gap_diff_ev=0.0,
        wannier_diff_ev=0.0)
    comps = rep["components"]
    assert comps["high_frequency_expansion"]["status"] == "PASS"
    hf = comps["high_frequency_expansion"]["details"][0]
    assert hf["near_degenerate_subspace"] is True
    assert hf["gap_criterion"] == "not_applicable"
    assert comps["photon_resonance"]["status"] == "PASS"
    assert rep["physics_status"] == "VALIDATED_NONRESONANT"


@pytest.mark.parametrize("sign", [1, -1])
def test_exact_evolution_and_sambe_against_analytic_quasienergy(sign):
    model = _model()
    drive = _drive(sign)
    k = np.zeros(3)
    fm = floquet_modes(model, drive, k, n_step=800, m_sp=16, pmax=4)
    eps = np.sort(np.asarray(fm["eps_u"], float))
    expected = np.asarray(REF["analytic"]["quasienergies_ev"])
    assert np.max(np.abs(eps - expected)) < 1e-7
    assert fm["herm_max"] < 1e-14
    assert fm["unitarity_error"] < 1e-12
    # Sambe cross-check with replica-aware matching
    cmp = compare_sambe_to_evolution(
        model, drive, k, n_harm=3, n_step_sambe=500, n_step_evo=500,
        pmax=8, pmax_components=8, cluster_tol=1e-3, tol=1e-3)
    assert cmp["status"] == "MATCHED", cmp["reasons"]
    assert cmp["validated"] is True
    assert cmp["max_mismatch_ev"] < 1e-5
    assert np.max(np.abs(np.asarray(cmp["sambe_modes_ev"]) - expected)) < 1e-9
    assert cmp["sambe_total_m0_weight"] == pytest.approx(2.0, abs=1e-6)
    # Sambe truncation convergence in n_harm (Fourier content is only p=+-1)
    errs = []
    for nh in (1, 2, 3):
        c = compare_sambe_to_evolution(
            model, drive, k, n_harm=nh, n_step_sambe=400, n_step_evo=400,
            pmax=8, pmax_components=8)
        assert c["status"] == "MATCHED"
        errs.append(c["max_mismatch_ev"])
    assert errs[0] >= errs[-1] - 1e-12


def test_time_step_convergence_is_second_order():
    model = _model()
    drive = _drive(1)
    k = np.zeros(3)
    expected = DELTA
    errors = []
    for n_step in (50, 100, 200):
        eps = np.sort(np.asarray(
            floquet_modes(model, drive, k, n_step=n_step, m_sp=12,
                          pmax=4)["eps_u"], float))
        assert abs(eps[1] + eps[0]) < 1e-12
        errors.append(abs(eps[1] - expected))
    # midpoint exponentialization is O(dt^2): halving dt cuts the error ~4x
    assert errors[0] > errors[1] > errors[2]
    assert 3.5 < errors[0] / errors[1] < 4.5
    assert 3.5 < errors[1] / errors[2] < 4.5


def test_independent_scipy_expm_reference():
    """Bare expm propagation reproduces the package evolution and reference."""
    n_step = 2048
    expected = np.asarray(REF["analytic"]["quasienergies_ev"])
    for sign in (+1, -1):
        model = _model()
        drive = _drive(sign)
        k = np.zeros(3)
        U = np.eye(2, dtype=complex)
        for t in drive.period * (np.arange(n_step) + 0.5) / n_step:
            H = G * (np.cos(W * t) * SX + sign * np.sin(W * t) * SY)
            U = expm(-1j * H * (drive.period / n_step)) @ U
        phase = -W * np.angle(np.linalg.eigvals(U)) / (2 * np.pi)
        # fold into [-W/2, W/2)
        q = (phase + W / 2) % W - W / 2
        q = np.sort(q)
        assert np.max(np.abs(q - expected)) < 5e-9
        fm = floquet_modes(model, drive, k, n_step=800, m_sp=16, pmax=4)
        eps = np.sort(np.asarray(fm["eps_u"], float))
        assert np.max(np.abs(eps - q)) < 1e-7


def test_case_input_file_builds_analytic_model(tmp_path):
    cfg = load_input_file(str(CASE / "floquet.in"))
    assert cfg["kind"] == "analytic"
    model = build_model(cfg)
    assert isinstance(model, RotatingTwoLevelModel)
    assert model.nw == 2
    assert model.g == pytest.approx(0.1)
    assert cfg["drive"]["hw"] == pytest.approx(2.0)
