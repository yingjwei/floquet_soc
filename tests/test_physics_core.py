# -*- coding: utf-8 -*-
"""Physics-core regression tests (P0-2).

Covers the single-source drive parameters, Parseval Bessel-tail guard, the
unified Fourier convention, the shared van Vleck kernel (vv_order / legacy
order), graded high-frequency checking, and the symmetry checks of the
real-space Wannier representation (ndegen once, wsvec expansion, orbital
reordering, integer translations, periodicity, zero field, Hermiticity).
"""
from __future__ import annotations

import numpy as np
import pytest

from floquet_soc.core.wannier import WannierModel
from floquet_soc.drives.peierls import (Drive, DriveConfigError,
                                        TruncationWarning,
                                        _bessel_tail_weight,
                                        peierls_Hk, peierls_fourier_components,
                                        peierls_hr_components)
from floquet_soc.mnosp.van_vleck import van_vleck_hk
from floquet_soc.solvers.effective import (HighFrequencyNotValid,
                                          HighFrequencyWarning,
                                          effective_hamiltonian)
from floquet_soc.solvers.vv import (handle_high_frequency,
                                    high_frequency_check, resolve_vv_order)

A = 4.0


def _model(ndegen=None, tau=None):
    win = dict(num_wann=2, num_bands=2, spinors=False,
               lattice=np.eye(3) * A, mp_grid=np.array([2, 2, 1]),
               kpoints=np.zeros((1, 3)))
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    h0 = np.array([[0.15, 0.2 + 0.05j], [0.2 - 0.05j, -0.15]], complex)
    hx = np.array([[0.10, 0.18j], [-0.18j, -0.10]], complex)
    hy = np.array([[0.07, 0.12], [0.11, -0.07]], complex)
    H = np.array([h0, hx, hx.conj().T, hy, hy.conj().T], complex)
    deg = np.ones(len(R), int) if ndegen is None else np.asarray(ndegen, int)
    hr = dict(num_wann=2, nrpts=len(R), R=R, H=H, ndegen=deg)
    if tau is None:
        tau = np.array([[0.0, 0.0, 0.0], [0.5, 0.25, 0.0]])
    return WannierModel(win, hr, tau=tau)


def _drive(**kw):
    base = dict(hw=2.0, gamma=0.8, a_ref=A, polarization="circular", sign=1)
    base.update(kw)
    return Drive(**base)


class TestDriveSingleSource:
    def test_gamma_amplitude_q0_e_peak_relations(self):
        d = _drive(gamma=0.8)
        assert d.A0 == pytest.approx(0.8 / A)
        assert d.q0 == pytest.approx(abs(d.A0))
        assert d.gamma == pytest.approx(d.q0 * d.a_ref)
        assert d.e_peak == pytest.approx(10.0 * d.hw * d.q0)
        # amplitude route gives the same physical point
        d2 = Drive(hw=2.0, gamma=0.0, a_ref=A, amplitude=0.8 / A,
                   polarization="circular", sign=1)
        assert d2.gamma == pytest.approx(d.gamma)
        assert d2.q0 == pytest.approx(d.q0)
        assert d2.e_peak == pytest.approx(d.e_peak)

    def test_inconsistent_gamma_and_amplitude_rejected(self):
        with pytest.raises(DriveConfigError):
            Drive(hw=2.0, gamma=0.8, a_ref=A, amplitude=0.05,
                  polarization="linear")

    @pytest.mark.parametrize("kw", [
        dict(hw=0.0), dict(hw=-1.0), dict(hw=float("nan")),
        dict(gamma=-0.1), dict(gamma=float("inf")),
        dict(a_ref=0.0), dict(polarization="diagonal"),
        dict(polarization="circular", sign=0),
        dict(polarization="elliptical", ellipticity=-0.2),
        dict(e1=(1, 0, 0), e2=(2, 0, 0)),
        dict(phi=float("nan"), polarization="elliptical"),
    ])
    def test_invalid_parameters_rejected(self, kw):
        base = dict(hw=2.0, gamma=0.5, a_ref=A, polarization="linear")
        base.update(kw)
        with pytest.raises(DriveConfigError):
            Drive(**base)

    def test_negative_pmax_rejected(self):
        with pytest.raises(DriveConfigError):
            peierls_hr_components(_model(), _drive(), pmax=-1)


class TestBesselParseval:
    def test_tail_weight_matches_explicit_sum(self):
        from scipy.special import jv
        g = np.array([0.0, 0.7, 2.5, 6.0])
        pmax = 4
        got = _bessel_tail_weight(g, pmax)
        for gi, val in zip(g, got):
            used = jv(0, gi) ** 2 + 2.0 * sum(jv(n, gi) ** 2
                                              for n in range(1, pmax + 1))
            assert val == pytest.approx(max(0.0, 1.0 - used), abs=1e-13)

    def test_reported_residual_is_parseval_rms(self):
        model = _model()
        drive = _drive(gamma=0.9)
        hr = peierls_hr_components(model, drive, pmax=3)
        # recompute from gmax
        tail = float(np.sqrt(_bessel_tail_weight(np.array([hr["gmax"]]), 3)[0]))
        assert hr["truncation_residual"] == pytest.approx(tail, abs=1e-14)
        assert hr["truncation_tail_weight"] == pytest.approx(tail ** 2,
                                                              abs=1e-14)
        assert "truncation_tail_weight_actual" in hr
        # strong drive: Parseval tail large enough to warn
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            peierls_hr_components(model, _drive(gamma=20.0), pmax=2)
        assert any(issubclass(w.category, TruncationWarning) for w in caught)

    def test_tail_smaller_than_probe_bound(self):
        # pmax=3, g=0.6: exact tail should be below 1e-3 RMS
        tail = np.sqrt(_bessel_tail_weight(np.array([0.6]), 3)[0])
        assert tail < 1e-3


class TestFourierConventionAndHermiticity:
    def test_fourier_components_reconstruct_hkt(self):
        model = _model()
        drive = _drive()
        k = np.array([0.17, 0.23, 0.0])
        Hp = peierls_fourier_components(model, drive, k, pmax=12)
        for t in (0.0, 0.13, 0.77, 1.9):
            Hsum = sum(Hp[p] * np.exp(1j * p * drive.omega * t)
                       for p in Hp)
            Href = peierls_Hk(model, k, drive.A(np.array([t]))[0])
            assert np.max(np.abs(Hsum - Href)) < 1e-11

    def test_component_conjugate_symmetry(self):
        model = _model()
        drive = _drive()
        Hp = peierls_fourier_components(model, drive, np.array([0.1, 0.2, 0]),
                                        pmax=4)
        for p in range(1, 5):
            err = np.max(np.abs(Hp[p] - Hp[-p].conj().T))
            assert err < 1e-12, p

    def test_zero_field_is_static_hk(self):
        model = _model()
        drive0 = Drive(hw=2.0, gamma=0.0, a_ref=A, polarization="circular")
        k = np.array([0.31, 0.42, 0.0])
        Hp = peierls_fourier_components(model, drive0, k, pmax=4)
        for p in range(-4, 5):
            target = model.Hk(k) if p == 0 else np.zeros((2, 2), complex)
            assert np.max(np.abs(Hp[p] - target)) < 1e-13
        H0 = effective_hamiltonian(model, drive0, k, vv_order=0,
                                   check_validity=False)
        H1 = effective_hamiltonian(model, drive0, k, vv_order=1,
                                   check_validity=False)
        assert np.max(np.abs(H0 - model.Hk(k))) < 1e-13
        assert np.max(np.abs(H1 - model.Hk(k))) < 1e-13

    def test_k_periodicity_and_integer_translation(self):
        model = _model()
        drive = _drive()
        k = np.array([0.21, 0.33, 0.0])
        for G in (np.array([1.0, 0, 0]), np.array([0, -2.0, 0]),
                  np.array([1.0, 1.0, 0])):
            H1 = effective_hamiltonian(model, drive, k, check_validity=False)
            H2 = effective_hamiltonian(model, drive, k + G,
                                       check_validity=False)
            assert np.max(np.abs(H1 - H2)) < 1e-10


class TestVanVleckKernel:
    def test_vv_order_and_legacy_order_equivalence(self):
        model = _model()
        drive = _drive()
        k = np.array([0.2, 0.1, 0.0])
        h0 = effective_hamiltonian(model, drive, k, vv_order=0,
                                   check_validity=False)
        h1 = effective_hamiltonian(model, drive, k, vv_order=1,
                                   n_harm=4, check_validity=False)
        assert np.max(np.abs(h0 - effective_hamiltonian(
            model, drive, k, order=1, n_harm=4, check_validity=False))) < 1e-14
        assert np.max(np.abs(h1 - effective_hamiltonian(
            model, drive, k, order=2, n_harm=4, check_validity=False))) < 1e-14
        # the correction is non-zero for this model
        assert np.max(np.abs(h1 - h0)) > 1e-5

    def test_default_is_first_order_and_higher_orders_rejected(self):
        assert resolve_vv_order() == 1
        assert resolve_vv_order(order=1) == 0
        assert resolve_vv_order(order=2) == 1
        assert resolve_vv_order(vv_order=0) == 0
        with pytest.raises(ValueError):
            resolve_vv_order(order=2, vv_order=1)
        with pytest.raises(ValueError):
            resolve_vv_order(order=3)
        with pytest.raises(ValueError):
            resolve_vv_order(vv_order=2)

    def test_shared_kernel_matches_sambe_route(self):
        model = _model()
        drive = _drive()
        k = np.array([0.27, 0.19, 0.0])
        Heff = effective_hamiltonian(model, drive, k, vv_order=1, n_harm=4,
                                     pmax=4, check_validity=False)
        # exact Bessel phase analytic route with the same truncation nq=4
        Hvv = van_vleck_hk(model, drive, k, nq=4, analytic=True,
                           check_validity=False)
        assert np.max(np.abs(Heff - Hvv)) < 1e-12
        H0 = van_vleck_hk(model, drive, k, nq=4, analytic=True, vv_order=0,
                          check_validity=False)
        assert np.max(np.abs(H0 - effective_hamiltonian(
            model, drive, k, vv_order=0, n_harm=4, pmax=4,
            check_validity=False))) < 1e-12

    def test_high_frequency_check_grades(self):
        H0 = np.diag([0.0, 1.0, 2.0])
        z = np.zeros((3, 3))
        ok = high_frequency_check(H0, 0.01 * np.eye(3))
        assert ok["status"] == "PASS" and ok["level"] == "ok" and ok["valid"]
        weak_arr = np.zeros((3, 3)); weak_arr[0, 1] = 0.25
        weak = high_frequency_check(H0, weak_arr)
        assert weak["status"] == "WARN" and weak["level"] == "weak"
        assert weak["valid"]
        marg_arr = np.zeros((3, 3)); marg_arr[0, 1] = 1.0
        marg = high_frequency_check(H0, marg_arr)
        assert marg["status"] == "WARN" and marg["level"] == "marginal"
        assert not marg["valid"]
        big_arr = np.zeros((3, 3)); big_arr[0, 1] = 5.0
        big = high_frequency_check(H0, big_arr)
        assert big["status"] == "FAIL" and big["level"] == "invalid"
        # default warn policy: emits HighFrequencyWarning, does not raise
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            info = handle_high_frequency(H0, big_arr, "warn")
        assert info["level"] == "invalid"
        assert any(issubclass(w.category, HighFrequencyWarning)
                   for w in caught)
        with pytest.raises(HighFrequencyNotValid):
            handle_high_frequency(H0, big_arr, "raise")
        assert handle_high_frequency(H0, big_arr, False) is None

    def test_degenerate_subspace_and_higher_order_hw_grading(self):
        H0 = np.zeros((2, 2), complex)
        corr = np.diag([0.005, -0.005]).astype(complex)
        ok = high_frequency_check(H0, corr, hw=2.0)
        assert ok["status"] == "PASS" and ok["valid"] is True
        assert ok["near_degenerate"] is True
        assert ok["gap_criterion"] == "not_applicable"
        assert ok["ratio"] is None
        assert ok["ratio_hw"] == pytest.approx(0.0025)
        # near-degenerate splittings are excluded, separated levels are not
        H0m = np.diag([0.0, 5e-4, 1.0])
        sep = high_frequency_check(H0m, np.diag([0.05, 0.0, 0.0]), hw=2.0)
        assert sep["near_degenerate"] is True
        assert sep["gap_criterion"] == "checked"
        assert sep["spacing_scale"] == pytest.approx(1.0 - 5e-4, abs=1e-3)
        assert sep["status"] == "PASS"
        # higher-order 1/omega risk warnings are retained via corr/hw
        warn_hw = high_frequency_check(H0, np.diag([0.25, -0.25]), hw=2.0)
        assert warn_hw["status"] == "WARN"
        assert warn_hw["level"] == "weak" and warn_hw["valid"] is True
        marginal = high_frequency_check(H0, np.diag([1.5, -1.5]), hw=2.0)
        assert marginal["status"] == "WARN"
        assert marginal["level"] == "marginal" and marginal["valid"] is False
        invalid = high_frequency_check(H0, np.diag([5.0, -5.0]), hw=2.0)
        assert invalid["status"] == "FAIL" and invalid["valid"] is False
        # a genuinely separated tiny gap still warns/fails as before
        H0s = np.diag([0.0, 0.02, 2.0])
        bad_gap = high_frequency_check(H0s, np.diag([0.045, 0.0, 0.0]),
                                       hw=20.0)
        assert bad_gap["gap_criterion"] == "checked"
        assert bad_gap["ratio"] == pytest.approx(2.25)
        assert bad_gap["status"] == "FAIL"
        # warn mode still warns on genuine risk, raise mode still raises
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            handle_high_frequency(H0, np.diag([5.0, -5.0]), "warn", hw=2.0)
        assert any(issubclass(w.category, HighFrequencyWarning)
                   for w in caught)
        with pytest.raises(HighFrequencyNotValid):
            handle_high_frequency(H0, np.diag([5.0, -5.0]), "raise", hw=2.0)

    def test_degenerate_subspace_and_higher_order_hw_grading(self):
        H0 = np.zeros((2, 2), complex)
        corr = np.diag([0.005, -0.005]).astype(complex)
        ok = high_frequency_check(H0, corr, hw=2.0)
        assert ok["status"] == "PASS" and ok["valid"] is True
        assert ok["near_degenerate"] is True
        assert ok["gap_criterion"] == "not_applicable"
        assert ok["ratio"] is None
        assert ok["ratio_hw"] == pytest.approx(0.0025)
        # near-degenerate splittings are excluded, separated levels are not
        H0m = np.diag([0.0, 5e-4, 1.0])
        sep = high_frequency_check(H0m, np.diag([0.05, 0.0, 0.0]), hw=2.0)
        assert sep["near_degenerate"] is True
        assert sep["gap_criterion"] == "checked"
        assert sep["spacing_scale"] == pytest.approx(1.0 - 5e-4, abs=1e-3)
        assert sep["status"] == "PASS"
        # higher-order 1/omega risk warnings are retained via corr/hw
        warn_hw = high_frequency_check(H0, np.diag([0.25, -0.25]), hw=2.0)
        assert warn_hw["status"] == "WARN"
        assert warn_hw["level"] == "weak" and warn_hw["valid"] is True
        marginal = high_frequency_check(H0, np.diag([1.5, -1.5]), hw=2.0)
        assert marginal["status"] == "WARN"
        assert marginal["level"] == "marginal" and marginal["valid"] is False
        invalid = high_frequency_check(H0, np.diag([5.0, -5.0]), hw=2.0)
        assert invalid["status"] == "FAIL" and invalid["valid"] is False
        # a genuinely separated tiny gap still warns/fails as before
        H0s = np.diag([0.0, 0.02, 2.0])
        bad_gap = high_frequency_check(H0s, np.diag([0.045, 0.0, 0.0]),
                                       hw=20.0)
        assert bad_gap["gap_criterion"] == "checked"
        assert bad_gap["ratio"] == pytest.approx(2.25)
        assert bad_gap["status"] == "FAIL"
        # warn mode still warns on genuine risk, raise mode still raises
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            handle_high_frequency(H0, np.diag([5.0, -5.0]), "warn", hw=2.0)
        assert any(issubclass(w.category, HighFrequencyWarning)
                   for w in caught)
        with pytest.raises(HighFrequencyNotValid):
            handle_high_frequency(H0, np.diag([5.0, -5.0]), "raise", hw=2.0)


    def test_genuine_photon_resonance_still_fails_validity(self):
        from floquet_soc.solvers.validity import (build_validity_report,
                                                  photon_resonance_diagnostics)
        model = _model()
        drive = _drive(hw=1.5, gamma=0.5)
        k = np.zeros(3)
        res = photon_resonance_diagnostics(model, drive, k, n_occ=1,
                                           pmax=4)
        assert res["status"] == "STRONG_RESONANCE"
        assert res["n_strong_resonance_channels"] >= 1
        assert res["resonance_valid"] is False
        rep = build_validity_report(
            model=model, drive=drive, kpoints=[k], n_occ=1, pmax=4,
            bessel=dict(truncation_residual=0.0,
                        truncation_residual_actual=0.0),
            pmax_eigen_diff_ev=0.0, kgrid_gap_diff_ev=0.0,
            wannier_diff_ev=0.0)
        assert rep["components"]["photon_resonance"]["status"] == "FAIL"
        assert rep["physics_status"] == "NOT_VALIDATED"


class TestSymmetriesAndGauge:
    def test_orbital_reordering_leaves_spectrum_invariant(self):
        model = _model()
        drive = _drive()
        k = np.array([0.18, 0.29, 0.0])
        P = np.array([[0, 1], [1, 0]])
        win = dict(model.win)
        hr = dict(num_wann=2, nrpts=5, R=model.Rlist,
                  H=np.einsum("ij,rjk,kl->ril", P, model.HR, P.T),
                  ndegen=model.ndegen)
        tau = model.tau[::-1].copy()
        model2 = WannierModel(win, hr, tau=tau)
        H1 = effective_hamiltonian(model, drive, k, check_validity=False)
        H2 = effective_hamiltonian(model2, drive, k, check_validity=False)
        assert np.max(np.abs(np.sort(np.linalg.eigvalsh(H1))
                             - np.sort(np.linalg.eigvalsh(H2)))) < 1e-12
        # and the matrices are unitarily related: P H1 P = H2
        assert np.max(np.abs(P @ H1 @ P.T - H2)) < 1e-12

    def test_ndegen_applied_exactly_once(self):
        deg = np.array([1, 2, 2, 1, 1], int)
        folded = _model(ndegen=deg)
        # the same Hamiltonian with ndegen absorbed into H(R) (ndegen=1)
        win = dict(folded.win)
        hr = dict(num_wann=2, nrpts=len(deg), R=folded.Rlist,
                  H=folded.HR / deg[:, None, None],
                  ndegen=np.ones(len(deg), int))
        absorbed = WannierModel(win, hr, tau=folded.tau)
        k = np.array([0.14, 0.27, 0.0])
        d = _drive()
        assert np.max(np.abs(folded.Hk(k) - absorbed.Hk(k))) < 1e-13
        Hf = effective_hamiltonian(folded, d, k, check_validity=False)
        Ha = effective_hamiltonian(absorbed, d, k, check_validity=False)
        assert np.max(np.abs(Hf - Ha)) < 1e-11

    def test_translation_of_R_is_a_gauge_phase(self):
        # H(R + N) multiplies H(k) by the global phase exp(2 pi i k.N):
        # the spectrum is invariant.
        model = _model()
        k = np.array([0.22, 0.31, 0.0])
        N = np.array([1, -1, 0])
        e1 = np.linalg.eigvalsh(model.Hk(k))
        H2 = np.einsum("r,rij->ij",
                       np.exp(2j * np.pi * ((model.Rlist + N) @ k)),
                       model.HR / model.ndegen[:, None, None])
        # shifting the exponent by k.N multiplies H(k) by a global phase
        phase = np.exp(2j * np.pi * (N @ k))
        e2 = np.linalg.eigvalsh(H2 / phase)
        assert np.max(np.abs(e1 - e2)) < 1e-12
        assert np.max(np.abs(H2 - phase * model.Hk(k))) < 1e-12
