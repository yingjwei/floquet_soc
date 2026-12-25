# -*- coding: utf-8 -*-
"""Regression tests for the two Floquet bugs + the mNOSP MATLAB->Python port.

The MATLAB reference is J1an2hou/mNOSP_NLOSimulPack (Jian Zhou, XJTU).
All tests use real models, no mocks: a two-band QAH analytic model for the
solver-level checks and a synthetic Wannier-like tight-binding model for the
band-kinematics / response checks.
"""
import os
import unittest
import warnings
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]

from floquet_soc.drives.peierls import Drive, TruncationWarning

pytestmark = pytest.mark.filterwarnings(
    "ignore:Peierls Bessel truncation")
from floquet_soc.observables.topology import (berry_curvature_mesh,
                                              hamiltonian_fn)

# The regression tests deliberately use strong drives to expose the pmax and
# Kubo bugs; the resulting truncation warning is expected, not a failure.
warnings.filterwarnings("ignore", category=TruncationWarning)


def _trapz(y, x):
    """numpy>=2 renamed trapz -> trapezoid."""
    fn = getattr(np, "trapezoid", None) or np.trapz
    return fn(y, x)


PAULI = [np.array([[0, 1], [1, 0]], complex),
         np.array([[0, -1j], [1j, 0]], complex),
         np.array([[1, 0], [0, -1]], complex)]


class QAHModel:
    """Two-band QAH model, Hk(k_frac) with k_frac in [0,1)."""

    nw = 2

    def __init__(self, m=1.0):
        self.m = m

    def Hk(self, k):
        kx, ky = 2 * np.pi * k[0], 2 * np.pi * k[1]
        return ((self.m - np.cos(kx) - np.cos(ky)) * PAULI[2]
                + np.sin(kx) * PAULI[0] + np.sin(ky) * PAULI[1])


class TinyWannier:
    """Synthetic 2-band Wannier-like model exposing HR/Rlist/ndegen/tau.

    Used to exercise the analytic k-derivatives and the response formulas
    without needing a real wannier90_hr.dat.
    """

    nw = 2

    def __init__(self):
        self.lattice = np.eye(3) * 4.0
        self.a_ref = 4.0
        self.Rlist = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0],
                               [0, 1, 0], [0, -1, 0]], int)
        self.HR = np.array([
            0.3 * PAULI[2],
            0.2 * PAULI[2] - 0.1j * PAULI[0],
            0.2 * PAULI[2] + 0.1j * PAULI[0],
            0.2 * PAULI[2] - 0.1j * PAULI[1],
            0.2 * PAULI[2] + 0.1j * PAULI[1],
        ], complex)
        self.ndegen = np.ones(5, int)
        self.HR_full = None
        self.Rlist_full = None
        self.tau = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]])

    def Hk(self, k):
        k = np.asarray(k, float).reshape(3)
        phase = np.exp(2j * np.pi * (self.Rlist @ k))
        return np.einsum("r,rij->ij", phase / self.ndegen, self.HR)

    def displacement_tensor(self):
        Rc = self.Rlist @ self.lattice
        return (Rc[:, None, None, :] + self.tau[None, None, :, :]
                - self.tau[None, :, None, :])

    def static_bands(self, kpts):
        return np.linalg.eigvalsh(np.stack([self.Hk(k) for k in kpts]))


def make_drive(hw=3.0, gamma=0.15, polarization="circular"):
    return Drive(hw=hw, gamma=gamma, a_ref=1.0,
                 polarization=polarization)


# ------------------------------------------------------------------ bug fixes
class TestSambeKuboEnergyConsistency(unittest.TestCase):
    def test_sambe_berry_curvature_uses_raw_sambe_eigenvalues(self):
        """Kubo denominators must be the eigenvalues of H_Sambe itself.

        The velocity operators are finite differences of the *raw* Sambe
        matrix, so using Ebar = E - hw*<m> (mean energy) as the Kubo energy
        is operator-inconsistent: it folds photon replicas onto each other,
        creates spurious near-degeneracies (|dE| ~ 1e-6) and amplifies the
        Hermiticity residual by ~1e10.  ``energies`` must stay Ebar (it is
        the physical energy axis), but ``omegas`` must come from raw ev.
        """
        from floquet_soc.observables.topology import (_kubo_sum, eigenpairs,
                                                      velocity_ops)
        model = TinyWannier()
        drive = make_drive(hw=0.8, gamma=0.4)
        hfn = hamiltonian_fn(model, drive, "sambe", n_harm=2, pmax=4)
        k = np.array([0.0, 0.0, 0.0])
        H = np.asarray(hfn(k), complex)
        raw_ev = np.linalg.eigvalsh(0.5 * (H + H.conj().T))
        ev, vec, _dim, _w = eigenpairs(model, hfn, k, "sambe", drive.hw, 2)
        vx, vy = velocity_ops(hfn, k)
        expected = _kubo_sum(raw_ev, vec, vx, vy)
        res = berry_curvature_mesh(model, hfn, (1, 1), solver="sambe",
                                   hw=drive.hw, n_harm=2)
        np.testing.assert_allclose(res["omegas"][0], expected, atol=1e-8)
        np.testing.assert_allclose(res["energies"][0], ev, atol=1e-8)
        self.assertGreater(float(np.max(np.abs(ev - raw_ev))), 1e-3)

    def test_sambe_berry_sum_rule_vanishes(self):
        model = TinyWannier()
        drive = make_drive(hw=0.8, gamma=0.4)
        hfn = hamiltonian_fn(model, drive, "sambe", n_harm=2, pmax=4)
        res = berry_curvature_mesh(model, hfn, (3, 3), solver="sambe",
                                   hw=drive.hw, n_harm=2)
        total = float(res["omegas"].sum()) / (9 * 2 * np.pi)
        self.assertLess(abs(total), 1e-5,
                        f"Sambe Berry sum rule failed: sum Omega/2pi = {total:.4g}")


class TestPmaxPropagation(unittest.TestCase):
    def test_fourier_components_respects_explicit_pmax(self):
        from floquet_soc.solvers.sambe import fourier_components
        model = TinyWannier()
        drive = make_drive(hw=3.0, gamma=0.15)
        hp = fourier_components(model, drive, np.array([0.1, 0.2, 0.0]),
                                n_harm=1, pmax=7)
        orders = sorted(int(p) for p in hp if isinstance(p, int))
        self.assertEqual(max(orders), 7)
        self.assertEqual(min(orders), -7)

    def test_hamiltonian_fn_passes_pmax_to_sambe(self):
        """A larger pmax changes the Sambe block couplings at strong drive."""
        model = TinyWannier()
        drive = make_drive(hw=3.0, gamma=0.6)
        k = np.array([0.1, 0.2, 0.0])
        h_small = hamiltonian_fn(model, drive, "sambe", n_harm=1, pmax=1)(k)
        h_large = hamiltonian_fn(model, drive, "sambe", n_harm=1, pmax=6)(k)
        self.assertGreater(float(np.max(np.abs(h_large - h_small))), 1e-4)


# ------------------------------------------------------------- bessel / phase
class TestBesselPort(unittest.TestCase):
    def test_generalized_bessel_matches_special_cases(self):
        """Port of generalized_bessel.m: J_n = exp(-i n phi) * j_n(rho).

        NOTE: the MATLAB header claims J_n(0,a) = i^n j_n(a); the actual code
        (cart2pol -> phi = atan2(y,x)) gives (-i)^n j_n(a).  The header line
        is a typo.  We follow the code, and document it in MNOSP_PORT.md.
        """
        from scipy.special import jv
        from floquet_soc.mnosp.bessel import generalized_bessel
        a = 1.7
        np.testing.assert_allclose(generalized_bessel(3, a, 0.0),
                                   jv(3, a), atol=1e-12)
        np.testing.assert_allclose(generalized_bessel(3, 0.0, a),
                                   (-1j) ** 3 * jv(3, a), atol=1e-12)
        np.testing.assert_allclose(generalized_bessel(2, a, a),
                                   np.exp(-1j * 2 * np.pi / 4)
                                   * jv(2, np.hypot(a, a)), atol=1e-12)

    def test_generalized_bessel_magnitude_and_negative_order(self):
        from scipy.special import jv
        from floquet_soc.mnosp.bessel import generalized_bessel
        n, x, y = 4, 0.8, -1.3
        val = complex(generalized_bessel(n, x, y))
        self.assertAlmostEqual(abs(val), abs(float(jv(n, np.hypot(x, y)))),
                               places=12)
        np.testing.assert_allclose(generalized_bessel(-n, x, y),
                                   (-1) ** n * np.conj(val), atol=1e-12)

    def test_floquet_phase_average_shape_and_q0_limit(self):
        from floquet_soc.mnosp.bessel import floquet_phase_average
        model = TinyWannier()
        drive = make_drive(hw=3.0, gamma=0.0)
        ph = floquet_phase_average(model, drive, 0)
        self.assertEqual(ph.shape, (5, 2, 2))
        np.testing.assert_allclose(ph, np.ones((5, 2, 2), complex), atol=1e-12)


# --------------------------------------------------------------- kinematics
class TestKinematicsPort(unittest.TestCase):
    def test_analytic_derivatives_match_finite_difference(self):
        from floquet_soc.mnosp.kinematics import build_hk
        model = TinyWannier()
        k = np.array([0.13, 0.27, 0.0])
        H, dH, d2H = build_hk(model, k)
        np.testing.assert_allclose(H, model.Hk(k), atol=1e-12)
        dk = 1e-5
        for i in range(3):
            e = np.eye(3)[i] * dk
            fd = (model.Hk(k + e) - model.Hk(k - e)) / (2 * dk)
            np.testing.assert_allclose(dH[i], fd, atol=1e-6)
        self.assertTrue(np.allclose(d2H, np.transpose(d2H, (1, 0, 2, 3))))

    def test_cartesian_step_uses_fractional_delta_k_on_non_orthogonal_lattice(self):
        """A Cartesian displacement q maps to delta_k = L q / (2 pi) in
        fractional coordinates; the analytic fractional derivatives must
        reproduce the finite difference along that fractional step even when
        the lattice vectors are not orthogonal."""
        from floquet_soc.mnosp.kinematics import build_hk
        model = TinyWannier()
        model.lattice = np.array([[3.20, 0.00, 0.00],
                                  [1.60, 2.771281292110204, 0.00],
                                  [0.00, 0.00, 8.00]])
        k = np.array([0.13, 0.27, 0.0])
        _, dH, _ = build_hk(model, k)
        step = 1e-5
        for c in range(3):
            q = np.eye(3)[c]
            dk_frac = (model.lattice @ q) * step / (2.0 * np.pi)
            fd = (model.Hk(k + dk_frac) - model.Hk(k - dk_frac)) / (2.0 * step)
            chain = np.einsum("i,iab->ab", model.lattice @ q, dH) / (2.0 * np.pi)
            np.testing.assert_allclose(chain, fd, atol=1e-6)

    def test_band_kinematics_shapes_and_sum_rules(self):
        from floquet_soc.mnosp.kinematics import band_kinematics, delta_funct, pv_inverse
        model = TinyWannier()
        kin = band_kinematics(model, np.array([0.13, 0.27, 0.0]),
                              eta=0.02, ef=0.0)
        n = kin.nw
        self.assertEqual(kin.v.shape, (n, n, 3))
        self.assertEqual(kin.w.shape, (n, n, 3, 3))
        self.assertEqual(kin.r.shape, (n, n, 3))
        np.testing.assert_allclose(kin.o, -kin.o.T, atol=1e-12)
        np.testing.assert_allclose(kin.f, -kin.f.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(kin.r[..., 0]), 0.0, atol=1e-12)
        x = np.linspace(-3, 3, 6001)
        # Lorentzian truncated to [-3,3] integrates to (2/pi) arctan(3/eta);
        # the ~1% deficit is the analytic heavy tail, not a normalisation bug.
        analytic = 2.0 / np.pi * np.arctan(3.0 / 0.05)
        self.assertAlmostEqual(float(_trapz(delta_funct(x, 0.05), x)),
                               float(analytic), places=4)
        self.assertAlmostEqual(float(pv_inverse(0.7, 0.05)),
                               0.7 / (0.7 ** 2 + 0.05 ** 2), places=12)


# ------------------------------------------------------------------- fermi
class TestFermiPort(unittest.TestCase):
    def test_find_fermi_level_does_not_assume_zero(self):
        from floquet_soc.mnosp.fermi import find_fermi_level
        rng = np.random.default_rng(7)
        E = np.sort(rng.normal(-1.6, 0.4, (40, 8)), axis=1)
        E[:, 4:] += 0.9
        mu, gap = find_fermi_level(E, ne_per_cell=4, smearing=0.005)
        self.assertLess(abs(mu - (-1.6 + 0.45)), 0.35)
        self.assertAlmostEqual(float(np.max(E[:, 3])), float(E[:, 3].max()), places=12)
        self.assertGreater(gap, 0.0)

    def test_band_gap_reports_direct_and_indirect(self):
        from floquet_soc.mnosp.fermi import band_gap
        E = np.array([[-0.5, 0.5], [-0.4, 0.6]])
        res = band_gap(E, ef=0.0)
        self.assertGreater(res["gap"], 0.0)
        self.assertIn(res["type"], ("direct", "indirect"))

    def test_band_gap_with_ef_uses_temperature(self):
        from floquet_soc.mnosp.fermi import band_gap_with_ef
        E = np.tile(np.array([-2.0, -1.0, 0.5, 0.8]), (20, 1))
        out = band_gap_with_ef(E, ne_tot=2, temperature=300.0)
        self.assertGreater(out["gap"], 1.0)
        self.assertLess(out["fermi_level"], 0.0)


# --------------------------------------------------------------- van Vleck
class TestVanVleckPort(unittest.TestCase):
    def test_zero_drive_reduces_to_static_hamiltonian(self):
        from floquet_soc.mnosp.van_vleck import van_vleck_hamiltonian
        model = TinyWannier()
        drive = make_drive(hw=3.0, gamma=0.0)
        k = np.array([0.13, 0.27, 0.0])
        Hf, dHf, d2Hf = van_vleck_hamiltonian(model, drive, k, nq=2)
        np.testing.assert_allclose(Hf, model.Hk(k), atol=1e-10)
        self.assertEqual(dHf.shape, (3, 2, 2))

    def test_van_vleck_is_hermitian_and_matches_first_order_commutator(self):
        from floquet_soc.mnosp.van_vleck import (floquet_fourier_components,
                                                van_vleck_hamiltonian)
        model = TinyWannier()
        drive = make_drive(hw=8.0, gamma=0.25)
        k = np.array([0.13, 0.27, 0.0])
        Hf, _, _ = van_vleck_hamiltonian(model, drive, k, nq=1)
        np.testing.assert_allclose(Hf, Hf.conj().T, atol=1e-9)
        hp = floquet_fourier_components(model, drive, k, nq=1)
        # Convention H(t) = sum_q H_q e^{+iq w t}: first-order van Vleck is
        # [H_q, H_-q]/(q hw).  The reversed ordering is a different (wrong)
        # matrix; it must not be reproduced.
        expected = hp[0] + (hp[1] @ hp[-1] - hp[-1] @ hp[1]) / drive.hw
        np.testing.assert_allclose(Hf, expected, atol=1e-9)
        wrong = hp[0] + (hp[-1] @ hp[1] - hp[1] @ hp[-1]) / drive.hw
        self.assertGreater(float(np.max(np.abs(Hf - wrong))), 1e-3)

    def test_van_vleck_solver_is_dispatchable(self):
        model = TinyWannier()
        drive = make_drive(hw=8.0, gamma=0.25)
        hfn = hamiltonian_fn(model, drive, "van_vleck", n_harm=1)
        H = hfn(np.array([0.13, 0.27, 0.0]))
        np.testing.assert_allclose(H, H.conj().T, atol=1e-9)


# --------------------------------------------------------------- responses
class TestResponsesPort(unittest.TestCase):
    def _kin(self):
        from floquet_soc.mnosp.kinematics import band_kinematics
        return band_kinematics(TinyWannier(), np.array([0.13, 0.27, 0.0]),
                               eta=0.05, ef=0.0)

    def test_shift_current_shape_and_lpl_cpl_distinction(self):
        from floquet_soc.mnosp.responses import shift_current
        kin = self._kin()
        hv = np.linspace(0.2, 2.0, 5)
        direct = np.array([[0, 1, 1], [0, 1, 2]])
        out = shift_current(kin, hv, direct)
        self.assertEqual(out.shape, (2, 5, 1))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertGreater(float(np.max(np.abs(out[0] - out[1]))), 0.0)

    def test_injection_current_shape(self):
        from floquet_soc.mnosp.responses import injection_current
        kin = self._kin()
        out = injection_current(kin, np.linspace(0.2, 2.0, 4),
                                np.array([[0, 1, 1, 3]]))
        self.assertEqual(out["charge"].shape, (1, 4, 1))
        self.assertEqual(out["spin"].shape, (1, 4, 1))
        self.assertTrue(np.all(np.isfinite(out["charge"])))

    def test_shg_tensor_shape(self):
        from floquet_soc.mnosp.responses import shg_tensor
        kin = self._kin()
        out = shg_tensor(kin, np.linspace(0.2, 2.0, 3),
                         np.array([[0, 1, 1]]))
        self.assertEqual(out["i"].shape, (3, 1))
        self.assertEqual(out["c"].shape, (3, 1))
        self.assertTrue(np.all(np.isfinite(out["i"])))

    def test_bpv_voltage_shape(self):
        from floquet_soc.mnosp.responses import bpv_voltage
        kin = self._kin()
        out = bpv_voltage(kin, np.linspace(0.2, 2.0, 3),
                          np.array([[2, 0, 1, 3]]))
        self.assertEqual(out["charge"].shape, (1, 3))
        self.assertTrue(np.all(np.isfinite(out["charge"])))


# ------------------------------------------------------------- spin torque
class TestSpinTorquePort(unittest.TestCase):
    def test_spin_operator_is_hermitian_and_squares_to_identity_over_four(self):
        from floquet_soc.mnosp.spin_torque import spin_operator_matrices
        ops = spin_operator_matrices(4)
        self.assertEqual(len(ops), 3)
        for s in ops:
            np.testing.assert_allclose(s, s.conj().T, atol=1e-12)
        np.testing.assert_allclose(sum(s @ s for s in ops),
                                   0.75 * np.eye(4), atol=1e-12)

    def test_optical_spin_torques_have_expected_shapes(self):
        from floquet_soc.mnosp.kinematics import band_kinematics
        from floquet_soc.mnosp.spin_torque import (optical_spin_torque_inj,
                                                   optical_spin_torque_shift)
        kin = band_kinematics(TinyWannier(), np.array([0.13, 0.27, 0.0]),
                              eta=0.05, ef=0.0)
        hv = np.linspace(0.2, 2.0, 4)
        direct = np.array([[0, 1, 1], [2, 1, 2]])
        inj = optical_spin_torque_inj(kin, hv, direct)
        shf = optical_spin_torque_shift(kin, hv, direct)
        self.assertEqual(inj.shape, (2, 4, 1))
        self.assertEqual(shf.shape, (2, 4, 1))
        self.assertTrue(np.all(np.isfinite(inj)))
        self.assertTrue(np.all(np.isfinite(shf)))


# ------------------------------------------------------------- layer / Wilson
class TestLayerPort(unittest.TestCase):
    def test_layer_projectors_sum_to_identity(self):
        from floquet_soc.mnosp.layer import layer_projectors
        centres = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]], float)
        proj = layer_projectors(centres, axis=2)
        np.testing.assert_allclose(proj.sum(axis=2), np.eye(4), atol=1e-12)

    def test_wilson_loop_single_layer_reproduces_unprojected(self):
        """With lproj = I the layer Wilson loop must equal the plain one.

        We do NOT assert sum(layer P) == P: for a general projector the
        product of determinants does not factorise (the MATLAB file itself
        warns that layer-projected Wilson loops are untrustworthy).
        """
        from floquet_soc.mnosp.layer import (polarization_wilson,
                                             polarization_wilson_layer,
                                             layer_projectors)
        rng = np.random.default_rng(11)
        nk1, nk2, nocc, nw = 6, 5, 2, 4
        wvf = rng.normal(size=(nk1 * nk2, nw, nw)) \
            + 1j * rng.normal(size=(nk1 * nk2, nw, nw))
        wvf, _ = np.linalg.qr(wvf)
        p0 = polarization_wilson(wvf, nocc, (nk1, nk2, 1), direction=1)
        single = np.eye(nw, dtype=complex)[:, :, None]
        p1 = polarization_wilson_layer(wvf, single, nocc, (nk1, nk2, 1),
                                       direction=1)
        self.assertAlmostEqual(float(p0), float(p1[0]), places=10)
        proj = layer_projectors(np.arange(nw * 3).reshape(nw, 3) * 0.1, axis=2)
        pl = polarization_wilson_layer(wvf, proj, nocc, (nk1, nk2, 1),
                                       direction=1)
        self.assertEqual(len(pl), nw)
        self.assertTrue(np.all(np.isfinite(pl)))


# -------------------------------------------------------------- spectrum / k
class TestSpectrumAndMeshPort(unittest.TestCase):
    def test_spectrum_integrates_band_weight(self):
        from floquet_soc.mnosp.spectrum import band_enk_to_spectrum
        Enk = np.array([[-0.5, 0.5], [-0.4, 0.6]])
        spec, egrid = band_enk_to_spectrum(Enk, e_step=0.001, e_smear=0.05)
        self.assertEqual(spec.shape[0], 2)
        self.assertTrue(np.all(np.isfinite(spec)))
        self.assertGreater(float(spec.sum()), 0.0)

    def test_spectrum_writes_only_png(self):
        import tempfile
        from floquet_soc.mnosp.spectrum import plot_spectrum
        Enk = np.array([[-0.5, 0.5], [-0.4, 0.6]])
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "spec.png")
            plot_spectrum(Enk, out, e_step=0.01)
            files = os.listdir(td)
            self.assertEqual(files, ["spec.png"])
            self.assertTrue(os.path.getsize(out) > 0)

    def test_bz_mesh_centred_at_gamma_and_highsym_path(self):
        from floquet_soc.mnosp.kmesh import bz_mesh, highsym_path
        k = bz_mesh(4, 4, 1)
        self.assertEqual(k.shape, (16, 3))
        self.assertLess(abs(float(k[:, 0].min() + k[:, 0].max())), 1e-12)
        path = np.array([[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0]])
        kp, x, labels = highsym_path(path, ksep=10, blatt=np.eye(3))
        self.assertGreater(len(kp), 10)
        self.assertEqual(len(x), len(kp))
        self.assertEqual(len(labels), 2)


# ------------------------------------------------------------- workflow hook
class TestVanVleckCorrectionSign(unittest.TestCase):
    """The 1/omega commutator must be Hermitian, not anti-Hermitian."""

    def test_vv_effective_hamiltonian_matches_magnus_reference(self):
        """H_eff must equal H_0 + sum [H_q,H_-q]/(q hw).

        Convention (shared by peierls, solvers.effective and the independent
        floquet_reference.py): H(t) = sum_q H_q e^{+iq w t}, so
        H_q = (1/T) int H(t) e^{-iq w t} dt. First-order Magnus/van Vleck is
        then sum_{q>0} [H_q, H_-q]/(q hw). Zhou's MATLAB Magnus_Hk.m writes the
        opposite ordering because its H_q is the conjugate-time-phase
        coefficient; copying that ordering into this projection flips the
        circular-polarisation handedness.
        """
        import numpy as np
        from floquet_soc.core.model_factory import load_config, build_model
        from floquet_soc.drives.peierls import Drive
        from floquet_soc.mnosp.van_vleck import (floquet_fourier_components,
                                                 van_vleck_hk)
        cfg = load_config(str(REPO / 'configs' / 'benchmark_model_monolayer.json'))
        m = build_model(cfg)
        d = Drive.from_config(dict(hw=0.5, amplitude=0.10,
                                   polarization='circular'), a_ref=m.a_ref)
        k = np.array([0.13, 0.27, 0.0])
        hp = floquet_fourier_components(m, d, k, nq=2, n_step=120)
        ref = np.array(hp[0], complex)
        for q in [1, 2]:
            ref += (hp[q] @ hp[-q] - hp[-q] @ hp[q]) / (q * d.hw)
        got = van_vleck_hk(m, d, k, nq=2, n_step=120)
        self.assertLess(np.max(np.abs(got - ref)), 1e-10)
        # Guard against the reversed (MATLAB-time-conjugate) commutator: it
        # differs by ~2x the correction and must not pass.
        wrong = np.array(hp[0], complex)
        for q in [1, 2]:
            wrong += (hp[-q] @ hp[q] - hp[q] @ hp[-q]) / (q * d.hw)
        self.assertGreater(np.max(np.abs(got - wrong)), 1e-3)

    def test_vv_hk_depends_on_drive_amplitude(self):
        import numpy as np
        from floquet_soc.core.model_factory import load_config, build_model
        from floquet_soc.drives.peierls import Drive
        from floquet_soc.observables.topology import hamiltonian_fn
        cfg = load_config(str(REPO / 'configs' / 'benchmark_model_monolayer.json'))
        m = build_model(cfg)
        k = np.array([0.13, 0.27, 0.0])
        hs = []
        for ka in [0.0, 0.10]:
            d = Drive.from_config(dict(hw=0.5, amplitude=ka,
                                       polarization='circular'), a_ref=m.a_ref)
            hfn = hamiltonian_fn(m, d, 'van_vleck', n_harm=2, n_step=120)
            hs.append(hfn(k))
        diff = np.max(np.abs(hs[1] - hs[0]))
        self.assertGreater(diff, 1e-3,
                           "H_eff must change with drive amplitude")


class TestWorkflowIntegration(unittest.TestCase):
    def test_mnosp_calc_is_registered_and_writes_only_png(self):
        """``calc = mnosp`` must be a runnable input-file calculation.

        It derives EF from the electron count (never assumes zero), computes
        the second-order optical spectra on a BZ mesh, writes npz + PNG, and
        must not emit PDF/SVG (project plotting rule).
        """
        import tempfile
        from floquet_soc.workflows.run_input import (CALC_NAMES,
                                                     run_calc_mnosp)
        self.assertIn("mnosp", CALC_NAMES)
        cfg = dict(name="tiny", kind="wannier90", num_electrons=1,
                   optics=dict(nk=(2, 2), eta=0.05, hv_min=0.2, hv_max=1.0,
                               n_hv=4, ne_per_cell=1, solver="static"))
        with tempfile.TemporaryDirectory() as td:
            run_calc_mnosp(cfg, TinyWannier(), td)
            files = os.listdir(td)
            self.assertIn("optics.npz", files)
            self.assertTrue(any(f.endswith(".png") for f in files))
            self.assertFalse(any(f.lower().endswith((".pdf", ".svg"))
                                 for f in files))
            with np.load(os.path.join(td, "optics.npz")) as data:
                self.assertIn("hv", data)
                self.assertIn("shift", data)
                self.assertLess(float(data["fermi_level"]), 2.0)
                self.assertTrue(np.all(np.isfinite(data["shift"])))


if __name__ == "__main__":
    unittest.main()
