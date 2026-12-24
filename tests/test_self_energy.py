# -*- coding: utf-8 -*-
"""Tests for the recursive Floquet self-energy port (PRB 109,125101 route)."""
import warnings

import numpy as np
import pytest

from floquet_soc.drives.peierls import Drive
from floquet_soc.mnosp.self_energy import (cached_recursive_self_energy,
                                           recursive_self_energy_hamiltonian)
from floquet_soc.observables.topology import hamiltonian_fn

warnings.filterwarnings("ignore")


PAULI = [np.array([[0, 1], [1, 0]], complex),
         np.array([[0, -1j], [1j, 0]], complex),
         np.array([[1, 0], [0, -1]], complex)]


class QAHModel:
    """Synthetic two-band Wannier-like model (same as test_mnosp_port)."""
    nw = 2

    def __init__(self, m=0.3):
        self.lattice = np.eye(3) * 4.0
        self.a_ref = 4.0
        self.Rlist = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0],
                               [0, 1, 0], [0, -1, 0]], int)
        self.HR = np.array([
            m * PAULI[2],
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


def test_recursive_self_energy_returns_hermitian_matrix():
    model = QAHModel()
    drive = Drive(hw=1.5, gamma=0.2, a_ref=1.0, polarization="circular")
    hk = recursive_self_energy_hamiltonian(model, drive, [0.1, 0.2, 0.0],
                                           n_step=60, nsc=50)
    assert hk.shape == (2, 2)
    assert np.max(np.abs(hk - hk.conj().T)) < 1e-12
    assert np.all(np.isfinite(hk))


def test_cached_matches_uncached():
    model = QAHModel()
    drive = Drive(hw=1.5, gamma=0.2, a_ref=1.0, polarization="circular")
    k = [0.13, 0.27, 0.0]
    h1 = recursive_self_energy_hamiltonian(model, drive, k, n_step=60, nsc=50)
    h2 = cached_recursive_self_energy(model, drive, n_step=60, nsc=50)(k)
    np.testing.assert_allclose(h1, h2, atol=1e-10)


def test_zero_drive_recovers_static_hamiltonian():
    model = QAHModel()
    drive = Drive(hw=1.5, gamma=0.0, a_ref=1.0, polarization="circular")
    k = [0.13, 0.27, 0.0]
    h = recursive_self_energy_hamiltonian(model, drive, k, n_step=60, nsc=50)
    np.testing.assert_allclose(h, model.Hk(k), atol=1e-8)


def test_hamiltonian_fn_registers_self_energy():
    model = QAHModel()
    drive = Drive(hw=1.5, gamma=0.2, a_ref=1.0, polarization="circular")
    Hfn = hamiltonian_fn(model, drive, "self_energy", n_step=60,
                         eta=0.05, nsc=50)
    H = np.asarray(Hfn([0.1, 0.2, 0.0]))
    assert H.shape == (2, 2)
    assert np.max(np.abs(H - H.conj().T)) < 1e-12


def test_info_reports_convergence():
    model = QAHModel()
    drive = Drive(hw=1.5, gamma=0.2, a_ref=1.0, polarization="circular")
    hk = cached_recursive_self_energy(model, drive, n_step=60, nsc=500,
                                      eta=0.05, return_info=True)
    H, info = hk([0.1, 0.2, 0.0], _info=True)
    assert info["converged"] is True
    assert info["n_iter"] < 200
    assert info["dE"] < 1e-6
    assert "gap" in info


class TestSchurComplementEquivalence:
    """Self-energy loop vs explicit block-elimination (Schur) equations.

    For the photon sectors m = 0, +-1 with F_mn = H_{m-n} + m hw delta,
    eliminating m = +-1 from the m=0 space at a resolvent energy E gives the
    nested Schur complement

        Sigma = H1 (E - hw - H0 - S1)^-1 H_-1
              + H_-1 (E + hw - H0 - S_-1)^-1 H1,
        S1 = H_-1 (E - H0 - Sigma)^-1 H1,
        S_-1 = H1 (E - H0 - Sigma)^-1 H_-1.

    ``self_energy_basis``/``self_energy_fixed`` iterate exactly this map.
    Tests: (i) one sweep equals a brute-force nested resolvent built from
    peierls_fourier_components; (ii) the converged Sigma satisfies the
    Schur equation to the iteration tolerance.
    """

    def _components_eigbasis(self, model, drive, k):
        from floquet_soc.drives.peierls import peierls_fourier_components
        hp = peierls_fourier_components(model, drive, k, pmax=1)
        H0 = hp[0]
        E0, U = np.linalg.eigh(0.5 * (H0 + H0.conj().T))
        h0b = np.diag(E0).astype(complex)
        hpb = U.conj().T @ hp[1] @ U
        hmb = U.conj().T @ hp[-1] @ U
        return U, h0b, hpb, hmb

    def test_first_sweep_equals_explicit_nested_resolvent(self):
        from floquet_soc.mnosp.self_energy_basis import (
            recursive_self_energy_basis)
        from floquet_soc.mnosp.self_energy_fixed import (
            cached_self_energy_fixed)
        model = QAHModel()
        drive = Drive(hw=1.5, gamma=0.35, a_ref=1.0,
                      polarization="circular", sign=-1)
        k = np.array([0.17, -0.23, 0.0])
        eta = 0.03
        U, h0b, hpb, hmb = self._components_eigbasis(model, drive, k)
        eye = np.eye(h0b.shape[0], dtype=complex)
        inv0 = np.linalg.inv(h0b + 1j * eta * eye - h0b)
        s1 = hmb @ inv0 @ hpb
        sm1 = hpb @ inv0 @ hmb
        S1 = (hpb @ np.linalg.inv(h0b + 1j * eta * eye - drive.hw * eye
                                  - h0b - s1) @ hmb
              + hmb @ np.linalg.inv(h0b + 1j * eta * eye + drive.hw * eye
                                    - h0b - sm1) @ hpb)
        S1 = 0.5 * (S1 + S1.conj().T)
        expected = U @ (h0b + S1) @ U.conj().T
        h_basis = recursive_self_energy_basis(model, drive, k, eta=eta,
                                              nsc=1, n_step=200)
        h_fixed = cached_self_energy_fixed(model, drive, eta=eta, nsc=1,
                                           damping=1.0, n_step=200)(k)
        np.testing.assert_allclose(h_basis, expected, atol=1e-8)
        np.testing.assert_allclose(h_fixed, expected, atol=1e-8)

    def test_converged_sigma_satisfies_schur_equation(self):
        from floquet_soc.mnosp.self_energy_fixed import (
            cached_self_energy_fixed)
        model = QAHModel()
        drive = Drive(hw=1.5, gamma=0.35, a_ref=1.0,
                      polarization="circular", sign=-1)
        k = np.array([0.17, -0.23, 0.0])
        eta = 0.03
        tok = 1e-9
        H, info = cached_self_energy_fixed(
            model, drive, eta=eta, nsc=400, thres=tok, damping=1.0,
            n_step=200, return_info=True)(k, _info=True)
        assert info["converged"] is True
        U, h0b, hpb, hmb = self._components_eigbasis(model, drive, k)
        eye = np.eye(h0b.shape[0], dtype=complex)
        sigma = U.conj().T @ H @ U - h0b
        inv0 = np.linalg.inv(h0b + 1j * eta * eye - h0b - sigma)
        s1 = hmb @ inv0 @ hpb
        sm1 = hpb @ inv0 @ hmb
        rhs = (hpb @ np.linalg.inv(h0b + 1j * eta * eye - drive.hw * eye
                                   - h0b - s1) @ hmb
               + hmb @ np.linalg.inv(h0b + 1j * eta * eye + drive.hw * eye
                                     - h0b - sm1) @ hpb)
        # the truncated 3-sector nested expression is not manifestly Hermitian;
        # self_energy_fixed converges to its Hermitian part (see module code)
        rhs = 0.5 * (rhs + rhs.conj().T)
        np.testing.assert_allclose(sigma, rhs, atol=1e-6)

    def test_basis_and_fixed_components_are_hermitian(self):
        from floquet_soc.mnosp.self_energy_basis import (
            cached_self_energy_basis)
        from floquet_soc.mnosp.self_energy_fixed import (
            cached_self_energy_fixed)
        model = QAHModel()
        drive = Drive(hw=1.5, gamma=0.35, a_ref=1.0,
                      polarization="circular", sign=-1)
        k = np.array([0.17, -0.23, 0.0])
        hb = cached_self_energy_basis(model, drive, eta=0.03, nsc=5,
                                      n_step=100)(k)
        hf = cached_self_energy_fixed(model, drive, eta=0.03, nsc=5,
                                      n_step=100)(k)
        for H, name in ((hb, "basis"), (hf, "fixed")):
            assert np.max(np.abs(H - H.conj().T)) < 1e-10, name
            assert np.all(np.isfinite(H)), name
