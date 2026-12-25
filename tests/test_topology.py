# -*- coding: utf-8 -*-
"""Numerical tests for the topology diagnostics (observables/topology).

The reference system is the two-band QAH model on the square lattice

    H(k) = (m - cos kx - cos ky) sz + sin kx sx + sin ky sy

with k in [0, 2 pi)^2, whose occupied-band Chern number is
C = -1 for 0 < m < 2, C = +1 for -2 < m < 0, and C = 0 otherwise
(cross-checked against the geometric skyrmion winding of the d-vector).
A spin-decoupled 4-band copy -- spin-up = m = -1, spin-down = m = +1 --
gives spin Chern C_s = +1 and a quantized spin Hall conductivity
sigma_S_xy = +1 in the e/2pi convention, exactly the values the
altermagnet papers report for their QSH phase.
"""
import unittest

import numpy as np

from floquet_soc.observables.topology import (berry_curvature_mesh,
                                              chern_states,
                                              cumulative_conductivity,
                                              spin_chern_states,
                                              spin_curvature_mesh)
from floquet_soc.drives.peierls import Drive

PAULI = [np.array([[0, 1], [1, 0]], complex),
         np.array([[0, -1j], [1j, 0]], complex),
         np.array([[1, 0], [0, -1]], complex)]


class QAHModel:
    """Two-band QAH stub exposing Hk(k_frac) with k_frac in [0,1)."""

    nw = 2

    def __init__(self, m=1.0):
        self.m = m

    def Hk(self, k):
        kx, ky = 2 * np.pi * k[0], 2 * np.pi * k[1]
        return ((self.m - np.cos(kx) - np.cos(ky)) * PAULI[2]
                + np.sin(kx) * PAULI[0] + np.sin(ky) * PAULI[1])


class QAH4Model:
    """Spin-decoupled QAH: spin-up (s_z = +1) has m=-1, spin-down m=+1.

    The sectors then carry C+ = +1 / C- = -1, i.e. the spin Chern number
    C_s = (C+ - C-)/2 = +1 of the altermagnet papers' QSH phase.
    """

    nw = 4

    def Hk(self, k):
        up = QAHModel(m=-1.0).Hk(k)
        dn = QAHModel(m=1.0).Hk(k)
        H = np.zeros((4, 4), complex)
        H[:2, :2] = up
        H[2:, 2:] = dn
        return H


def sz4(k):
    """s_z = sigma_z (x) I_2 for the decoupled model (up = first block)."""
    op = np.zeros((4, 4), complex)
    op[:2, :2] = np.eye(2)
    op[2:, 2:] = -np.eye(2)
    return op


class TestChernNumber(unittest.TestCase):

    def test_chern_negative_mass_band(self):
        model = QAHModel(m=1.0)
        c = chern_states(model, lambda k: model.Hk(k), (40, 40), 1)
        self.assertAlmostEqual(c, -1.0, places=4)

    def test_chern_positive_mass_band(self):
        model = QAHModel(m=-1.0)
        c = chern_states(model, lambda k: model.Hk(k), (40, 40), 1)
        self.assertAlmostEqual(c, 1.0, places=4)

    def test_chern_trivial(self):
        model = QAHModel(m=2.5)
        c = chern_states(model, lambda k: model.Hk(k), (40, 40), 1)
        self.assertAlmostEqual(c, 0.0, places=4)

    def test_berry_sum_rule(self):
        model = QAHModel(m=1.0)
        res = berry_curvature_mesh(model, lambda k: model.Hk(k), (24, 24))
        self.assertAlmostEqual(res["omegas"].sum() / res["omegas"].size,
                               0.0, places=10)
        n1, n2 = res["nk"]
        total = res["omegas"].sum() / (n1 * n2 * 2 * np.pi)
        self.assertAlmostEqual(total, 0.0, places=8)

    def test_ahc_plateau(self):
        model = QAHModel(m=1.0)
        res = berry_curvature_mesh(model, lambda k: model.Hk(k), (32, 32))
        e_grid, sigma, _ = cumulative_conductivity(res, -1.0, 1.0, 101)
        mid = len(e_grid) // 2          # E = 0 lies inside the bulk gap
        self.assertAlmostEqual(sigma[mid], -1.0, places=3)

    def test_static_solver_path(self):
        from floquet_soc.observables.topology import hamiltonian_fn
        model = QAHModel(m=1.0)
        hfn = hamiltonian_fn(model, None, "static")
        c = chern_states(model, hfn, (32, 32), 1)
        self.assertAlmostEqual(c, -1.0, places=4)

    def test_zero_drive_sambe_matches_static_at_nonunit_hw(self):
        # Regression: Ebar = E_sambe - hbar*omega*<m>.  Two independent bugs
        # lived here and both were invisible at hw = 1:
        #   * the <m> average contracted the eigenvector matrix on the wrong
        #     axis ("ji->j" instead of "ij->j"), i.e. it averaged over photon
        #     *components* instead of over photon *states*;
        #   * the photon energy hbar*omega was missing from the subtraction.
        from floquet_soc.observables.topology import hamiltonian_fn, eigenpairs
        model = QAHModel(m=1.0)
        for hw in (0.7, 1.0, 2.3):
            drive = Drive(hw=hw, gamma=0.0, polarization="circular")
            hfn = hamiltonian_fn(model, drive, "sambe", n_harm=3)
            for k in ((0.0, 0.0, 0.0), (0.23, 0.41, 0.0), (0.5, 0.5, 0.0)):
                ev, _vec, _dim_ph, w = eigenpairs(model, hfn, np.array(k),
                                                  "sambe", hw, 3)
                m0 = w > 0.5
                self.assertEqual(int(m0.sum()), model.nw,
                                 f"hw={hw} k={k}: expected {model.nw} "
                                 f"m=0 states, got {int(m0.sum())}")
                static = np.linalg.eigvalsh(model.Hk(k))
                self.assertLess(np.abs(np.sort(ev[m0]) - static).max(), 1e-9,
                                f"hw={hw} k={k}: Ebar != static energies")

    def test_effective_and_sambe_reduce_to_static_at_zero_drive(self):
        # gamma = 0 must reproduce the static Chern number through both
        # Floquet solver paths (H_p = 0 for p != 0).
        from floquet_soc.observables.topology import hamiltonian_fn
        model = QAHModel(m=1.0)
        drive = Drive(hw=1.0, gamma=0.0, polarization="circular")
        for solver in ("effective", "sambe"):
            hfn = hamiltonian_fn(model, drive, solver, n_harm=3)
            c = chern_states(model, hfn, (32, 32), 1, solver=solver,
                             hw=drive.hw, n_harm=3)
            self.assertAlmostEqual(c, -1.0, places=3, msg=f"solver={solver}")


class TestSpinChernAndSHC(unittest.TestCase):

    def test_spin_chern_decoupled_qah(self):
        model = QAH4Model()
        hfn = lambda k: model.Hk(k)
        sc = spin_chern_states(model, hfn, (36, 36), 2, sz4)
        self.assertAlmostEqual(sc["c_pos"], 1.0, places=3)
        self.assertAlmostEqual(sc["c_neg"], -1.0, places=3)
        self.assertAlmostEqual(sc["cs"], 1.0, places=3)

    def test_shc_quantized(self):
        model = QAH4Model()
        hfn = lambda k: model.Hk(k)
        res = spin_curvature_mesh(model, hfn, (32, 32), sz4)
        e_grid, sigma_s, _ = cumulative_conductivity(res, -1.0, 1.0, 101)
        mid = len(e_grid) // 2
        self.assertAlmostEqual(sigma_s[mid], 1.0, places=2)

    def test_spin_chern_matches_total_chern_trivial(self):
        # a spin-independent QAH: both sectors carry the same Chern number,
        # so C_s = 0 while C = +1.
        model = QAH4Model()
        model.Hk = lambda k: np.kron(np.eye(2), QAHModel(m=1.0).Hk(k))
        sc = spin_chern_states(model, lambda k: model.Hk(k), (32, 32), 2, sz4)
        self.assertAlmostEqual(sc["cs"], 0.0, places=3)


if __name__ == "__main__":
    unittest.main()
