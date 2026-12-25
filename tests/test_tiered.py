# -*- coding: utf-8 -*-
"""Tests for the tiered topology workflow (workflows/tiered.py)."""
import unittest

import numpy as np

from floquet_soc.drives.peierls import Drive
from floquet_soc.workflows.tiered import (fhs_chern, min_direct_gap,
                                          run_candidate, run_critical,
                                          run_exact, run_fast, run_standard)

PAULI = [np.array([[0, 1], [1, 0]], complex),
         np.array([[0, -1j], [1j, 0]], complex),
         np.array([[1, 0], [0, -1]], complex)]


class QAHModel:
    """Two-band QAH model, C = -1 for m=+1 and C = +1 for m=-1."""

    nw = 2

    def __init__(self, m=1.0):
        self.m = float(m)

    def Hk(self, k):
        kx, ky = 2 * np.pi * k[0], 2 * np.pi * k[1]
        return ((self.m - np.cos(kx) - np.cos(ky)) * PAULI[2]
                + np.sin(kx) * PAULI[0] + np.sin(ky) * PAULI[1])


def H_of(model):
    return lambda k: model.Hk(np.asarray(k, float))


class TestFhsChern(unittest.TestCase):

    def test_sign_and_quantisation_match_package_convention(self):
        # Same convention as observables.topology.chern_plaq:
        # C=-1 for m=+1, C=+1 for m=-1.
        for m, expect in ((1.0, -1.0), (-1.0, 1.0)):
            H = H_of(QAHModel(m=m))
            r = run_candidate(H, 1)
            self.assertAlmostEqual(r["chern"], expect, places=6)
            self.assertLess(r["fhs_max_plaquette_deg"], 40.0)

    def test_tiers_agree_on_quantum_anomalous_hall_model(self):
        H = H_of(QAHModel(m=1.0))
        fast = run_fast(H, 1)
        std = run_standard(H, 1)
        cand = run_candidate(H, 1)
        self.assertEqual(fast["tier_nk"], 15)
        self.assertEqual(std["tier_nk"], 31)
        self.assertEqual(cand["tier_nk"], 61)
        self.assertNotIn("chern", fast)
        self.assertNotIn("chern", std)
        self.assertAlmostEqual(cand["chern"], -1.0, places=6)
        # The direct gap is 2|d|; for m=1 the minimum |d|=1 is at Gamma.
        self.assertAlmostEqual(cand["min_direct_gap_eV"], 2.0, places=3)
        self.assertEqual(cand["n_k"], 61 * 61)

    def test_fhs_chern_accepts_state_tensor(self):
        H = H_of(QAHModel(m=1.0))
        nk = 31
        kp = np.array([[x / nk, y / nk, 0.0]
                       for y in range(nk) for x in range(nk)])
        ev = np.empty((nk, nk, 2))
        vec = np.empty((nk, nk, 2, 2), complex)
        from floquet_soc.workflows.tiered import mesh_eigensystem
        _, ev, vec = mesh_eigensystem(H, nk)
        f = fhs_chern(vec, 1)
        self.assertAlmostEqual(f["chern"], -1.0, places=6)
        g = min_direct_gap(ev, 1)
        self.assertAlmostEqual(g["gap"], 2.0, places=3)


class TestCritical(unittest.TestCase):

    def test_nelder_mead_finds_analytic_minimum(self):
        # QAH m=-0.5: d=(sin,sin, m-cos-cos); direct gap 2|d| = 1 at k=(0.5, 0)
        # (and symmetry-related points).
        model = QAHModel(m=-0.5)
        H = H_of(model)
        r = run_critical(H, 1, seed_k=[0.42, 0.06])
        self.assertAlmostEqual(r["min_direct_gap_eV"], 1.0, places=4)
        self.assertAlmostEqual(r["min_gap_k"][0], 0.5, places=2)
        self.assertAlmostEqual(r["min_gap_k"][1] % 1.0, 0.0, places=2)


class TestExactTier(unittest.TestCase):

    def test_static_limit_sambe_and_evolution_match_van_vleck(self):
        model = QAHModel(m=1.0)
        drive = Drive(hw=8.0, gamma=0.0, amplitude=0.0,
                      polarization="circular", sign=+1)
        r = run_exact(model, drive, [[0.1, 0.2, 0.0]], 1, n_harm=1, n_step=200,
                      evo_steps=(100,), pmax=2, evo_pmax=2)
        p = r["points"][0]
        self.assertAlmostEqual(p["gap_vv_eV"], p["gap_sambe_eV"], places=5)
        self.assertAlmostEqual(p["gap_vv_eV"], p["gap_evolution_eV"], places=3)
        self.assertLess(p["sambe_evolution_max_mismatch_eV"], 1e-3)


if __name__ == "__main__":
    unittest.main()
