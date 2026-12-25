# -*- coding: utf-8 -*-
"""Tests for the tracked (window-artefact-free) drive scan.

The window selected by ``run_scan`` changes membership whenever a Floquet
state drifts across the energy cut; that makes the averaged spin polarization
jump by O(1/N) and makes a (hw, gamma) map depend on how it is sampled.  The
tracked scan fixes the state set once (at gamma_min, drive off) and continues
it by mode overlap, so the set -- and the observable -- vary smoothly.
"""
from __future__ import annotations

import unittest

import numpy as np

from floquet_soc.workflows.scan import (match_modes, select_window_states,
                                       run_scan, run_scan_tracked)


def _random_unitary(n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(a)
    return q * (np.diag(r) / np.abs(np.diag(r)))


class TestMatchModes(unittest.TestCase):
    def test_recovers_known_permutation(self):
        n = 7
        V0 = _random_unitary(n)
        perm_true = np.array([3, 0, 6, 1, 5, 2, 4])
        # cur = V0 with columns permuted and random phases
        rng = np.random.default_rng(1)
        phases = np.exp(1j * rng.uniform(0, 2 * np.pi, n))
        V1 = V0[:, perm_true] * phases
        perm, overlap = match_modes(V0, V1)
        # cur column j is old column perm_true[j] * phases[j], so the
        # old->new map must satisfy perm_true[perm] = identity
        np.testing.assert_array_equal(perm_true[perm], np.arange(n))
        self.assertAlmostEqual(overlap, 1.0, places=12)

    def test_identity_is_fixed_point(self):
        V = _random_unitary(5, seed=3)
        perm, overlap = match_modes(V, V)
        np.testing.assert_array_equal(perm, np.arange(5))
        self.assertAlmostEqual(overlap, 1.0, places=12)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            match_modes(np.eye(3), np.eye(4))


class TestSelectWindow(unittest.TestCase):
    def test_plain_selection(self):
        E = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
        sel = select_window_states(E, (-2.0, 2.0))
        np.testing.assert_array_equal(sel, [1, 2, 3])

    def test_multiplet_is_not_split(self):
        # one partner inside, one outside, but they are degenerate -> the
        # multiplet must be treated as a unit (here: both included)
        E = np.array([-1.9990, -2.0000, 0.5])
        sel = select_window_states(E, (-2.0, 2.0), tol=1e-3)
        np.testing.assert_array_equal(sel, [0, 1, 2])
        # and a multiplet whose mean is outside stays outside
        E2 = np.array([-3.0005, -2.9995, 0.5])
        sel2 = select_window_states(E2, (-2.0, 2.0), tol=1e-3)
        np.testing.assert_array_equal(sel2, [2])


class TestTrackedScanIntegration(unittest.TestCase):
    """Two-band Rashba model: cheap enough to run the full scan in a test."""

    @classmethod
    def setUpClass(cls):
        from floquet_soc.benchmarks.rashba import RashbaModel
        cls.model = RashbaModel(hbar2_over_2m=0.5, alpha=0.1)
        cls.k = np.array([[0.05, 0.0, 0.0]])
        cls.ops = np.array([np.eye(2)])  # placeholder, replaced below
        # real spin operators of the model's basis (2x2 Pauli)
        sx = np.array([[0, 1], [1, 0]], dtype=complex)
        sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
        sz = np.array([[1, 0], [0, -1]], dtype=complex)
        cls.ops = np.array([sx, sy, sz])
        cls.drive = dict(polarization="circular", sign=-1)
        cls.gammas = [0.0, 0.02, 0.04, 0.06, 0.08]

    def test_tracked_set_is_constant_and_smooth(self):
        rows = run_scan_tracked(self.model, self.drive, [0.4], self.gammas,
                                self.k, self.ops, n_step=60, m_sp=6,
                                window=(-2.0, 2.0))
        self.assertEqual(len(rows), len(self.gammas))
        n_tracked = {r["n_tracked"] for r in rows}
        self.assertEqual(len(n_tracked), 1, f"set size changed: {n_tracked}")
        pol = np.array([r["mean_pol"] for r in rows])
        self.assertLess(np.max(np.abs(np.diff(pol))), 0.05,
                        f"non-smooth tracked series: {pol}")
        # continuation must be near-perfect (states are well separated here)
        self.assertGreater(min(r["mode_overlap"] for r in rows), 0.5)

    def test_agrees_with_window_scan_when_no_state_crosses(self):
        common = dict(n_step=60, m_sp=6, window=(-2.0, 2.0))
        a = run_scan_tracked(self.model, self.drive, [0.4], self.gammas,
                             self.k, self.ops, **common)
        b = run_scan(self.model, self.drive, [0.4], self.gammas, self.k,
                     self.ops, **common)
        # both bands stay inside the window at every point -> identical values
        for ra, rb in zip(a, b):
            self.assertAlmostEqual(ra["mean_pol"], rb["mean_pol"], places=10)
            self.assertEqual(ra["n_tracked"], rb["n_states_in_window"])


if __name__ == "__main__":
    unittest.main()
