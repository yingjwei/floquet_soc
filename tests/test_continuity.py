# -*- coding: utf-8 -*-
"""Library-level Floquet state identity: matching, tracking, unfolding.

These are the functions every downstream analysis should call instead of
sorting by quasienergy.  They used to live in two tool scripts (a greedy and a
Hungarian implementation); the point of this test file is that the *public*
API now carries the behaviour.
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from floquet_soc.solvers.continuity import (          # noqa: E402
    match_modes, track_states, unfold_quasienergies, select_window_states)


def _mode(eps_u, evec, Ebar=None):
    eps_u = np.asarray(eps_u, float)
    return dict(eps_u=eps_u,
                Ebar=np.asarray(eps_u if Ebar is None else Ebar, float),
                evec=np.asarray(evec, complex))


class TestMatchModes(unittest.TestCase):

    def test_identity(self):
        I = np.eye(3)
        perm, ov = match_modes(I, I)
        self.assertEqual(list(perm), [0, 1, 2])
        self.assertAlmostEqual(ov, 1.0)

    def test_swapped_columns(self):
        I = np.eye(2)
        swap = np.array([[0.0, 1.0], [1.0, 0.0]])
        perm, ov = match_modes(I, swap)
        self.assertEqual(list(perm), [1, 0])
        self.assertAlmostEqual(ov, 1.0)

    def test_degenerate_subspace_is_permitted(self):
        # two identical columns: any bijection is fine, overlap must stay 1
        e = np.array([[1.0, 1.0], [0.0, 0.0]])
        perm, ov = match_modes(e, e)
        self.assertAlmostEqual(ov, 1.0)
        self.assertEqual(sorted(perm.tolist()), [0, 1])


class TestTrackStates(unittest.TestCase):

    def test_permuted_solver_order_is_undone(self):
        e0 = np.eye(2)
        eps0 = np.array([-0.30, 0.30])         # already sorted: tracked = cols
        e1 = e0[:, ::-1]                       # solver returns columns swapped
        eps1 = np.array([0.25, -0.35])         # col0 continues old col1
        tr = track_states([_mode(eps0, e0), _mode(eps1, e1)], hw=1.0)
        # tracked state 0 follows the eigenvector that was column 0
        self.assertAlmostEqual(tr["eps"][1, 0], -0.35)
        self.assertAlmostEqual(tr["eps"][1, 1], 0.25)
        self.assertAlmostEqual(tr["overlap"][1], 1.0)
        self.assertEqual(tr["perm"][1].tolist(), [1, 0])

    def test_tracking_is_not_sorting(self):
        # a crossing: tracked order keeps identity even when energies reorder
        e0 = np.eye(2)
        eps0 = np.array([-0.10, 0.10])
        e1 = np.array([[0.0, 1.0], [1.0, 0.0]])
        # old col0 -> +0.30 (reaches col1), old col1 -> -0.05 (reaches col0)
        eps1 = np.array([-0.05, 0.30])
        tr = track_states([_mode(eps0, e0), _mode(eps1, e1)], hw=1.0)
        self.assertAlmostEqual(tr["eps"][1, 0], 0.30)
        self.assertAlmostEqual(tr["eps"][1, 1], -0.05)
        # an independent sort would have produced [-0.05, 0.30]
        self.assertFalse(np.allclose(tr["eps"][1], np.sort(eps1)))


class TestUnfold(unittest.TestCase):

    def test_zone_edge_jump(self):
        eps = np.array([[0.40], [-0.40]])
        out = unfold_quasienergies(eps, hw=1.0)
        np.testing.assert_allclose(out[:, 0], [0.40, 0.60])

    def test_columns_independent(self):
        eps = np.array([[0.40, -0.40], [-0.40, -0.20]])
        out = unfold_quasienergies(eps, hw=1.0)
        np.testing.assert_allclose(out[:, 0], [0.40, 0.60])
        np.testing.assert_allclose(out[:, 1], [-0.40, -0.20])

    def test_multiple_zone_crossings(self):
        """Regression: the offset must not accumulate across crossings.

        A trace drifting through the zone boundary more than once used to
        diverge (0.6 -> 1.75 -> 3.9 -> 8.05) because out[i-1] already carried
        the previous offset.
        """
        hw = 1.0
        true = np.array([0.30, 0.45, 0.60, 0.75, 0.90, 1.05])
        folded = ((true + hw / 2) % hw) - hw / 2
        out = unfold_quasienergies(folded.reshape(-1, 1), hw).ravel()
        np.testing.assert_allclose(out, true, atol=1e-12)

    def test_multiple_crossings_downward(self):
        hw = 1.0
        true = np.array([0.40, 0.10, -0.20, -0.50, -0.80, -1.10, -1.40])
        folded = ((true + hw / 2) % hw) - hw / 2
        out = unfold_quasienergies(folded.reshape(-1, 1), hw).ravel()
        np.testing.assert_allclose(out, true, atol=1e-12)


class TestSelectWindowStates(unittest.TestCase):

    def test_multiplet_not_split(self):
        Ebar = np.array([-0.02, 0.0, 0.02, 1.0])
        sel = select_window_states(Ebar, (-0.5, 0.5), tol=0.05)
        self.assertEqual(sorted(sel.tolist()), [0, 1, 2])

    def test_multiplet_outside_window(self):
        Ebar = np.array([-0.51, -0.49, 0.30])
        sel = select_window_states(Ebar, (-0.5, 0.5), tol=0.05)
        self.assertNotIn(0, sel.tolist())     # mean -0.50 is on the edge
        self.assertIn(2, sel.tolist())


if __name__ == "__main__":
    unittest.main()
