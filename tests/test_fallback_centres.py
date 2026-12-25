# -*- coding: utf-8 -*-
"""Fallback Wannier centres must work for any element, not just Pb/N/V.

Regression: ``atoms_as_tau`` used to hold a hard-coded {N:8, V:10, Pb:10}
table and raised ``WannierInputError`` for every other element, so a
third-party system (WannierTools 1T'-MoS2: Mo s+d, S p, 48 spinor functions)
could not be loaded at all without a *_centres.xyz file.  Orbital counts are
now inferred from ``begin projections``.
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from floquet_soc.core.wannier import (atoms_as_tau, count_projection_functions,
                                      WannierInputError)      # noqa: E402


class TestCountProjectionFunctions(unittest.TestCase):
    def test_single_shells(self):
        self.assertEqual(count_projection_functions("s"), 1)
        self.assertEqual(count_projection_functions("p"), 3)
        self.assertEqual(count_projection_functions("d"), 5)
        self.assertEqual(count_projection_functions("f"), 7)

    def test_several_shells_and_whitespace(self):
        self.assertEqual(count_projection_functions(" s; d "), 6)
        self.assertEqual(count_projection_functions("s ; p ; d"), 9)

    def test_explicit_function_counts(self):
        # Wannier90 hybrid notation: the digit is the number of functions in
        # that shell, so sp3 = s + 3p -> 4, sp3d5 = 1+3+5 -> 9, d2 -> 2
        self.assertEqual(count_projection_functions("sp3"), 4)
        self.assertEqual(count_projection_functions("sp3d5"), 9)
        self.assertEqual(count_projection_functions("d2"), 2)


class TestAtomsAsTau(unittest.TestCase):
    def _win(self, atoms, projections, num_wann, spinors=True):
        return dict(atoms=atoms, projections=projections,
                    num_wann=num_wann, spinors=spinors)

    def test_thirdparty_mos2_1tp(self):
        # 2 Mo (s+d -> 6) + 4 S (p -> 3) = 24 orbitals, x2 spinors = 48
        win = self._win(
            atoms=[("Mo", (0.0, 0.0, 0.0)), ("Mo", (0.5, 0.5, 0.0)),
                   ("S", (0.0, 1.0, 0.0)), ("S", (1.0, 0.0, 0.0)),
                   ("S", (0.0, 2.0, 0.0)), ("S", (1.0, 1.0, 0.0))],
            projections=["Mo : s; d", "S  :  p"],
            num_wann=48)
        tau = atoms_as_tau(win)
        self.assertEqual(tau.shape, (48, 3))
        # first 12 rows belong to the first Mo (6 orbitals x 2 spins)
        self.assertTrue(np.allclose(tau[:12], [0.0, 0.0, 0.0]))
        self.assertTrue(np.allclose(tau[12:24], [0.5, 0.5, 0.0]))

    def test_spin_degenerate_doubling(self):
        win = self._win([("Pt", (1.0, 2.0, 3.0))], ["Pt : d"], 10, spinors=True)
        self.assertEqual(len(atoms_as_tau(win)), 10)
        win["spinors"] = False
        win["num_wann"] = 5
        self.assertEqual(len(atoms_as_tau(win)), 5)

    def test_legacy_table_without_projections(self):
        # no projections block: Pb 5 orbitals x2 spinors = 10 per atom
        win = self._win([("Pb", (0.0, 0.0, 0.0))], [], 10)
        self.assertEqual(len(atoms_as_tau(win)), 10)

    def test_count_mismatch_is_an_error(self):
        win = self._win([("Mo", (0.0, 0.0, 0.0))], ["Mo : d"], 48)
        with self.assertRaises(WannierInputError):
            atoms_as_tau(win)

    def test_unknown_element_still_errors_without_projections(self):
        win = self._win([("Xx", (0.0, 0.0, 0.0))], [], 2)
        with self.assertRaises(WannierInputError):
            atoms_as_tau(win)


if __name__ == "__main__":
    unittest.main()
