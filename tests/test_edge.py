# -*- coding: utf-8 -*-
"""Tests for the semi-infinite nanoribbon edge states (observables/edge).

The reference system is the QAH model on the square lattice written as a
synthetic wannier90 ``_hr.dat`` + ``.win`` pair (C = +1 inside its bulk gap),
so the test also exercises the real Wannier input path.  A chiral edge mode
must show up inside the bulk gap of the topological model and must be
absent for the trivial mass.
"""
import os
import tempfile
import unittest

import numpy as np

from floquet_soc.core.wannier import write_hr, WannierModel
from floquet_soc.observables.edge import edge_map

PAULI = [np.array([[0, 1], [1, 0]], complex),
         np.array([[0, -1j], [1j, 0]], complex),
         np.array([[1, 0], [0, -1]], complex)]


def qah_hr(m):
    """Real-space hoppings of H = (m - cos kx - cos ky) sz + sin kx sx + sin ky sy."""
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    ndegen = np.ones(5, int)
    H = np.zeros((5, 2, 2), complex)
    H[0] = m * PAULI[2]
    H[1] = -0.5 * PAULI[2] - 0.5j * PAULI[0]
    H[2] = -0.5 * PAULI[2] + 0.5j * PAULI[0]
    H[3] = -0.5 * PAULI[2] - 0.5j * PAULI[1]
    H[4] = -0.5 * PAULI[2] + 0.5j * PAULI[1]
    return R, ndegen, H


WIN_TEMPLATE = """num_wann = 2
num_bands = 2
spinors = .true.
begin unit_cell_cart
 1.0 0.0 0.0
 0.0 1.0 0.0
 0.0 0.0 10.0
end unit_cell_cart
begin atoms_cart
Fe 0.0 0.0 0.0
end atoms_cart
begin projections
Fe: s
end projections
"""


def make_model(tmp, m):
    win = os.path.join(tmp, "wannier90.win")
    hr = os.path.join(tmp, "wannier90_hr.dat")
    with open(win, "w", encoding="utf-8") as handle:
        handle.write(WIN_TEMPLATE)
    R, ndegen, H = qah_hr(m)
    write_hr(hr, 2, R, ndegen, H)
    return WannierModel.from_files(win, hr)


def gap_weight(A, e_grid, lo, hi):
    sel = (e_grid > lo) & (e_grid < hi)
    return float(A[:, sel].max())


class TestEdgeStates(unittest.TestCase):

    def test_chiral_edge_mode_in_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = make_model(tmp, m=1.0)
            res = edge_map(model, None, "static", "a2", nk=61,
                           emin=-1.2, emax=1.2, nE=301, delta=0.005)
            self.assertEqual(res["A"].shape, (61, 301))
            self.assertGreater(res["span"], 0)
            w = gap_weight(res["A"], res["e"], -0.9, 0.9)
            self.assertGreater(w, 0.5,
                               f"no edge mode in the gap (weight {w:.3f})")

    def test_trivial_mass_has_no_edge_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = make_model(tmp, m=2.5)
            res = edge_map(model, None, "static", "a2", nk=61,
                           emin=-1.2, emax=1.2, nE=301, delta=0.005)
            w = gap_weight(res["A"], res["e"], -0.3, 0.3)
            self.assertLess(w, 0.05,
                            f"edge weight in the trivial gap too large "
                            f"({w:.3f})")

    def test_effective_solver_matches_static_at_zero_drive(self):
        from floquet_soc.drives.peierls import Drive
        with tempfile.TemporaryDirectory() as tmp:
            model = make_model(tmp, m=1.0)
            drive = Drive(hw=1.0, gamma=0.0, polarization="circular")
            eff = edge_map(model, drive, "effective", "a2", nk=31,
                           emin=-1.2, emax=1.2, nE=101, delta=0.005,
                           n_harm=3)
            static = edge_map(model, None, "static", "a2", nk=31,
                              emin=-1.2, emax=1.2, nE=101, delta=0.005)
            self.assertLess(float(np.max(np.abs(eff["A"] - static["A"]))),
                            0.02)


if __name__ == "__main__":
    unittest.main()
