# -*- coding: utf-8 -*-
"""End-to-end test of the input-file driven ``run`` command.

Builds a synthetic QAH ``wannier90.win`` + ``wannier90_hr.dat`` in a temp
directory, writes a keyword input file asking for ``topology`` and ``edge``,
runs the real CLI entry point, and checks the outputs land in the right
places with the expected physics (Chern +1, chiral edge mode).
"""
import json
import os
import tempfile
import unittest

import numpy as np

from floquet_soc.cli import main
from floquet_soc.core.wannier import write_hr

PAULI = [np.array([[0, 1], [1, 0]], complex),
         np.array([[0, -1j], [1j, 0]], complex),
         np.array([[1, 0], [0, -1]], complex)]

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

INPUT_TEMPLATE = """# synthetic QAH end-to-end test
calc          = topology edge
name          = QAH
kind          = wannier90
root          = ./
win           = wannier90.win
hr            = wannier90_hr.dat
num_electrons = 1

topo_nk       = 24 24
topo_solver   = static
topo_emin     = -1.0
topo_emax     = 1.0
topo_nE       = 101
topo_spin     = false

edge_along    = a2
edge_nk       = 31
edge_emin     = -1.2
edge_emax     = 1.2
edge_nE       = 101
edge_delta    = 0.01
"""


class TestRunInput(unittest.TestCase):

    def test_run_topology_and_edge(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "wannier90.win"), "w",
                      encoding="utf-8") as handle:
                handle.write(WIN_TEMPLATE)
            R, ndegen, H = qah_hr(1.0)
            write_hr(os.path.join(tmp, "wannier90_hr.dat"), 2, R, ndegen, H)
            input_path = os.path.join(tmp, "qah.in")
            with open(input_path, "w", encoding="utf-8") as handle:
                handle.write(INPUT_TEMPLATE)
            code = main(["run", input_path, "--outdir",
                         os.path.join(tmp, "runs")])
            self.assertEqual(code, 0)

            topo = os.path.join(tmp, "runs", "QAH", "topology")
            edge = os.path.join(tmp, "runs", "QAH", "edge")
            with np.load(os.path.join(topo, "topology.npz")) as data:
                chern = float(data["chern"])
            self.assertAlmostEqual(chern, -1.0, places=3)
            self.assertTrue(os.path.exists(os.path.join(topo, "berry.png")))
            self.assertTrue(os.path.exists(os.path.join(topo, "ahc.png")))
            self.assertTrue(os.path.exists(os.path.join(topo,
                                                        "topology.md")))
            self.assertTrue(os.path.exists(os.path.join(topo, "run.json")))
            # the calc folder is self-contained: input copy + config snapshot
            self.assertTrue(os.path.exists(os.path.join(topo, "qah.in")))
            self.assertTrue(os.path.exists(os.path.join(topo, "config.json")))
            with open(os.path.join(topo, "config.json"),
                      encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["calc"], ["topology", "edge"])
            with open(os.path.join(topo, "run.json"), encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["calc"], "topology")

            with np.load(os.path.join(edge, "edge.npz")) as edata:
                e_grid = np.asarray(edata["e"])
                A = np.asarray(edata["A"])
            e_sel = (e_grid > -0.9) & (e_grid < 0.9)
            weight = float(A[:, e_sel].max())
            self.assertGreater(weight, 0.5,
                               f"no edge mode in the gap ({weight:.3f})")
            self.assertTrue(os.path.exists(
                os.path.join(edge, "edge_spectrum.png")))

    def test_run_scan_topology_gamma(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "wannier90.win"), "w",
                      encoding="utf-8") as handle:
                handle.write(WIN_TEMPLATE)
            R, ndegen, H = qah_hr(1.0)
            write_hr(os.path.join(tmp, "wannier90_hr.dat"), 2, R, ndegen, H)
            input_path = os.path.join(tmp, "qah.in")
            body = INPUT_TEMPLATE.replace(
                "calc          = topology edge",
                "calc          = scan_topology") + """
hw             = 4.0
gamma          = 0.0
polarization   = elliptical
ellipticity    = 0.5

scan_param     = gamma
scan_from      = 0.0
scan_to        = 0.5
scan_n         = 5
scan_nk        = 20 20
scan_solver    = effective
scan_n_harm    = 3
scan_occupied  = 1
"""
            with open(input_path, "w", encoding="utf-8") as handle:
                handle.write(body)
            code = main(["run", input_path, "--outdir",
                         os.path.join(tmp, "runs")])
            self.assertEqual(code, 0)
            with np.load(os.path.join(
                    tmp, "runs", "QAH", "scan_topology",
                    "scan_topology.npz")) as data:
                values = np.asarray(data["values"])
                cherns = np.asarray(data["chern"])
            self.assertEqual(len(values), 5)
            self.assertEqual(len(cherns), 5)
            # the weak drive never closes the QAH gap: C stays at its static
            # value (-1 for this model convention, see test_topology)
            self.assertTrue(np.allclose(cherns, -1.0, atol=0.15),
                            f"C(gamma) = {cherns}")

    def test_unknown_calc_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_path = os.path.join(tmp, "bad.in")
            with open(input_path, "w", encoding="utf-8") as handle:
                handle.write("calc = nonsense\n")
            code = main(["run", input_path, "--outdir",
                         os.path.join(tmp, "runs")])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
