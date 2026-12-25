# -*- coding: utf-8 -*-
"""End-to-end test of the input-file driven ``run`` command.

Builds a synthetic two-band ``wannier90.win`` + ``wannier90_hr.dat`` in a
temp directory, writes a keyword input file asking for ``validate``,
``bands`` and ``export_dressed``, runs the real CLI entry point, and checks
the outputs land in the right places with the expected properties
(independent read-back validation PASS, model metadata present, PNG-only
figures).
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
 3.0 0.0 0.0
 0.0 3.0 0.0
 0.0 0.0 10.0
end unit_cell_cart
begin atoms_cart
X 0.0 0.0 0.0
end atoms_cart
begin projections
X: s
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


INPUT_TEMPLATE = """# synthetic end-to-end run test
calc          = validate bands export_dressed
name          = synth
kind          = wannier90
root          = ./
win           = wannier90.win
hr            = wannier90_hr.dat
num_electrons = 1
kpath         = G 0.0 0.0 0.0 ; X 0.5 0.0 0.0 ; G 0.0 0.0 0.0
nk_seg        = 6

polarization  = circular
hw            = 2.0
gamma         = 0.25
sign          = 1
n_step        = 20
m_sp          = 2
pmax          = 2
"""


class TestRunInput(unittest.TestCase):

    def test_run_bands_and_export_dressed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "wannier90.win"), "w",
                      encoding="utf-8") as handle:
                handle.write(WIN_TEMPLATE)
            R, ndegen, H = qah_hr(1.0)
            write_hr(os.path.join(tmp, "wannier90_hr.dat"), 2, R, ndegen, H)
            input_path = os.path.join(tmp, "model.in")
            with open(input_path, "w", encoding="utf-8") as handle:
                handle.write(INPUT_TEMPLATE)
            code = main(["run", input_path, "--outdir",
                         os.path.join(tmp, "runs")])
            self.assertEqual(code, 0)

            bands = os.path.join(tmp, "runs", "synth", "bands")
            export = os.path.join(tmp, "runs", "synth", "export_dressed")
            expdir = os.path.join(export, "export")

            # bands: static + effective data and PNG
            self.assertTrue(os.path.exists(os.path.join(bands,
                                                        "bands_static.dat")))
            self.assertTrue(os.path.exists(os.path.join(
                bands, "bands_effective.dat")))
            self.assertTrue(any(f.endswith(".png")
                                for f in os.listdir(bands)))

            # export: dressed hr, model metadata, validation, reports
            for fn in ("wannier90_hr.dat", "model_info.json",
                       "harmonics.npz", "validation.json",
                       "convergence.json", "gap_report.json",
                       "static_bands.png", "bands_effective.png",
                       "bands_comparison.png", "input.json"):
                self.assertTrue(os.path.isfile(os.path.join(expdir, fn)),
                                f"missing export product {fn}")
            val = json.load(open(os.path.join(expdir, "validation.json"),
                                 encoding="utf-8"))
            self.assertEqual(val["status"], "PASS")
            self.assertEqual(val["exported_hr_file"], "wannier90_hr.dat")
            info = json.load(open(os.path.join(expdir, "model_info.json"),
                                  encoding="utf-8"))
            self.assertEqual(info["model"]["num_wann"], 2)
            self.assertEqual(info["exported_hr"]["file"], "wannier90_hr.dat")

            # the calc folder is self-contained: input copy + config snapshot
            self.assertTrue(os.path.exists(os.path.join(export, "model.in")))
            self.assertTrue(os.path.exists(os.path.join(export,
                                                        "config.json")))
            with open(os.path.join(export, "config.json"),
                      encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["calc"],
                                 ["validate", "bands", "export_dressed"])
            with open(os.path.join(export, "run.json"), encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["calc"], "export_dressed")
            # no PDF/SVG anywhere (PNG-only rule)
            for root, _dirs, files in os.walk(bands):
                self.assertFalse(any(f.lower().endswith((".pdf", ".svg"))
                                     for f in files))
            for root, _dirs, files in os.walk(expdir):
                self.assertFalse(any(f.lower().endswith((".pdf", ".svg"))
                                     for f in files))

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
