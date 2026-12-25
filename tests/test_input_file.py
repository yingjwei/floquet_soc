# -*- coding: utf-8 -*-
"""Unit tests for the wannier90-style input file parser (core/input_file)."""
import math
import os
import tempfile
import unittest

from floquet_soc.core.input_file import (InputFileError, load_input_file,
                                         parse_input)


class TestParseInput(unittest.TestCase):

    def test_basic_keywords_and_comments(self):
        text = """
        # comment line
        calc = validate bands export_dressed      ! trailing comment
        name = BenchmarkModel4
        hw = 12.0
        gamma = 0.509
        """
        cfg = parse_input(text)
        self.assertEqual(cfg["calc"], ["validate", "bands", "export_dressed"])
        self.assertEqual(cfg["name"], "BenchmarkModel4")
        self.assertEqual(cfg["drive"]["hw"], 12.0)
        self.assertEqual(cfg["drive"]["gamma"], 0.509)

    def test_theta_deg_maps_to_tangent_ellipticity(self):
        cfg = parse_input("theta_deg = 45.0\n")
        self.assertAlmostEqual(cfg["drive"]["ellipticity"], 1.0)
        # an ellipticity implies elliptical polarization
        self.assertEqual(cfg["drive"]["polarization"], "elliptical")

    def test_kA_maps_to_amplitude(self):
        cfg = parse_input("kA = 0.5\n")
        self.assertEqual(cfg["drive"]["amplitude"], 0.5)

    def test_phi_deg(self):
        cfg = parse_input("phi_deg = 90\n")
        self.assertAlmostEqual(cfg["drive"]["phi"], math.pi / 2)

    def test_vectors_and_lists(self):
        cfg = parse_input("opt_nk = 101 101\ne1 = 1 0 0\n")
        self.assertEqual(cfg["optics"]["nk"], [101, 101])
        self.assertEqual(cfg["drive"]["e1"], [1.0, 0.0, 0.0])

    def test_booleans(self):
        for token in (".true.", "true", "yes"):
            cfg = parse_input(f"use_ws_distance = {token}\n")
            self.assertIs(cfg["files"]["wsvec_use_ws_distance"], True)
        for token in (".false.", "false", "no"):
            cfg = parse_input(f"use_ws_distance = {token}\n")
            self.assertIs(cfg["files"]["wsvec_use_ws_distance"], False)

    def test_unit_suffixes(self):
        cfg = parse_input("hw = 0.4ev\ngamma = 0.1\n")
        self.assertEqual(cfg["drive"]["hw"], 0.4)

    def test_kpath(self):
        text = "kpath = G 0.0 0.0 0.0 ; X 0.5 0.0 0.0 ; G 0.0 0.0 0.0\n"
        cfg = parse_input(text)
        self.assertEqual(len(cfg["kpath"]), 3)
        self.assertEqual(cfg["kpath"][1], ["X", [0.5, 0.0, 0.0]])

    def test_spn_wires_spin_block(self):
        cfg = parse_input("spn = wannier90.spn\n")
        self.assertEqual(cfg["files"]["spn"], "wannier90.spn")
        self.assertEqual(cfg["spin"]["file"], "wannier90.spn")
        self.assertEqual(cfg["spin"]["source"], "spn")

    def test_quoted_string(self):
        cfg = parse_input('root = "/scratch/my data/model"\n')
        self.assertEqual(cfg["root"], "/scratch/my data/model")

    def test_unknown_keyword_rejected(self):
        with self.assertRaises(InputFileError):
            parse_input("unknown_keyword = 10\n")

    def test_bad_number_rejected(self):
        with self.assertRaises(InputFileError):
            parse_input("hw = banana\n")

    def test_bad_bool_rejected(self):
        with self.assertRaises(InputFileError):
            parse_input("use_ws_distance = maybe\n")

    def test_bad_kpath_rejected(self):
        with self.assertRaises(InputFileError):
            parse_input("kpath = G 0 0 0 X\n")

    def test_missing_equals_rejected(self):
        with self.assertRaises(InputFileError):
            parse_input("validate\n")


class TestLoadInputFile(unittest.TestCase):

    def test_path_resolution_relative_to_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "model_dir")
            os.makedirs(data, exist_ok=True)
            input_path = os.path.join(tmp, "model.in")
            with open(input_path, "w", encoding="utf-8") as handle:
                handle.write(
                    "calc = validate bands\n"
                    "name = model_dir\n"
                    "kind = wannier90\n"
                    "root = ./model_dir\n"
                    "hr = wannier90_hr.dat\n"
                    "opt_nk = 21 21\n"
                )
            cfg = load_input_file(input_path)
            self.assertEqual(cfg["files"]["hr"],
                             os.path.normpath(os.path.join(data,
                                                           "wannier90_hr.dat")))
            self.assertEqual(cfg["_root"], os.path.normpath(data))
            self.assertEqual(cfg["optics"]["nk"], [21, 21])

    def test_schema_rejects_removed_topology_keywords(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_path = os.path.join(tmp, "bad.in")
            with open(input_path, "w", encoding="utf-8") as handle:
                handle.write("calc = validate\ntopo_nk = 21 21\n")
            with self.assertRaises(InputFileError):
                load_input_file(input_path)  # removed keyword is unknown

    def test_schema_rejects_bad_polarization(self):
        text = ("calc = validate\nkind = wannier90\nname = x\n"
                "polarization = wrong\n")
        with self.assertRaises(ValueError):
            # schema validation runs inside load_input_file only; parse alone
            # accepts any string, so validate through the schema directly
            from floquet_soc.core.model_factory import validate_cfg
            validate_cfg(parse_input(text))


if __name__ == "__main__":
    unittest.main()
