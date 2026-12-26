# -*- coding: utf-8 -*-
"""Typed config schema tests (``core.config_schema``).

The config layer used to be two string sets plus ad-hoc range checks in
``model_factory``.  These tests pin the replacement:

* every representative config validates and ``to_dict()`` gives back the
  *same plain dict* (key names unchanged -- hundreds of ``cfg.get(...)`` call
  sites depend on it);
* unknown top-level keys / sub-keys are refused with the key name in the
  message;
* the historical range rules still raise (``gamma >= 0``, ``m_sp >= 2``,
  ``n_step >= 1``, ``jobs >= 1``);
* ``drive.polarization`` accepts exactly the vocabulary the real consumers
  accept, and nothing else;
* ``BandInfo`` is defined by ``target_bands`` (single source of truth);
* ``load_config`` still returns a plain dict with ``_root``.

No material files are loaded: everything here is dict/JSON only.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from floquet_soc.core import config_schema as cs  # noqa: E402
from floquet_soc.core import model_factory as mf  # noqa: E402
from floquet_soc.core.config_schema import (  # noqa: E402
    BandInfo,
    ConfigSchema,
    DriveConfig,
    ModelKind,
    Polarization,
    SpinSource,
)
from floquet_soc.core.model_factory import load_config, validate_cfg  # noqa: E402
from floquet_soc.observables.floquet_points import make_drive, target_bands  # noqa: E402

# Representative configs covering both model kinds and the optional blocks.
RAW_CONFIGS = {
    "rashba": {
        "name": "Rashba",
        "kind": "analytic",
        "model": {"type": "rashba", "hbar2_over_2m": 0.5, "alpha": 0.1},
        "kmesh": {"n": 21, "kmax": 0.15},
        "spin": {"source": "pauli"},
        "notes": "Two-band Rashba model; exact Pauli spin operators.",
        "drive": {"hw": 1.0, "gamma": 0.05, "polarization": "circular",
                  "sign": -1, "a_ref": 1.0},
    },
    "rashba_dresselhaus": {
        "name": "RashbaDresselhaus",
        "kind": "analytic",
        "model": {"type": "rashba_dresselhaus", "hbar2_over_2m": 0.5,
                  "alpha": 0.1, "beta": 0.1},
        "kmesh": {"n": 21, "kmax": 0.15},
        "spin": {"source": "pauli"},
        "drive": {"hw": 1.0, "gamma": 0.05, "polarization": "circular",
                  "sign": -1, "a_ref": 1.0},
    },
    "wannier_example": {
        "name": "WannierExample",
        "kind": "wannier90",
        "root": ".",
        "files": {"win": "wannier90.win", "hr": "wannier90_hr.dat",
                  "centres": "wannier90_centres.xyz"},
        "spin": {"source": "pauli"},
        "num_electrons": 1,
        "kpath": [["G", [0.0, 0.0, 0.0]], ["X", [0.5, 0.0, 0.0]]],
        "kmesh": {"dk": 0.01, "kind": "auto-2pi-per-A"},
        "drive": {"hw": 1.0, "gamma": 0.02, "polarization": "linear",
                  "sign": 1, "a_ref": 1.0},
        "system": {"type": "noncentrosymmetric_soc", "inversion": False,
                   "time_reversal": True},
        "jobs": 2,
    },
}

# Keys whose value must survive the typed round trip byte for byte.
COMPARE_KEYS = ("name", "kind", "root", "files", "spin", "drive", "numerics",
                "num_electrons", "system")

_TMPDIR = tempfile.mkdtemp(prefix="floquet_schema_")


def config_path(name):
    path = os.path.join(_TMPDIR, "configs", name + ".json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(RAW_CONFIGS[name], handle, indent=2)
    return path


def load_raw(name):
    with open(config_path(name), encoding="utf-8-sig") as f:
        return json.load(f)


def shipped_configs():
    return list(RAW_CONFIGS)


class _Shim:
    """What ``target_bands`` needs from a model: just ``nw``."""

    def __init__(self, nw):
        self.nw = nw


class TestShippedConfigs(unittest.TestCase):

    def test_every_shipped_config_validates(self):
        names = shipped_configs()
        self.assertGreaterEqual(len(names), 3)
        for name in names:
            with self.subTest(config=name):
                ConfigSchema.from_dict(load_raw(name))

    def test_to_dict_is_a_plain_dict_with_unchanged_keys(self):
        for name in shipped_configs():
            with self.subTest(config=name):
                raw = load_raw(name)
                out = ConfigSchema.from_dict(raw).to_dict()
                self.assertIs(type(out), dict)
                for key in COMPARE_KEYS:
                    self.assertEqual(out.get(key), raw.get(key),
                                     f"{name}: to_dict[{key!r}] changed")
                self.assertEqual(set(out), set(raw),
                                 f"{name}: to_dict key set changed")

    def test_to_dict_keeps_nested_blocks_readable_by_cfg_get(self):
        raw = load_raw("wannier_example")
        out = ConfigSchema.from_dict(raw).to_dict()
        # the reader idiom used by cli.py / observables: cfg.get(...).get(...)
        self.assertEqual(out.get("drive", {}).get("hw"), raw["drive"]["hw"])
        self.assertEqual(out["files"].get("win"), raw["files"]["win"])
        self.assertEqual(out.get("kmesh", {}).get("dk"), raw["kmesh"]["dk"])
        # typed layer must not leak enums/dataclasses into the plain dict
        self.assertIs(type(out["kind"]), str)
        self.assertIs(type(out["files"]), dict)

    def test_to_dict_is_isolated_from_the_schema(self):
        schema = ConfigSchema.from_dict(load_raw("rashba"))
        first = schema.to_dict()
        first["drive"]["hw"] = 999.0
        self.assertNotEqual(schema.to_dict()["drive"]["hw"], 999.0)
        self.assertEqual(schema.to_dict()["drive"]["hw"],
                         load_raw("rashba")["drive"]["hw"])

    def test_schema_is_frozen(self):
        schema = ConfigSchema.from_dict(load_raw("rashba"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schema.name = "mutated"


class TestUnknownKeys(unittest.TestCase):

    def test_unknown_top_level_key_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            ConfigSchema.from_dict({"kind": "analytic", "name": "x",
                                    "bogus_key": 1})
        msg = str(cm.exception)
        self.assertIn("bogus_key", msg)
        self.assertIn("drive", msg)          # the message lists known keys

    def test_unknown_subkeys_are_refused(self):
        cases = {
            "spin": {"sorce": "pauli"},          # typo
            "numerics": {"nstep": 150},          # typo
            "drive": {"polarisation": "linear"},  # typo
            "files": {"hhr": "x.dat"},           # typo
        }
        for block, body in cases.items():
            with self.subTest(block=block):
                bad_key = next(iter(body))
                with self.assertRaises(ValueError) as cm:
                    ConfigSchema.from_dict({"kind": "analytic",
                                            block: body})
                msg = str(cm.exception)
                self.assertIn(bad_key, msg)
                self.assertIn(block, msg)

    def test_known_keys_still_pass(self):
        validate_cfg({"kind": "analytic", "name": "x",
                      "spin": {"source": "pauli"},
                      "drive": {"hw": 1.0, "gamma": 0.05,
                                "polarization": "circular", "sign": -1},
                      "numerics": {"n_step": 150, "m_sp": 16, "pmax": 3},
                      "jobs": 2})
        self.assertIsNone(validate_cfg({"kind": "analytic", "name": "x"}))


class TestRangeRules(unittest.TestCase):

    def _rejects(self, cfg, needle):
        with self.assertRaises(ValueError) as cm:
            ConfigSchema.from_dict(cfg)
        self.assertIn(needle, str(cm.exception))
        # validate_cfg is the compatibility door: same failure
        with self.assertRaises(ValueError):
            validate_cfg(cfg)

    def test_negative_gamma(self):
        self._rejects({"drive": {"gamma": -0.1}}, "drive.gamma")

    def test_low_m_sp(self):
        self._rejects({"numerics": {"m_sp": 1}}, "numerics.m_sp")

    def test_low_n_step(self):
        self._rejects({"numerics": {"n_step": 0}}, "numerics.n_step")

    def test_zero_jobs(self):
        self._rejects({"jobs": 0}, "jobs")

    def test_non_numeric_gamma(self):
        self._rejects({"drive": {"gamma": "strong"}}, "drive.gamma")

    def test_non_positive_hw(self):
        self._rejects({"drive": {"hw": 0.0}}, "drive.hw")

    def test_non_integer_harmonics(self):
        self._rejects({"numerics": {"m_sp": 1.5}}, "numerics.m_sp")

    def test_wrong_type_blocks(self):
        self._rejects({"spin": "pauli"}, "spin")
        self._rejects({"files": ["win"]}, "files")
        self._rejects({"num_electrons": "many"}, "num_electrons")

    def test_band_window_order(self):
        self._rejects({"band_window": [1.0, -1.0]}, "band_window")

    def test_valid_numbers_pass(self):
        schema = ConfigSchema.from_dict(
            {"drive": {"gamma": 0.0, "hw": 0.4},
             "numerics": {"m_sp": 2, "n_step": 1, "pmax": 0},
             "jobs": 1})
        self.assertEqual(schema.drive.gamma, 0.0)
        self.assertEqual(schema.numerics.m_sp, 2)
        self.assertEqual(schema.jobs, 1)


class TestPolarizationVocabulary(unittest.TestCase):

    def test_values_used_by_shipped_configs_are_accepted(self):
        seen = set()
        for name in shipped_configs():
            pol = (load_raw(name).get("drive") or {}).get("polarization")
            if pol is None:
                continue
            seen.add(pol)
            with self.subTest(config=name, polarization=pol):
                drive = DriveConfig.from_dict({"polarization": pol})
                self.assertIsInstance(drive.polarization, Polarization)
                self.assertEqual(drive.to_dict()["polarization"], pol)
        self.assertTrue(seen, "no config declares a polarization")

    def test_enum_covers_what_the_real_consumers_accept(self):
        """Every enum member must be a literal some consumer really takes."""
        from floquet_soc.drives.peierls import Drive

        canonical = {Polarization.LINEAR.value, Polarization.CIRCULAR.value,
                     Polarization.ELLIPTICAL.value}
        # make_drive() maps these shorthands onto the canonical "circular"
        # drive with sign=+1/-1; "lin" onto "linear".
        circular_aliases = {"circ+", "sigma+", "s+", "circular+",
                            "circ-", "sigma-", "s-", "circular-"}
        for member in Polarization:
            with self.subTest(polarization=member.value):
                if member.value in canonical:
                    drive = Drive(hw=1.0, gamma=0.05,
                                  polarization=member.value)
                    self.assertEqual(drive.polarization, member.value)
                else:
                    drive = make_drive(1.0, 0.05, member.value, 1.0)
                    expected = ("circular" if member.value in circular_aliases
                                else "linear")
                    self.assertEqual(drive.polarization, expected)

    def test_make_drive_aliases_are_all_in_the_enum(self):
        for alias in ("circ+", "sigma+", "s+", "circular+",
                      "circ-", "sigma-", "s-", "circular-",
                      "linear", "lin"):
            with self.subTest(alias=alias):
                self.assertIsNotNone(Polarization(alias))

    def test_unknown_polarization_is_refused(self):
        for bogus in ("circularX", "circ", "diagonal"):
            with self.subTest(polarization=bogus):
                with self.assertRaises(ValueError) as cm:
                    DriveConfig.from_dict({"polarization": bogus})
                msg = str(cm.exception)
                self.assertIn("drive.polarization", msg)
                self.assertIn(bogus, msg)

    def test_case_and_whitespace_are_normalized(self):
        drive = DriveConfig.from_dict({"polarization": "  Circular "})
        self.assertIs(drive.polarization, Polarization.CIRCULAR)


class TestBandInfo(unittest.TestCase):

    def test_canonical_quadruple(self):
        info = BandInfo.from_config({"num_electrons": 2}, 4)
        self.assertEqual(info.bands, (0, 1, 2, 3))
        self.assertEqual(info.names,
                         {0: "VBM-1", 1: "VBM", 2: "CBM", 3: "CBM+1"})
        self.assertEqual(info.num_electrons, 2)
        self.assertEqual(info.num_wann, 4)

    def test_two_band_model_keeps_valence_pair(self):
        info = BandInfo.from_config({"num_electrons": 1}, 2)
        self.assertEqual(info.bands, (0, 1))
        self.assertEqual(info.names, {0: "VBM", 1: "CBM"})
        # band 0 is the VBM here; it must not be relabelled "VBM-1"
        self.assertNotIn("VBM-1", info.names.values())
        self.assertEqual(info.names[0], "VBM")

    def test_matches_target_bands_for_every_small_case(self):
        cases = [(8, 2), (4, 1), (4, 2), (2, 1), (2, 2), (3, None), (3, 1),
                 (1, None), (5, 3)]
        for nw, ne in cases:
            with self.subTest(num_wann=nw, num_electrons=ne):
                cfg = {} if ne is None else {"num_electrons": ne}
                bands, names = target_bands(cfg, _Shim(nw))
                info = BandInfo.from_config(cfg, nw)
                self.assertEqual(list(info.bands), list(bands))
                self.assertEqual(info.names, names)

    def test_without_num_electrons_labels_are_honest(self):
        info = BandInfo.from_config({}, 3)
        self.assertEqual(info.bands, (0, 1, 2))
        self.assertEqual([info.names[b] for b in info.bands],
                         ["band0", "band1", "band2"])
        self.assertIsNone(info.num_electrons)

    def test_is_valid_band(self):
        info = BandInfo.from_config({"num_electrons": 2}, 4)
        for band in (0, 1, 2, 3):
            self.assertTrue(info.is_valid_band(band))
        self.assertFalse(info.is_valid_band(4))
        self.assertFalse(info.is_valid_band(-1))
        self.assertFalse(info.is_valid_band("CBM"))
        self.assertEqual(info.label(2), "CBM")

    def test_config_schema_builds_band_info(self):
        schema = ConfigSchema.from_dict({"num_electrons": 2, "num_wann": 4})
        info = schema.band_info()
        self.assertEqual(info.names[3], "CBM+1")
        # explicit override wins (models know their own band count)
        self.assertEqual(schema.band_info(num_wann=2).bands, (0, 1))
        with self.assertRaises(ValueError):
            ConfigSchema.from_dict({"num_electrons": 2}).band_info()


class TestModelFactoryCompatibility(unittest.TestCase):

    def test_allowlists_are_re_exported_from_model_factory(self):
        self.assertIs(mf._KNOWN_TOP_LEVEL_KEYS, cs._KNOWN_TOP_LEVEL_KEYS)
        self.assertIs(mf._KNOWN_SUBKEYS, cs._KNOWN_SUBKEYS)
        self.assertIn("files", mf._KNOWN_SUBKEYS)
        self.assertIn("drive", mf._KNOWN_TOP_LEVEL_KEYS)

    def test_load_config_returns_plain_dict_with_root(self):
        cfg = load_config(config_path("rashba"))
        self.assertIs(type(cfg), dict)
        self.assertIn("_root", cfg)
        self.assertEqual(os.path.basename(cfg["_root"]), "configs")
        self.assertEqual(cfg["_config_dir"],
                         os.path.join(_TMPDIR, "configs"))
        self.assertEqual(cfg["drive"]["hw"], 1.0)
        self.assertEqual(cfg["drive"]["polarization"], "circular")
        self.assertIsNone(validate_cfg(cfg))

    def test_loaded_config_round_trips_through_the_schema(self):
        cfg = load_config(config_path("rashba"))
        out = ConfigSchema.from_dict(cfg).to_dict()
        self.assertEqual(out["_root"], cfg["_root"])
        self.assertEqual(out["_config_dir"], cfg["_config_dir"])
        self.assertEqual(out["drive"], cfg["drive"])
        self.assertEqual(out["kind"], "analytic")
        self.assertIsInstance(ConfigSchema.from_dict(cfg).kind, ModelKind)

    def test_enum_values(self):
        self.assertEqual(ModelKind.WANNIER90.value, "wannier90")
        self.assertEqual(ModelKind.ANALYTIC.value, "analytic")
        self.assertEqual(SpinSource.PAULI.value, "pauli")
        self.assertEqual(SpinSource.SPN.value, "spn")
        schema = ConfigSchema.from_dict({"spin": {"source": "SPN"}})
        self.assertIs(schema.spin.source, SpinSource.SPN)


if __name__ == "__main__":
    unittest.main()
