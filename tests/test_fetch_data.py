"""Tests for tools/fetch_wannier_data.py (dry-run only: no network, no clone).

The upstream registry is checked against the real trees probed by the project
lead: ``wannier-tutorials`` has no ``examples/`` directory at all, so the
graphene/bcc-Fe paths from the original ticket must stay registered as
``absent-upstream`` with real alternatives instead of being silently dropped.
"""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "fetch_wannier_data.py"
LOADER = importlib.util.spec_from_file_location("fetch_wannier_data", SCRIPT)
fetch = importlib.util.module_from_spec(LOADER)
LOADER.loader.exec_module(fetch)

TUTORIALS = "https://github.com/wannier-developers/wannier-tutorials"
TOOLS_REPO = "https://github.com/quanshengwu/wannier_tools"


def run_main(argv):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = fetch.main(argv)
    return code, buffer.getvalue()


def touch_material(directory, names):
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_text("placeholder\n", encoding="utf-8")


class TestDryRun(unittest.TestCase):
    def test_plan_lists_repos_materials_and_strategy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, out = run_main(["--root", str(root), "--dry-run"])
            self.assertEqual(code, 0)
            self.assertIn(TUTORIALS, out)
            self.assertIn(TOOLS_REPO, out)
            self.assertIn("MoS2-1Tp", out)
            self.assertIn("Pt", out)
            self.assertIn("--no-checkout", out)
            self.assertIn("git show", out)
            self.assertIn("absent-upstream", out)
            self.assertFalse((root / "benchmarks_data").exists())

    def test_default_invocation_is_dry_run_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, out = run_main(["--root", str(root)])
            self.assertEqual(code, 0)
            self.assertIn("dry-run", out)
            self.assertFalse((root / "benchmarks_data").exists())

    def test_unknown_material_is_a_usage_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _out = run_main(["--root", tmp, "--materials", "nope"])
            self.assertEqual(code, 2)


class TestRegistry(unittest.TestCase):
    def test_ticket_paths_are_absent_upstream(self):
        for name in ("graphene_KaneMele", "bcc_Fe"):
            spec = fetch.MATERIALS[name]
            self.assertEqual(spec["status"], "absent-upstream")
            self.assertIn("examples/", spec["source_path"])
            self.assertTrue(spec["alternatives"], name)
        self.assertIn("2022_05_Trieste/DAY1_W90/ex6",
                      fetch.MATERIALS["bcc_Fe"]["alternatives"])
        self.assertEqual(fetch.MATERIALS["Pt"]["status"], "in-repository")

    def test_no_material_claims_a_missing_tutorials_example(self):
        fetchable = {"available", "available-optional", "in-repository"}
        for name, spec in fetch.MATERIALS.items():
            if spec["repo"] != "wannier-tutorials" or spec["status"] not in fetchable:
                continue
            self.assertFalse(spec["source_path"].startswith("examples/"), name)

    def test_licenses_follow_upstream(self):
        self.assertIn("none declared upstream",
                      fetch.REPOS["wannier-tutorials"]["license"])
        self.assertEqual(fetch.REPOS["wannier-tools"]["license"],
                         "GPL-3.0 (upstream LICENSE)")
        for info in fetch.REPOS.values():
            self.assertTrue(info["redistribution_note"])

    def test_wanniertools_examples_require_what_upstream_has(self):
        for name in ("MoS2-1Tp", "WSe2-1Tp"):
            required = fetch.MATERIALS[name]["required"]
            self.assertIn("*.win", required)
            self.assertIn("*.hr", required)
            self.assertIn("*.in", required)
            self.assertNotIn("*.chk", required)  # upstream ships no checkpoint

    def test_select_materials_default_and_all(self):
        default = fetch.select_materials(None)
        self.assertIn("Pt", default)
        self.assertIn("MoS2-1Tp", default)
        self.assertNotIn("Bi2Se3", default)
        self.assertIn("Bi2Se3", fetch.select_materials("all"))


class TestRequiredFiles(unittest.TestCase):
    def test_missing_spn_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            material = Path(tmp) / "material"
            touch_material(material, ["thing.win", "thing_hr.dat",
                                      "thing.chk", "thing.eig"])
            present, missing = fetch.required_missing(
                material, ("*.win", "*.hr", "*.chk", "*.eig", "*.spn"))
            self.assertEqual(missing, ["*.spn"])
            self.assertEqual(len(present), 4)

    def test_archive_form_satisfies_hr(self):
        with tempfile.TemporaryDirectory() as tmp:
            material = Path(tmp) / "material"
            touch_material(material, ["wannier90.win",
                                      "wannier90_hr.dat.tar.gz",
                                      "wannier90.chk"])
            present, missing = fetch.required_missing(
                material, ("*.win", "*.hr", "*.chk"))
            self.assertEqual(missing, [])
            self.assertEqual(len(present), 3)

    def test_empty_directory_misses_everything(self):
        with tempfile.TemporaryDirectory() as tmp:
            _present, missing = fetch.required_missing(Path(tmp) / "none",
                                                       ("*.win", "*.spn"))
            self.assertEqual(missing, ["*.win", "*.spn"])


class TestManifest(unittest.TestCase):
    def test_manifest_json_has_license_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = fetch.manifest_entry(root, "MoS2-1Tp", None, {"copied": []})
            path = fetch.write_manifest(root, {"MoS2-1Tp": entry}, fetch.REPOS)
            payload = json.loads(path.read_text(encoding="utf-8"))
            stored = payload["materials"]["MoS2-1Tp"]
            self.assertIn("license", stored)
            self.assertIn("redistribution_note", stored)
            self.assertEqual(stored["license"], fetch.REPOS["wannier-tools"]["license"])
            self.assertEqual(stored["source_repo"], TOOLS_REPO)
            self.assertIn("source_path", stored)
            self.assertIn("upstream_commit", stored)
            self.assertIn("fetched_at", stored)
            self.assertIn("required_files", stored)
            self.assertIn("missing_files", stored)
            self.assertIn("upstream", payload)

    def test_manifest_missing_files_tracked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / fetch.MATERIALS["MoS2-1Tp"]["dest"]
            touch_material(dest, ["wannier90.win"])
            entry = fetch.manifest_entry(root, "MoS2-1Tp", None, None)
            self.assertIn("*.win", entry["required_present"])
            self.assertIn("*.hr", entry["missing_files"])
            self.assertIn("*.in", entry["missing_files"])

    def test_verdict_classification(self):
        self.assertEqual(fetch.verdict("abc", "abc", True, True), "IDENTICAL")
        self.assertEqual(fetch.verdict("abc", "def", True, True), "DIFF")
        self.assertEqual(fetch.verdict("abc", None, True, False), "LOCAL-ONLY")
        self.assertEqual(fetch.verdict(None, "abc", False, True), "MISSING")


if __name__ == "__main__":
    unittest.main(verbosity=2)
