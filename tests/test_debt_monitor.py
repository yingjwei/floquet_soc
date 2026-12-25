"""Tests for tools/debt_monitor.py (synthetic fixtures, no network, no repo scan).

Every check is exercised on a generated tree: a 70-line function, an 18-line
duplicated block, four error-swallowing handlers, one hard-coded absolute path,
one module without ``from __future__ import annotations``, one library ``print``,
a 910-line module and one high-complexity function.
"""
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import debt_monitor as dm  # noqa: E402

FUTURE = "from __future__ import annotations\n"
DRIVE = "C:" + chr(92)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def long_function(name="wide", assignments=70):
    body = [f"def {name}():", '    """Synthetic long function."""']
    body += [f"    value_{index} = {index}" for index in range(assignments)]
    body.append(f"    return value_{assignments - 1}")
    return "\n".join(body) + "\n"


def complex_function(branches=16):
    body = ["def branchy(value):", "    hits = 0"]
    for index in range(branches):
        body += [f"    if value > {index}:", "        hits += 1"]
    body.append("    return hits")
    return "\n".join(body) + "\n"


def duplicated_block(tag):
    lines = [f"# duplicated helper block ({tag})"]
    for index in range(18):
        lines.append(f"step_{index} = compute({index}) * 2")
    return "\n".join(lines) + "\n"


SWALLOWING = (
    '"""Four broad error-swallowing handlers, plus narrow ones."""\n'
    "def one():\n"
    "    try:\n"
    "        return 1\n"
    "    except:\n"
    "        pass\n\n"
    "def two():\n"
    "    try:\n"
    "        return 2\n"
    "    except Exception:\n"
    "        pass\n\n"
    "def three():\n"
    "    try:\n"
    "        return 3\n"
    "    except BaseException:\n"
    "        pass\n\n"
    "def four():\n"
    "    try:\n"
    "        return 4\n"
    "    except Exception:\n"
    "        return None\n\n"
    "def narrow_ok():\n"
    "    try:\n"
    "        return 5\n"
    "    except ValueError:\n"
    "        return None\n"
)

ABS_PATH_MODULE = (
    FUTURE
    + 'DATA = "'
    + "C:"
    + chr(92) * 2
    + "data"
    + chr(92) * 2
    + 'Pt.win"\n'
)

# assembled so that scanning this file does not report itself
MARKER = "TO" + "DO"
MARKED_MODULE = (
    FUTURE
    + 'LABEL = "' + MARKER + ' inside a string, not a comment"\n'
    + "def marked():\n    # " + MARKER + ": drop this helper later\n"
    "    return 1\n"
)

LIBRARY_PRINT = FUTURE + "def shout(value):\n    print(value)\n    return value\n"


def build_tree(root):
    write(root / "floquet_soc" / "longmod.py", FUTURE + long_function())
    write(root / "floquet_soc" / "branchy_mod.py", FUTURE + complex_function())
    write(root / "floquet_soc" / "excepts.py", FUTURE + SWALLOWING)
    write(root / "floquet_soc" / "abspath_mod.py", ABS_PATH_MODULE)
    write(root / "floquet_soc" / "printer.py", LIBRARY_PRINT)
    write(root / "floquet_soc" / "no_future.py", "def plain():\n    return 1\n")
    write(root / "floquet_soc" / "marked.py", MARKED_MODULE)
    big = FUTURE + "".join(f"slot_{index} = {index}\n" for index in range(910))
    write(root / "floquet_soc" / "big_module.py", big)
    write(root / "tests" / "test_dup_a.py", duplicated_block("a"))
    write(root / "tests" / "test_dup_b.py", duplicated_block("b"))


def run_cli(root, extra=()):
    argv = ["--root", str(root), "--top", "10", *extra]
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = dm.main(argv)
    return code, buffer.getvalue()


class TestDebtMonitor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix="debt_fixture_"))
        build_tree(cls.root)
        cls.report = dm.collect(cls.root)
        cls.checks = {item["check"] for item in cls.report["findings"]}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def findings(self, check):
        return [item for item in self.report["findings"] if item["check"] == check]

    def test_every_check_is_hit(self):
        expected = {
            "long-function",
            "complexity",
            "module-size",
            "duplicate-block",
            "exception-swallowing",
            "absolute-path",
            "annotation-marker",
            "print-in-library",
            "missing-future-import",
        }
        self.assertTrue(expected <= self.checks, expected - self.checks)

    def test_annotation_marker_reports_location(self):
        markers = self.findings("annotation-marker")
        self.assertEqual(len(markers), 1)  # the string literal is not a comment
        self.assertEqual(markers[0]["path"], "floquet_soc/marked.py")
        self.assertEqual(markers[0]["severity"], "P3")
        self.assertGreater(markers[0]["line"], 1)

    def test_long_function_and_module(self):
        long_func = self.findings("long-function")[0]
        self.assertEqual(long_func["severity"], "P2")
        self.assertGreaterEqual(long_func["detail"]["length"], 70)
        module = [item for item in self.findings("module-size")
                  if item["path"].endswith("big_module.py")][0]
        self.assertEqual(module["severity"], "P1")
        self.assertGreater(module["detail"]["length"], 900)

    def test_duplicate_block_is_p1(self):
        blocks = self.findings("duplicate-block")
        self.assertTrue(blocks)
        best = max(blocks, key=lambda item: item["detail"]["length"])
        self.assertEqual(best["severity"], "P1")
        self.assertGreaterEqual(best["detail"]["length"], 18)
        self.assertGreaterEqual(best["detail"]["copies"], 2)

    def test_swallowing_handlers_and_paths(self):
        swallow = self.findings("exception-swallowing")
        self.assertTrue(any(item["severity"] == "P1" for item in swallow))
        # four broad handlers; the narrow ValueError fallback is not counted
        self.assertEqual(sum(1 for item in swallow if item["severity"] == "P2"), 4)
        paths = self.findings("absolute-path")
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0]["severity"], "P2")
        printers = self.findings("print-in-library")
        self.assertEqual([item["path"] for item in printers],
                         ["floquet_soc/printer.py"])
        future = [item["path"] for item in self.findings("missing-future-import")]
        self.assertEqual(future, ["floquet_soc/no_future.py"])

    def test_exit_code_tracks_p1_count(self):
        code, out = run_cli(self.root, ["--max-p1", "0"])
        self.assertEqual(code, 1, out)
        code, out = run_cli(self.root, ["--max-p1", "99"])
        self.assertEqual(code, 0, out)

    def test_json_report_is_machine_readable(self):
        target = self.root / "out" / "debt.json"
        code, _ = run_cli(self.root, ["--json", str(target), "--max-p1", "99"])
        self.assertEqual(code, 0)
        payload = json.loads(target.read_text(encoding="utf-8"))
        summary = payload["summary"]
        self.assertEqual(set(summary["by_severity"]), {"P1", "P2", "P3"})
        self.assertEqual(summary["total"], len(payload["findings"]))
        self.assertGreater(summary["files_scanned"], 0)
        for item in payload["findings"]:
            self.assertIn(item["severity"], {"P1", "P2", "P3"})
            self.assertIn("score", item)

    def test_markdown_and_console_output(self):
        md = self.root / "out" / "DEBT.md"
        code, out = run_cli(self.root, ["--md", str(md), "--max-p1", "99"])
        self.assertEqual(code, 0)
        text = md.read_text(encoding="utf-8")
        self.assertIn("# Technical debt report", text)
        self.assertIn("## Counts by check", text)
        self.assertIn("findings=", out)
        self.assertIn("by check:", out)

    def test_absolute_path_regex_ignores_urls(self):
        self.assertIsNone(dm.ABS_PATH_RE.search("u = 'https://example.org/x'"))
        self.assertIsNone(dm.ABS_PATH_RE.search("f'{x:>3}'"))
        self.assertIsNotNone(dm.ABS_PATH_RE.search(DRIVE + "tmp"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
