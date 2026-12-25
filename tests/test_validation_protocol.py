# -*- coding: utf-8 -*-
"""Tests for the industrial validation protocol (all data synthetic).

Covers the repository's frozen judgement rules: only ``PASS`` is a pass, a
``WARN`` never enters the PASS count, missing input degrades to
``NEEDS_INPUT`` instead of crashing, and every registered tolerance carries a
real source file.

Run with:  python -m pytest tests/test_validation_protocol.py -q
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from floquet_soc.validation.protocol import (                    # noqa: E402
    BLOCKED, FAIL, NEEDS_INPUT, NOT_VALIDATED, NON_PASS, PASS, SKIP,
    STATUSES, TOLERANCES, UNCONVERGED, WARN, CheckResult, MissingInputError,
    Tolerance, ValidationProtocol, as_check_result,
    assert_token_consistency, classify, cross_validate, tolerance_of,
    violation_ratio)
from floquet_soc.validation.report import (                      # noqa: E402
    render_markdown, write_report)


def _row(cid, status, **kw):
    kw.setdefault("name", cid)
    kw.setdefault("detail", f"synthetic detail for {cid}")
    return CheckResult(id=cid, status=status, **kw)


# ------------------------------------------------------------------ classify
class TestClassify(unittest.TestCase):
    """Tri-state judgement with explicit, auditable boundary rules."""

    def test_upper_bound_three_states(self):
        self.assertEqual(classify(0.1, 1.0, "<="), PASS)
        self.assertEqual(classify(0.73, 0.73, "<="), PASS)      # boundary
        self.assertEqual(classify(1.5, 1.0, "<="), WARN)        # slightly over
        self.assertEqual(classify(10.0, 1.0, "<="), FAIL)       # far over

    def test_boundary_value_equals_tolerance_is_pass(self):
        for direction, value in (("<=", 2.0), (">=", 2.0),
                                 ("abs<=", -2.0), ("abs>=", 2.0)):
            with self.subTest(direction=direction):
                self.assertEqual(classify(value, 2.0, direction), PASS)

    def test_lower_bound(self):
        self.assertEqual(classify(2.0, 1.0, ">="), PASS)
        self.assertEqual(classify(1.0, 1.0, ">="), PASS)
        self.assertEqual(classify(0.7, 1.0, ">="), WARN)
        self.assertEqual(classify(0.01, 1.0, ">="), FAIL)       # far below
        self.assertEqual(classify(-3.0, 1.0, ">="), FAIL)       # sign flip

    def test_abs_forms(self):
        self.assertEqual(classify(-1.0, 1.0, "abs<="), PASS)
        self.assertEqual(classify(-1.4, 1.0, "abs<="), WARN)
        self.assertEqual(classify(-50.0, 1.0, "abs<="), FAIL)
        self.assertEqual(classify(1.0, 1.0, "abs>="), PASS)
        self.assertEqual(classify(0.5, 1.0, "abs>="), WARN)
        self.assertEqual(classify(0.0, 1.0, "abs>="), FAIL)     # cannot pass

    def test_missing_or_non_finite_value_is_needs_input(self):
        for value in (None, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                self.assertEqual(classify(value, 1.0, "<="), NEEDS_INPUT)

    def test_zero_tolerance_has_no_warn_band(self):
        self.assertEqual(classify(0.0, 0.0, "<="), PASS)
        self.assertEqual(classify(1e-12, 0.0, "<="), FAIL)
        self.assertEqual(classify(0.0, 0.0, ">="), PASS)

    def test_warn_factor_is_explicit(self):
        self.assertEqual(classify(2.5, 1.0, "<="), FAIL)
        self.assertEqual(classify(2.5, 1.0, "<=", warn_factor=3.0), WARN)
        self.assertEqual(classify(3.0, 1.0, "<=", warn_factor=3.0), WARN)

    def test_violation_ratio(self):
        self.assertAlmostEqual(violation_ratio(0.5, 1.0, "<="), 0.5)
        self.assertAlmostEqual(violation_ratio(1.0, 1.0, "<="), 1.0)
        self.assertAlmostEqual(violation_ratio(1.5, 1.0, "<="), 1.5)
        self.assertAlmostEqual(violation_ratio(-3.0, 1.0, "abs<="), 3.0)
        self.assertAlmostEqual(violation_ratio(0.5, 1.0, ">="), 2.0)
        self.assertEqual(violation_ratio(0.0, 1.0, ">="), float("inf"))

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            classify(1.0, 1.0, "~1")
        with self.assertRaises(ValueError):
            classify(1.0, -1.0, "<=")
        with self.assertRaises(ValueError):
            classify(1.0, 1.0, "<=", warn_factor=0.5)
        with self.assertRaises(ValueError):
            violation_ratio(1.0, 1.0, "=")


# ---------------------------------------------------------------- protocol
class TestValidationProtocol(unittest.TestCase):
    def _protocol(self, calls):
        proto = ValidationProtocol("synthetic protocol")

        def check_pass(ctx):
            calls.append("pass")
            return CheckResult(id="pass_check", name="pass check", status=PASS,
                               value=0.5, tol=1.0,
                               detail="value 0.5 within tol 1.0")

        def check_warn(ctx):
            calls.append("warn")
            return dict(id="warn_check", name="warn check", status=WARN,
                        value=1.4, tol=1.0, detail="value 1.4 over tol 1.0")

        def check_needs(ctx):
            calls.append("needs")
            raise MissingInputError("spin texture table not provided")

        def check_context(ctx):
            calls.append("context")
            return PASS, "should not run without model", 0.0, 1.0

        proto.register(check_pass)
        proto.register(check_warn)
        proto.register(check_needs)
        proto.register(check_context, requires=("model", "spin"),
                       category="接口约定")
        return proto

    def test_summarize_counts_with_needs_input(self):
        calls = []
        proto = self._protocol(calls)
        results = proto.run({})
        self.assertEqual(len(results), 4)
        summary = proto.summarize()
        self.assertEqual(summary["total"], 4)
        self.assertEqual(summary["counts"][PASS], 1)
        self.assertEqual(summary["counts"][WARN], 1)
        self.assertEqual(summary["counts"][NEEDS_INPUT], 2)
        self.assertEqual(summary["counts"][FAIL], 0)
        self.assertEqual(summary["worst"], NEEDS_INPUT)   # worse than WARN
        # the check with unmet `requires` never ran and did not crash the run
        self.assertNotIn("context", calls)
        self.assertEqual([r.status for r in results],
                         [PASS, WARN, NEEDS_INPUT, NEEDS_INPUT])

    def test_missing_context_is_needs_input_not_exception(self):
        proto = ValidationProtocol("ctx")

        def needs_model(ctx):
            return CheckResult(id="needs_model", name="needs model",
                               status=PASS, detail="ran")

        proto.register(needs_model, requires=("model",))
        results = proto.run({})
        self.assertEqual(results[0].status, NEEDS_INPUT)
        self.assertIn("model", results[0].detail)
        # supplying the data runs the check
        results = proto.run({"model": object()})
        self.assertEqual(results[0].status, PASS)

    def test_internal_error_becomes_fail(self):
        proto = ValidationProtocol("boom")

        def broken(ctx):
            raise RuntimeError("kaboom")

        proto.register(broken)
        results = proto.run({})
        self.assertEqual(results[0].status, FAIL)
        self.assertIn("internal error", results[0].detail)

    def test_none_and_tuple_and_dict_returns(self):
        proto = ValidationProtocol("shapes")
        proto.register(lambda ctx: None, check_id="none_check")
        proto.register(lambda ctx: (WARN, "tuple detail", 1.5, 1.0),
                       check_id="tuple_check")
        proto.register(lambda ctx: {"id": "dict_check", "name": "dict",
                                    "status": SKIP, "detail": "skipped"},
                       check_id="dict_check", category="接口约定")
        proto.register(_row("static_check", BLOCKED))
        results = proto.run({})
        self.assertEqual([r.status for r in results],
                         [NEEDS_INPUT, WARN, SKIP, BLOCKED])
        self.assertEqual(results[1].value, 1.5)
        self.assertEqual(results[1].tol, 1.0)
        self.assertEqual(results[2].category, "接口约定")

    def test_empty_protocol_summary(self):
        summary = ValidationProtocol("empty").summarize()
        self.assertEqual(summary["total"], 0)
        self.assertIsNone(summary["worst"])
        self.assertEqual(summary["counts"][PASS], 0)
        self.assertEqual(len(summary["counts"]), 5)   # benchmark schema keys

    def test_check_result_validates_tokens(self):
        with self.assertRaises(ValueError):
            _row("bad", "MAYBE")
        with self.assertRaises(ValueError):
            _row("bad_cat", PASS, category="猜")
        with self.assertRaises(ValueError):
            as_check_result({"status": "PASS"})     # missing id/name


# -------------------------------------------------------- token consistency
class TestTokenConsistency(unittest.TestCase):
    def test_clean_results_pass(self):
        rows = [_row("a", PASS), _row("b", WARN, detail="over tol"),
                _row("c", NEEDS_INPUT)]
        counts = {PASS: 1, FAIL: 0, WARN: 1, BLOCKED: 0, SKIP: 0,
                  NEEDS_INPUT: 1}
        self.assertTrue(assert_token_consistency(
            rows, {"counts": counts, "total": 3}))

    def test_not_validated_counted_as_pass_raises(self):
        """The failure mode from STATUS_REGISTRY: a non-PASS row in PASS."""
        rows = [_row("nv", NOT_VALIDATED, detail="off-grid spin unvalidated"),
                _row("ok", PASS)]
        forged = {"counts": {PASS: 2, NOT_VALIDATED: 0, WARN: 0}, "total": 2}
        with self.assertRaises(AssertionError) as ctx:
            assert_token_consistency(rows, forged)
        self.assertIn("non-PASS rows must not be counted as PASS",
                      str(ctx.exception))

    def test_needs_input_and_blocked_counted_as_pass_raise(self):
        for token in (NEEDS_INPUT, BLOCKED, UNCONVERGED, WARN):
            with self.subTest(token=token):
                rows = [_row("x", token), _row("y", PASS)]
                with self.assertRaises(AssertionError):
                    assert_token_consistency(
                        rows, {"counts": {PASS: 2}, "total": 2})

    def test_pass_row_carrying_non_pass_token_raises(self):
        rows = [_row("sneaky", PASS,
                     detail="NOT_VALIDATED: off-grid alias fallback")]
        with self.assertRaises(AssertionError) as ctx:
            assert_token_consistency(rows)
        self.assertIn("NOT_VALIDATED", str(ctx.exception))

    def test_summary_total_mismatch_raises(self):
        rows = [_row("a", PASS)]
        with self.assertRaises(AssertionError):
            assert_token_consistency(rows, {"counts": {PASS: 1}, "total": 2})

    def test_accepts_dicts_and_reports_unknown_token(self):
        with self.assertRaises(ValueError):
            assert_token_consistency([{"id": "z", "status": "PENDING"}])


# ------------------------------------------------------------ cross material
class TestCrossValidate(unittest.TestCase):
    def test_outlier_and_median_mad(self):
        data = {"A": 0.40, "B": 0.55, "C": 5.00}
        res = cross_validate(data, 1.0, worse_than="larger")
        self.assertEqual(res["n"], 3)
        self.assertAlmostEqual(res["median"], 0.55)
        self.assertAlmostEqual(res["mad"], 0.15)
        self.assertAlmostEqual(res["mad_scaled"], 1.4826 * 0.15)
        self.assertEqual(res["outliers"], ["C"])
        self.assertEqual(res["materials"]["A"]["status"], PASS)
        self.assertEqual(res["materials"]["B"]["status"], PASS)
        self.assertEqual(res["materials"]["C"]["status"], FAIL)
        self.assertTrue(res["materials"]["C"]["mad_outlier"])
        self.assertFalse(res["materials"]["A"]["mad_outlier"])
        self.assertEqual(res["status"], FAIL)
        self.assertFalse(res["consistent"])

    def test_mad_formula_five_points(self):
        res = cross_validate({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0,
                              "e": 100.0}, 10.0)
        self.assertAlmostEqual(res["median"], 3.0)
        self.assertAlmostEqual(res["mad"], 1.0)       # median of 2,1,0,1,97
        self.assertEqual(res["outliers"], ["e"])
        self.assertEqual(res["materials"]["d"]["status"], PASS)

    def test_registered_tolerance_key(self):
        res = cross_validate({"pt": 0.43, "ws_test": 0.40, "bad": 9.0},
                             "kramers_offgrid_median_meV")
        self.assertEqual(res["key"], "kramers_offgrid_median_meV")
        self.assertEqual(res["tolerance"], 1.0)
        self.assertEqual(res["direction"], "<=")
        self.assertEqual(res["unit"], "meV")
        self.assertEqual(res["outliers"], ["bad"])

    def test_worse_than_smaller(self):
        res = cross_validate({"a": 0.9995, "b": 0.9992, "c": 0.60},
                             "dft_spin_sz_corr", worse_than="smaller")
        self.assertEqual(res["direction"], ">=")
        self.assertEqual(res["materials"]["a"]["status"], PASS)
        # tol/value = 0.9991/0.60 = 1.67 -> WARN band (tolerance is 0.9991),
        # never PASS; 0.30 would be a FAIL (ratio 3.3).
        self.assertEqual(res["materials"]["c"]["status"], WARN)
        self.assertEqual(res["outliers"], ["c"])
        self.assertFalse(res["consistent"])
        hard = cross_validate({"a": 0.9995, "b": 0.9992, "c": 0.30},
                              "dft_spin_sz_corr", worse_than="smaller")
        self.assertEqual(hard["materials"]["c"]["status"], FAIL)
        self.assertEqual(hard["status"], FAIL)

    def test_tolerance_instance_and_bad_arguments(self):
        tol = Tolerance(key="t", value=0.5, direction="<=", unit="meV",
                        source="docs/STATUS_REGISTRY.md",
                        rationale="synthetic test tolerance sourced from docs/"
                                  "STATUS_REGISTRY.md §8 (0.5 meV).")
        res = cross_validate({"a": 0.1, "b": 0.2}, tol)
        self.assertEqual(res["tolerance"], 0.5)
        self.assertEqual(res["status"], PASS)
        with self.assertRaises(ValueError):
            cross_validate({}, 1.0)
        with self.assertRaises(ValueError):
            cross_validate({"a": 1.0}, 1.0, worse_than="bigger")


# ------------------------------------------------------------------- report
class TestReport(unittest.TestCase):
    def _rows(self):
        return [
            _row("pass_check", PASS, value=0.5, tol=1.0, detail="within tol",
                 evidence="docs/STATUS_REGISTRY.md"),
            _row("warn_check", WARN, value=1.4, tol=1.0,
                 detail="1.4x tolerance", evidence="benchmarks/pt.py"),
            _row("needs_check", NEEDS_INPUT, category="接口约定",
                 detail="no spin table"),
        ]

    def test_write_report_md_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = write_report(tmp, self._rows(), "Synthetic protocol report",
                               meta={"material": "synthetic", "version": "0"})
            self.assertTrue(os.path.exists(out["md"]))
            self.assertTrue(os.path.exists(out["json"]))
            self.assertEqual(out["total"], 3)
            self.assertEqual(out["non_pass"], ["warn_check", "needs_check"])
            self.assertEqual(out["summary"][PASS], 1)
            self.assertEqual(out["summary"][WARN], 1)

            with open(out["json"], encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(payload["title"], "Synthetic protocol report")
            self.assertEqual(payload["total"], 3)
            self.assertEqual(payload["summary"][PASS], 1)
            self.assertEqual(payload["summary"][WARN], 1)
            self.assertEqual(payload["meta"]["material"], "synthetic")
            # benchmark report.json field alignment
            self.assertTrue({"PASS", "FAIL", "WARN", "BLOCKED", "SKIP"}
                            <= set(payload["summary"]))
            for check in payload["checks"]:
                self.assertTrue({"name", "status", "detail", "value", "tol"}
                                <= set(check))
            self.assertEqual(len(payload["checks"]), 3)

            with open(out["md"], encoding="utf-8") as fh:
                md = fh.read()
            self.assertIn("# Synthetic protocol report", md)
            self.assertIn("Summary: **PASS**=1, **FAIL**=0, **WARN**=1", md)
            self.assertIn("非 PASS 项", md)
            self.assertIn("### `warn_check` — **WARN**", md)
            self.assertIn("### `needs_check` — **NEEDS_INPUT**", md)
            self.assertIn("不得表述为 PASS", md)
            self.assertIn("解决条件:", md)
            # the PASS count must not include the WARN row
            self.assertNotIn("**PASS**=2", md)

    def test_pass_count_excludes_warn(self):
        rows = [_row("a", PASS), _row("b", WARN)]
        md = render_markdown(rows, "counts")
        summary_line = next(ln for ln in md.splitlines()
                            if ln.startswith("Summary:"))
        self.assertIn("**PASS**=1", summary_line)
        self.assertIn("**WARN**=1", summary_line)

    def test_render_rejects_pass_row_with_non_pass_token(self):
        rows = [_row("sneaky", PASS,
                     detail="NOT_VALIDATED: off-grid alias fallback")]
        with self.assertRaises(AssertionError):
            render_markdown(rows, "bad")

    def test_formats_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = write_report(tmp, self._rows(), "md only", formats=("md",))
            self.assertTrue(out["md"])
            self.assertIsNone(out["json"])
            out = write_report(tmp, self._rows(), "json only", formats="json",
                               stem="other")
            self.assertIsNone(out["md"])
            self.assertTrue(out["json"].endswith("other.json"))
            with self.assertRaises(ValueError):
                write_report(tmp, self._rows(), "bad", formats=("pdf",))
            with self.assertRaises(ValueError):
                write_report(tmp, self._rows(), "bad", formats=())


# ---------------------------------------------------------------- registry
REQUIRED_TOLERANCE_KEYS = (
    "dft_energy_offset_meV", "dft_energy_rms_meV", "dft_spin_direction_rms",
    "dft_spin_sz_corr", "kramers_offgrid_median_meV",
    "kramers_offgrid_max_meV", "band_interp_median_meV", "unitarity",
    "hermiticity", "spin_sum_rule", "photon_deficit",
)


class TestToleranceRegistry(unittest.TestCase):
    def test_required_keys_present(self):
        for key in REQUIRED_TOLERANCE_KEYS:
            with self.subTest(key=key):
                self.assertIn(key, TOLERANCES)
                self.assertIs(tolerance_of(key), TOLERANCES[key])

    def test_every_rationale_names_a_repository_source(self):
        for key, tol in TOLERANCES.items():
            with self.subTest(key=key):
                self.assertTrue(tol.rationale.strip(), f"{key}: empty rationale")
                self.assertTrue(tol.source.strip(), f"{key}: empty source")
                text = tol.rationale + " " + tol.source
                self.assertTrue(
                    any(tag in text for tag in (".md", ".py", ".json", "docs/")),
                    f"{key}: rationale names no repository file")
                self.assertTrue(
                    any(ch.isdigit() for ch in tol.rationale),
                    f"{key}: rationale carries no number")
                self.assertIn(tol.direction,
                              ("<=", ">=", "abs<=", "abs>="))

    def test_documented_numbers(self):
        """Spot-check the real numbers against docs/ (no invented values)."""
        self.assertEqual(TOLERANCES["dft_energy_rms_meV"].measured, 0.73)
        self.assertEqual(TOLERANCES["dft_spin_direction_rms"].measured, 0.0082)
        self.assertEqual(TOLERANCES["dft_spin_sz_corr"].measured, 0.9991)
        self.assertEqual(TOLERANCES["kramers_offgrid_median_meV"].value, 1.0)
        self.assertEqual(TOLERANCES["kramers_offgrid_median_meV"].measured, 0.43)
        self.assertEqual(TOLERANCES["kramers_offgrid_max_meV"].value, 10.0)
        self.assertEqual(TOLERANCES["kramers_offgrid_max_meV"].measured, 4.54)
        self.assertEqual(TOLERANCES["band_interp_median_meV"].value, 54.1)
        self.assertEqual(TOLERANCES["photon_deficit"].value, 1e-3)

    def test_status_judgement_uses_the_registry(self):
        k = TOLERANCES["kramers_offgrid_max_meV"]
        self.assertEqual(k.classify(4.54), PASS)
        self.assertEqual(k.classify(15.0), WARN)
        self.assertEqual(k.classify(500.0), FAIL)
        corr = TOLERANCES["dft_spin_sz_corr"]
        self.assertEqual(corr.classify(0.9991), PASS)
        self.assertEqual(corr.classify(0.997), WARN)     # ratio 1.002
        self.assertEqual(corr.classify(0.30), FAIL)      # ratio 3.33

    def test_tolerance_requires_a_source(self):
        with self.assertRaises(ValueError):
            Tolerance(key="x", value=1.0, direction="<=",
                      source="docs/STATUS_REGISTRY.md",
                      rationale="no file reference and no number")
        with self.assertRaises(ValueError):
            Tolerance(key="x", value=1.0, direction="<=",
                      rationale="docs/STATUS_REGISTRY.md 0.1 meV")
        with self.assertRaises(ValueError):
            Tolerance(key="x", value=1.0, direction="<",
                      source="docs/STATUS_REGISTRY.md",
                      rationale="docs/STATUS_REGISTRY.md records 1 meV")
        with self.assertRaises(ValueError):
            Tolerance(key="x", value=-1.0, direction="<=",
                      source="docs/STATUS_REGISTRY.md",
                      rationale="docs/STATUS_REGISTRY.md records 1 meV")

    def test_measured_ceiling_cannot_pass(self):
        """Matching a recorded number proves no regression, not a pass."""
        band = TOLERANCES["band_interp_median_meV"]
        self.assertEqual(band.kind, "measured_ceiling")
        self.assertFalse(band.is_pass_mark)
        self.assertEqual(band.classify(54.1), PASS)     # inside the ceiling
        self.assertEqual(band.verdict(54.1), WARN)      # but not validated
        self.assertEqual(band.verdict(60.0), WARN)      # ratio 1.11
        self.assertEqual(band.verdict(500.0), FAIL)     # ratio 9.2

        rms = TOLERANCES["dft_energy_rms_meV"]
        self.assertEqual(rms.kind, "acceptance")
        self.assertTrue(rms.is_pass_mark)
        self.assertEqual(rms.verdict(0.73), PASS)
        self.assertEqual(rms.verdict(1.0), WARN)

    def test_cross_validate_respects_measured_ceiling(self):
        res = cross_validate({"a": 50.0, "b": 54.0}, "band_interp_median_meV")
        self.assertEqual(res["tolerance"], 54.1)
        self.assertEqual(res["kind"], "measured_ceiling")
        self.assertEqual(res["materials"]["b"]["tolerance_status"], PASS)
        self.assertTrue(res["materials"]["b"]["within_tolerance"])
        self.assertEqual(res["materials"]["b"]["status"], WARN)
        self.assertEqual(res["outliers"], [])
        self.assertEqual(res["status"], WARN)
        self.assertFalse(res["consistent"])

    def test_token_vocabulary_is_disjoint_from_pass(self):
        self.assertIn(PASS, STATUSES)
        self.assertNotIn(PASS, NON_PASS)
        for token in (WARN, FAIL, BLOCKED, SKIP, NEEDS_INPUT, NOT_VALIDATED,
                      UNCONVERGED):
            self.assertIn(token, NON_PASS)


if __name__ == "__main__":
    unittest.main()
