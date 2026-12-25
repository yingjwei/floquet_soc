# -*- coding: utf-8 -*-
"""SOC-on/off (lambda) decomposition + <5 meV semantic layer.

Analytic anchors (independent of the code under test):

* Rashba  H = c k^2 I + alpha (k_y sigma_x - k_x sigma_y):  H_SOC is exactly
  ``alpha (k_y sigma_x - k_x sigma_y)`` and the gap-edge splitting is
  ``Delta(lambda) = 2 alpha |k| lambda``.
* Rashba+Dresselhaus: ``H_SOC = d_x sigma_x + d_y sigma_y`` with
  ``d = (alpha k_y + beta k_x, -alpha k_x - beta k_y)``, so
  ``Delta(lambda) = 2 |d(k)| lambda``.
* The lambda scan must therefore return slope ``2 alpha |k|`` / ``2 |d|``,
  ``R^2 = 1`` up to round-off and ``Delta(lambda=0) = 0``.

Semantic layer anchors:

* Gamma of the Rashba model is a TRIM and the pair is *exactly* degenerate ->
  ``symmetry_forced_exact``.
* A deliberately added anisotropy of ``2 delta`` eV makes the TRIM residual
  ``1e-3`` eV -> ``symmetry_forced_residual`` with
  ``residual_is_numerical=True``.
* A non-TRIM point with the same 1 meV gap -> ``near_degenerate_subspace``.
* ``reliable`` (the 5 meV flag inside ``run_points``) must not decide the class:
  SpinorTestModel's 12 targets have ``reliable=False`` with ``overlap=1.0``/``w_main=1.0``,
  so matching quality, label determinacy and subspace validity are reported as
  three separate dimensions.
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from floquet_soc.benchmarks.rashba import RashbaModel
from floquet_soc.benchmarks.rashba_dresselhaus import RashbaDresselhausModel
from floquet_soc.core.spin_operator import SIGMA, SPIN_HALF
from floquet_soc.observables.soc_decomposition import (
    basis_guard, decompose, lambda_scan, soc_matrix, spin_projected_split)
from floquet_soc.observables.soc_scan import (
    CLASSES, save, run_scan, semantic_precision, subspace_detail)

PT_CFG = os.path.join(HERE, "configs", "pt.json")
PT_DIR = os.path.join(HERE, "benchmarks_data", "Pt")
TOL = 5e-3


def _pauli_at(k):
    """Spin-operator callable in the repo's ``spin_at_k`` convention."""
    return SPIN_HALF


def _static_gap_targets(model, k, ne, w_main=1.0, overlap=1.0):
    """Targets exactly as ``run_points`` builds them, from the static spectrum."""
    E = np.linalg.eigvalsh(np.asarray(model.Hk(np.asarray(k, float).reshape(3)),
                                      complex))
    out = {}
    for b, name in ((ne - 2, "VBM-1"), (ne - 1, "VBM"), (ne, "CBM"),
                    (ne + 1, "CBM+1")):
        if not (0 <= b < int(model.nw)):
            continue
        gap = float(np.min(np.abs(np.delete(E, b) - E[b])))
        out[name] = dict(static_gap=gap, reliable=bool(gap >= TOL),
                         w_main=w_main, w_sum=w_main, overlap=overlap,
                         band=int(b))
    return out


class _TwoDoublons:
    """Two independent 2-band blocks: exercises both gap-edge pairs.

    Valence doublet = bands (0,1) of the lower block, conduction doublet =
    bands (2,3) of a copy shifted up by 1 eV, so ``num_electrons=2`` has a
    genuine ``(ne, ne+1) = (2,3)`` pair with the same analytic splitting.
    """

    kind = "analytic"
    name = "two-doublet toy"

    def __init__(self, alpha=0.1):
        self.model = RashbaModel(alpha=alpha)
        self.alpha = float(alpha)
        self.nw = 4

    def Hk(self, k):
        H = np.zeros((4, 4), complex)
        H[:2, :2] = self.model.Hk(k)
        H[2:, 2:] = self.model.Hk(k) + 1.0 * np.eye(2)
        return H


class _SplitOffModel:
    """SOC-off model whose gap-edge pair is *not* degenerate at lambda=0."""

    kind = "analytic"
    name = "badly-split off model"
    nw = 2

    def __init__(self, alpha=0.1, delta=2e-3):
        self.model = RashbaModel(alpha=alpha)
        self.delta = float(delta)

    def Hk(self, k):
        k = np.asarray(k, float).reshape(3)
        H = self.model.Hk(k)
        return H + self.delta * np.diag([1.0, -1.0])


class _Anisotropic(RashbaModel):
    """Rashba plus a known anisotropy ``delta * diag(1,-1)``.

    At Gamma this leaves a residual ``2*delta`` instead of an exact degeneracy:
    the model for "a TRIM whose numerical residual is not zero".
    """

    def __init__(self, alpha=0.1, delta=5e-4):
        super().__init__(alpha=alpha)
        self.delta = float(delta)

    def Hk(self, k):
        return super().Hk(k) + self.delta * np.diag([1.0, -1.0])


# ---------------------------------------------------------------- basis guard
class TestBasisGuard(unittest.TestCase):
    def test_rashba_pair_passes(self):
        on, off = RashbaModel(alpha=0.1), RashbaModel(alpha=0.0)
        g = basis_guard(on, off)
        self.assertEqual(g["status"], "OK")
        self.assertTrue(g["reason"])
        self.assertEqual(g["details"]["num_wann"]["SOC-on"], 2)
        # analytic models have no Wannier gauge freedom to verify
        self.assertEqual(g["details"]["gauge_check"]["status"],
                         "NOT_APPLICABLE")

    def test_missing_model_is_needs_input(self):
        g = basis_guard(RashbaModel(), None)
        self.assertEqual(g["status"], "NEEDS_INPUT")
        self.assertIn("model", g["reason"])

    def test_different_num_wann_rejected(self):
        on, off = RashbaModel(alpha=0.1), RashbaModel(alpha=0.0)
        off.nw = 4                       # Hk still returns 2x2 on purpose
        g = basis_guard(on, off)
        self.assertEqual(g["status"], "NEEDS_INPUT")
        self.assertIn("num_wann", g["reason"])
        self.assertIn("shape", g["reason"])

    def test_different_lattice_rejected(self):
        on, off = RashbaModel(alpha=0.1), RashbaModel(alpha=0.0)
        on.lattice = np.eye(3)
        off.lattice = np.eye(3) * 1.05
        g = basis_guard(on, off)
        self.assertEqual(g["status"], "NEEDS_INPUT")
        self.assertIn("lattice", g["reason"])

    def test_soc_matrix_refuses_when_guard_fails(self):
        on, off = RashbaModel(alpha=0.1), RashbaModel(alpha=0.0)
        on.lattice = np.eye(3)
        off.lattice = 2.0 * np.eye(3)
        with self.assertRaises(ValueError):
            soc_matrix(on, off, [[0.0, 0.0, 0.0]])


# --------------------------------------------------- SOC matrix / lambda scan
class TestSocMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.on = RashbaModel(alpha=0.1)
        cls.off = RashbaModel(alpha=0.0)
        cls.kpts = np.array([[0.05, 0.03, 0.0], [0.12, 0.0, 0.0],
                             [0.0, -0.08, 0.0], [0.13, -0.07, 0.0]])

    def test_matches_analytic_alpha_sigma_cross_k(self):
        res = soc_matrix(self.on, self.off, self.kpts)
        self.assertEqual(res["matrices"].shape, (len(self.kpts), 2, 2))
        self.assertLess(res["max_asym"], 1e-12)
        dev = 0.0
        for i, k in enumerate(self.kpts):
            an = 0.1 * (k[1] * SIGMA[0] - k[0] * SIGMA[1])
            dev = max(dev, float(np.max(np.abs(res["matrices"][i] - an))))
        self.assertLess(dev, 1e-12)

    def test_hermiticity_hard_check(self):
        class _NonHermitian(RashbaModel):
            def Hk(self, k):
                H = super().Hk(k)
                H[0, 1] += 1e-3
                return H

        with self.assertRaises(ValueError):
            soc_matrix(_NonHermitian(alpha=0.1), self.off,
                       [[0.0, 0.0, 0.0]], hermiticity_tol=1e-8)


class TestLambdaScan(unittest.TestCase):
    LAMBDAS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    def test_rashba_slope_r2_and_zero_lambda(self):
        on, off = RashbaModel(alpha=0.1), RashbaModel(alpha=0.0)
        k = np.array([0.10, 0.05, 0.0])
        scan = lambda_scan(on, off, [k], self.LAMBDAS, 2)
        self.assertEqual(scan["status"], "OK")
        # a 2-band model has only the valence pair, and says so
        self.assertEqual([p["group"] for p in scan["pairs"]], ["valence_pair"])
        self.assertNotIn("conduction_pair", scan["fit"])
        fit = scan["fit"]["valence_pair"]
        self.assertEqual(fit["quality"], "LINEAR")
        self.assertGreater(fit["r2"], 1.0 - 1e-10)
        self.assertAlmostEqual(fit["slope"], 2 * 0.1 * np.linalg.norm(k[:2]),
                               delta=1e-12)
        self.assertAlmostEqual(scan["soc_fraction"]["valence_pair"], 1.0,
                               delta=1e-9)
        self.assertTrue(scan["zero_lambda"]["passed"])
        self.assertLessEqual(abs(scan["zero_lambda"]["delta"]["valence_pair"]),
                             1e-12)
        for row in scan["lambda_table"]:
            self.assertAlmostEqual(row["valence_pair"],
                                   2 * 0.1 * np.linalg.norm(k[:2])
                                   * row["lambda"], delta=1e-15)
        json.dumps(scan)                       # JSON-serialisable contract

    def test_both_gap_edge_pairs(self):
        """num_electrons=2 on a 4-band model: valence *and* conduction pair."""
        on, off = _TwoDoublons(0.1), _TwoDoublons(0.0)
        scan = lambda_scan(on, off, [[0.10, 0.0, 0.0]], self.LAMBDAS, 2)
        self.assertEqual(scan["status"], "OK")
        self.assertEqual(sorted(scan["fit"]), ["conduction_pair",
                                               "valence_pair"])
        for group in ("valence_pair", "conduction_pair"):
            fit = scan["fit"][group]
            self.assertEqual(fit["quality"], "LINEAR")
            self.assertAlmostEqual(fit["slope"], 2 * 0.1 * 0.10, delta=1e-12)
            self.assertAlmostEqual(scan["soc_fraction"][group], 1.0,
                                   delta=1e-9)
            self.assertLessEqual(abs(scan["zero_lambda"]["delta"][group]),
                                 1e-12)

    def test_non_degenerate_off_model_is_flagged(self):
        """Delta(0) != 0 must not be reported as a clean lambda decomposition."""
        scan = lambda_scan(RashbaModel(alpha=0.1), _SplitOffModel(0.0),
                           [[0.10, 0.0, 0.0]], self.LAMBDAS, 2)
        self.assertEqual(scan["status"], "WARN")
        self.assertFalse(scan["zero_lambda"]["passed"])
        self.assertIn("lambda=0", scan["reason"])

    def test_guard_failure_returns_needs_input(self):
        on, off = RashbaModel(alpha=0.1), RashbaModel(alpha=0.0)
        off.nw = 3
        scan = lambda_scan(on, off, [[0.0, 0.0, 0.0]], self.LAMBDAS, 2)
        self.assertEqual(scan["status"], "NEEDS_INPUT")
        self.assertIn("num_wann", scan["reason"])

    def test_no_gap_edge_pair_is_needs_input(self):
        scan = lambda_scan(RashbaModel(alpha=0.1), RashbaModel(alpha=0.0),
                           [[0.0, 0.0, 0.0]], self.LAMBDAS, 1)
        self.assertEqual(scan["status"], "NEEDS_INPUT")
        self.assertIn("gap-edge pair", scan["reason"])


class TestRashbaDresselhaus(unittest.TestCase):
    def test_hsoc_and_lambda_scan_consistent(self):
        alpha, beta = 0.1, 0.05
        on = RashbaDresselhausModel(alpha=alpha, beta=beta)
        off = RashbaDresselhausModel(alpha=0.0, beta=0.0)
        self.assertEqual(basis_guard(on, off)["status"], "OK")
        k = np.array([0.08, -0.06, 0.0])
        d = np.array([alpha * k[1] + beta * k[0],
                      -alpha * k[0] - beta * k[1], 0.0])
        res = soc_matrix(on, off, [k])
        dev = float(np.max(np.abs(res["matrices"][0]
                                  - (d[0] * SIGMA[0] + d[1] * SIGMA[1]))))
        self.assertLess(dev, 1e-12)
        scan = lambda_scan(on, off, [k], [0.0, 0.5, 1.0], 2)
        self.assertEqual(scan["status"], "OK")
        self.assertAlmostEqual(scan["fit"]["valence_pair"]["slope"],
                               2.0 * float(np.linalg.norm(d)), delta=1e-12)
        self.assertGreater(scan["fit"]["valence_pair"]["r2"], 1.0 - 1e-10)

    def test_decompose_lambda_path(self):
        out = decompose(model_on=RashbaDresselhausModel(alpha=0.1, beta=0.05),
                        model_off=RashbaDresselhausModel(alpha=0.0, beta=0.0),
                        kpts=[[0.08, -0.06, 0.0]], lambdas=[0.0, 1.0],
                        num_electrons=2)
        self.assertEqual(out["status"], "OK")
        self.assertEqual(out["method"], "lambda_decomposition")
        self.assertEqual(out["basis"]["status"], "OK")
        for key in ("status", "method", "basis", "lambda_table", "fit",
                    "soc_matrix_metrics", "notes"):
            self.assertIn(key, out)
        self.assertLess(out["soc_matrix_metrics"]["max_asym"], 1e-12)
        json.dumps(out)

    def test_decompose_without_off_uses_spin_projection(self):
        out = decompose(model_on=RashbaModel(alpha=0.1),
                        kpts=[[0.07, 0.03, 0.0]], num_electrons=2)
        self.assertEqual(out["method"], "spin_projected")
        self.assertEqual(out["status"], "OK")
        self.assertEqual(out["basis"]["status"], "NOT_APPLICABLE")
        self.assertIsNone(out["lambda_table"])
        self.assertIsNone(out["fit"])
        json.dumps(out)


# ------------------------------------------------------- spin projection
class TestSpinProjectedSplit(unittest.TestCase):
    def test_reconstruction_is_exact_and_status_ok(self):
        m = RashbaModel(alpha=0.1)
        k = np.array([0.07, 0.03, 0.0])
        res = spin_projected_split(m, SPIN_HALF, k, axis=2)
        self.assertEqual(res["status"], "OK")
        rec = res["matrices"]["H_scalar"] + res["matrices"]["H_soc"]
        self.assertLess(float(np.max(np.abs(rec - m.Hk(k)))), 1e-12)
        self.assertEqual((res["n_plus"], res["n_minus"]), (1, 1))
        comp = res["spin_completeness"]
        self.assertLess(comp["projection_error"], 1e-12)
        self.assertLess(comp["orthogonality_error"], 1e-12)
        self.assertAlmostEqual(comp["spin_sum_rule_ratio"], 1.0, delta=1e-12)

    def test_sigma_z_pair_is_ok(self):
        """Eigenvalues +-1 (Pauli sigma_z) resolve cleanly as well."""
        res = spin_projected_split(RashbaModel(alpha=0.1), SIGMA,
                                   [0.07, 0.03, 0.0], axis=2)
        self.assertEqual(res["status"], "OK")
        self.assertAlmostEqual(max(res["spin_eigenvalues"]), 1.0, delta=1e-12)

    def test_incomplete_spin_operator_is_not_validated(self):
        """A zero S_z cannot define P+ / P-: never 'OK'."""
        ops = np.stack([SPIN_HALF[0], SPIN_HALF[1], np.zeros((2, 2), complex)])
        res = spin_projected_split(RashbaModel(alpha=0.1), ops,
                                   [0.07, 0.03, 0.0], axis=2)
        self.assertEqual(res["status"], "NOT_VALIDATED")
        self.assertTrue(res["reason"])
        self.assertIn("0.01", res["reason"])

    def test_ambiguous_spin_eigenvalues_are_not_validated(self):
        """One state sits exactly on the grouping tolerance."""
        ops = np.stack([SPIN_HALF[0], SPIN_HALF[1],
                        np.diag([0.005, -0.5]).astype(complex)])
        res = spin_projected_split(RashbaModel(alpha=0.1), ops,
                                   [0.07, 0.03, 0.0], axis=2)
        self.assertEqual(res["status"], "NOT_VALIDATED")

    def test_callable_spin_operator(self):
        res = spin_projected_split(RashbaModel(alpha=0.1), _pauli_at,
                                   [0.05, 0.0, 0.0])
        self.assertEqual(res["status"], "OK")


# ------------------------------------------- Wannier basis / file hash layer
class TestWannierBasisSemantics(unittest.TestCase):
    """The authoritative rule is ``soc_splitting.soc_off_difference``."""

    @staticmethod
    def _model(hr_matrix):
        from floquet_soc.core.wannier import WannierModel
        win = dict(num_wann=2, num_bands=2, lattice=np.eye(3),
                   kpoints=np.zeros((1, 3)), mp_grid=np.array([1, 1, 1]),
                   kpoint_weights=np.ones(1), atoms=[], spinors=None)
        hr = dict(num_wann=2, nrpts=1, R=np.zeros((1, 3), int),
                  H=np.asarray(hr_matrix, complex).reshape(1, 2, 2),
                  ndegen=np.ones(1, int), header="toy")
        return WannierModel(win, hr, np.zeros((2, 3)), "toy")

    @staticmethod
    def _cfg(td, tag, content):
        d = os.path.join(td, tag)
        os.makedirs(d, exist_ok=True)
        files = {}
        for key, name in (("win", "toy.win"), ("hr", "toy_hr.dat"),
                          ("centres", "toy.centres.xyz")):
            p = os.path.join(d, name)
            with open(p, "w", encoding="utf-8") as f:
                f.write(content)
            files[key] = p
        return dict(kind="wannier90", files=files, num_electrons=2)

    def test_gauge_is_reported_as_not_verified(self):
        on = self._model(0.5 * SIGMA[0])
        off = self._model(np.zeros((2, 2)))
        g = basis_guard(on, off)
        self.assertEqual(g["status"], "OK")          # structure agrees
        self.assertEqual(g["details"]["gauge_check"]["status"],
                         "NOT_VERIFIED")             # gauge does not
        scan = lambda_scan(on, off, [[0.0, 0.0, 0.0]], [0.0, 0.5, 1.0], 2)
        self.assertTrue(any("gauge" in n for n in scan["notes"]))

    def test_identical_content_is_verified(self):
        g = basis_guard(self._model(np.zeros((2, 2))),
                        self._model(np.zeros((2, 2))))
        self.assertEqual(g["details"]["gauge_check"]["status"], "OK")

    def test_matching_wannier_files_pass_the_file_check(self):
        on = self._model(np.zeros((2, 2)))
        off = self._model(np.zeros((2, 2)))
        with tempfile.TemporaryDirectory() as td:
            cfg_on = self._cfg(td, "on", "same basis content\n")
            cfg_off = self._cfg(td, "off", "same basis content\n")
            out = decompose(cfg_on=cfg_on, cfg_off=cfg_off, model_on=on,
                            model_off=off, kpts=[[0.0, 0.0, 0.0]],
                            lambdas=[0.0, 1.0], num_electrons=2)
            self.assertEqual(out["basis"]["details"]["file_basis"]["status"],
                             "OK")
            self.assertEqual(out["soc_matrix_metrics"]["max_abs_soc"], 0.0)
            # identical models: Delta(lambda) has zero variance -> WARN, not OK
            self.assertEqual(out["status"], "WARN")
            self.assertIn("variance", out["fit"]["valence_pair"]["note"])

    def test_mismatching_wannier_files_refuse(self):
        on = self._model(0.5 * SIGMA[0])
        off = self._model(np.zeros((2, 2)))
        with tempfile.TemporaryDirectory() as td:
            cfg_on = self._cfg(td, "on", "SOC on content\n")
            cfg_off = self._cfg(td, "off", "SOC off content\n")
            out = decompose(cfg_on=cfg_on, cfg_off=cfg_off, model_on=on,
                            model_off=off, kpts=[[0.0, 0.0, 0.0]],
                            lambdas=[0.0, 1.0], num_electrons=2)
            self.assertEqual(out["status"], "NEEDS_INPUT")
            self.assertIn("hashes do not match", out["basis"]["reason"])
            self.assertIsNone(out["lambda_table"])

    def test_missing_wannier_files_refuse(self):
        on = self._model(0.5 * SIGMA[0])
        off = self._model(np.zeros((2, 2)))
        cfg = dict(kind="wannier90", files={}, num_electrons=2)
        out = decompose(cfg_on=cfg, cfg_off=dict(cfg), model_on=on,
                        model_off=off, kpts=[[0.0, 0.0, 0.0]],
                        lambdas=[0.0, 1.0], num_electrons=2)
        self.assertEqual(out["status"], "NEEDS_INPUT")
        self.assertIn("missing", out["basis"]["reason"])


# ------------------------------------------------------- semantic classes
CV = {"system": {"time_reversal": True, "inversion": False},
      "num_electrons": 112, "kind": "wannier90",
      "spin": {"source": "spn"}}
PT = {"system": {"time_reversal": True, "inversion": True},
      "num_electrons": 10, "kind": "wannier90",
      "spin": {"source": "spn"}}


class TestSemanticClasses(unittest.TestCase):
    def test_five_classes_are_advertised(self):
        self.assertEqual(len(CLASSES), 5)
        p = semantic_precision({})
        self.assertEqual(p["status"], "NEEDS_INPUT")
        for cls in ("single_band_valid", "symmetry_forced_exact",
                    "symmetry_forced_residual", "near_degenerate_subspace",
                    "insufficient_evidence"):
            self.assertIn(cls, p["criterion"])
            self.assertIn(cls, p["counts"])

    def test_rashba_gamma_is_an_exact_trim_degeneracy(self):
        """Rashba at Gamma: the pair is exactly degenerate (gap 0)."""
        m = RashbaModel(alpha=0.1)
        targets = _static_gap_targets(m, [0.0, 0.0, 0.0], 2)
        self.assertEqual(targets["VBM"]["static_gap"], 0.0)
        p = semantic_precision(targets, k=[0.0, 0.0, 0.0], cfg=CV)
        self.assertTrue(p["trim"])
        self.assertEqual(p["symmetry_forcing"], "trim+trs")
        self.assertEqual(p["counts"]["symmetry_forced_exact"], 2)
        e = p["entries"][0]
        self.assertEqual(e["classification"], "symmetry_forced_exact")
        self.assertEqual(e["availability"], "subspace_only")
        self.assertFalse(e["residual_is_numerical"])
        self.assertEqual(e["splitting_interpretation"], "exactly_degenerate")
        self.assertIn("Kramers", "; ".join(e["reasons"]))

    def test_trim_residual_is_numerical_not_soc(self):
        """A 1 meV residual at a TRIM is a numerical residual, not SOC."""
        m = _Anisotropic(alpha=0.1, delta=5e-4)     # 2*delta = 1 meV
        targets = _static_gap_targets(m, [0.0, 0.0, 0.0], 2)
        self.assertAlmostEqual(targets["VBM"]["static_gap"], 1e-3, delta=1e-15)
        p = semantic_precision(targets, k=[0.0, 0.0, 0.0], cfg=CV)
        self.assertEqual(p["counts"]["symmetry_forced_residual"], 2)
        e = p["entries"][0]
        self.assertTrue(e["residual_is_numerical"])
        self.assertEqual(e["splitting_interpretation"], "numerical_residual")
        self.assertAlmostEqual(e["residual_meV"], 1.0, delta=1e-9)
        self.assertIn("not an SOC splitting", "; ".join(e["reasons"]))

    def test_non_trim_low_gap_is_subspace_only(self):
        targets = {"VBM": dict(static_gap=1e-3, reliable=False,
                               w_main=1.0, overlap=1.0, w_sum=1.0, band=111)}
        p = semantic_precision(targets, k=[0.1, 0.05, 0.0], cfg=CV)
        self.assertFalse(p["trim"])
        self.assertIsNone(p["symmetry_forcing"])
        self.assertEqual(p["counts"]["near_degenerate_subspace"], 1)
        self.assertIn("Kramers", "; ".join(p["entries"][0]["reasons"]))

    def test_pt_channel_forces_degeneracy_off_trim(self):
        """Pt at W: not a TRIM, but inversion x TRS still forces a Kramers pair."""
        targets = {"VBM": dict(static_gap=0.0, reliable=False,
                               w_main=1.0, overlap=1.0, w_sum=1.0, band=8)}
        p = semantic_precision(targets, k=[0.5, 0.25, 0.75], cfg=PT)
        self.assertFalse(p["trim"])
        self.assertEqual(p["symmetry_forcing"], "pt")
        self.assertEqual(p["counts"]["symmetry_forced_exact"], 1)

    def test_reliable_flag_does_not_decide_the_class(self):
        """SpinorTestModel: reliable=False but overlap=w_main=1.0 -> three dimensions."""
        targets = {name: dict(static_gap=3.09146e-4, reliable=False,
                              w_main=1.0, overlap=1.0, w_sum=1.0, band=b)
                   for name, b in (("VBM-1", 110), ("VBM", 111))}
        p = semantic_precision(targets, k=[0.0, 0.0, 0.0], cfg=CV)
        for e in p["entries"]:
            self.assertFalse(e["reliable"])
            self.assertEqual(e["classification"], "symmetry_forced_residual")
        dims = p["dimensions"]
        self.assertEqual(dims["matching_quality"]["status"], "PASS")
        self.assertAlmostEqual(dims["matching_quality"]["overlap_min"], 1.0)
        self.assertAlmostEqual(dims["matching_quality"]["w_main_min"], 1.0)
        self.assertEqual(dims["label_determinacy"]["status"], "WARN")
        self.assertLess(dims["label_determinacy"]["gap_over_tol_stats"]["max"],
                        1.0)
        self.assertIsNone(dims["subspace_validity"]["status"])
        # a large gap with reliable=False stays single_band_valid
        big = {"VBM": dict(static_gap=9e-3, reliable=False, w_main=1.0,
                           overlap=1.0)}
        p2 = semantic_precision(big, k=[0.1, 0.05, 0.0], cfg=CV)
        self.assertEqual(p2["entries"][0]["classification"],
                         "single_band_valid")
        self.assertEqual(p2["status"], "PASS")

    def test_tolerance_override_and_gap_stats(self):
        targets = {"a": dict(static_gap=2e-2, reliable=True, w_main=0.99,
                             overlap=0.99),
                   "b": dict(static_gap=1e-2, reliable=True, w_main=0.99,
                             overlap=0.99)}
        p = semantic_precision(targets, k=[0.1, 0.05, 0.0], cfg=CV)
        self.assertEqual((p["n_single_band_valid"], p["counts"]
                          ["single_band_valid"]), (2, 2))
        self.assertAlmostEqual(p["gap_stats"]["min"], 1e-2)
        self.assertAlmostEqual(p["gap_stats"]["max"], 2e-2)
        p2 = semantic_precision(targets, tol=3e-2, k=[0.1, 0.05, 0.0], cfg=CV)
        self.assertEqual(p2["counts"]["near_degenerate_subspace"], 2)

    def test_insufficient_evidence_paths(self):
        gap = {"VBM": dict(static_gap=1e-3, w_main=1.0, overlap=1.0)}
        no_spin = semantic_precision(gap, k=[0.0, 0.0, 0.0], cfg=CV,
                                     has_spin=False)
        self.assertEqual(no_spin["counts"]["insufficient_evidence"], 1)
        self.assertIn("spin operator",
                      no_spin["entries"][0]["reasons"][0])
        no_ne = semantic_precision(gap, k=[0.0, 0.0, 0.0],
                                   cfg={"system": {"time_reversal": True}})
        self.assertEqual(no_ne["counts"]["insufficient_evidence"], 1)
        no_window = semantic_precision(gap, k=[0.0, 0.0, 0.0], cfg=CV,
                                       band_window=False)
        self.assertEqual(no_window["counts"]["insufficient_evidence"], 1)
        no_gap = semantic_precision({"VBM": dict(w_main=1.0)}, k=[0.0, 0.0, 0.0],
                                    cfg=CV)
        self.assertEqual(no_gap["counts"]["insufficient_evidence"], 1)
        self.assertIn("static_gap", "; ".join(
            no_gap["entries"][0]["reasons"]))


# --------------------------------------------------------- subspace detail
class TestSubspaceDetail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = RashbaModel(alpha=0.1)
        cls.model.lattice = np.eye(3)          # needed by rashba_effective
        cls.cfg = dict(num_electrons=2,
                       kpath=[["Γ", [0.0, 0.0, 0.0]],
                              ["K", [1.0 / 3.0, 1.0 / 3.0, 0.0]]])
        cls.spin_at = staticmethod(_pauli_at)
        cls.res_semantic = run_scan(
            cls.model, cls.spin_at, cls.cfg, 1.0, [0.0], ["circ+"],
            points="K,Gamma", n_step=20, m_sp=4, pst_n=3, semantic=True)
        cls.res_plain = run_scan(
            cls.model, cls.spin_at, cls.cfg, 1.0, [0.0], ["circ+"],
            points="K,Gamma", n_step=20, m_sp=4, pst_n=3)

    def test_rashba_subspace_quantities(self):
        det = subspace_detail(self.model, self.spin_at, self.cfg,
                              [0.05, 0.03, 0.0], 1.0, 0.0, "circ+", (0, 1),
                              n_step=20, m_sp=4)
        self.assertIn(det["status"], {"PASS", "WARN", "NOT_VALIDATED"})
        for key in ("Ebar_weighted", "Ebar_unweighted", "completeness",
                    "overlap_min", "w_main_mean", "w_sum_mean",
                    "spin_trace_norm", "micromotion_mean"):
            self.assertTrue(np.isfinite(det[key]), key)
        self.assertLessEqual(det["spin_trace_norm"], 1.0 + 1e-9)
        self.assertEqual(len(det["spin_trace"]), 3)
        self.assertAlmostEqual(det["completeness"], 1.0, delta=1e-8)
        # opposite-spin partners: the gauge-invariant subspace spin vanishes
        self.assertLess(det["spin_trace_norm"], 1e-8)
        self.assertEqual(len(det["splittings"]), 1)
        self.assertAlmostEqual(det["splittings"][0]["dEbar_meV"],
                               det["static_spread_ev"] * 1e3, delta=1e-9)

    def test_symmetry_forced_flags_at_gamma(self):
        """With TRS declared, Gamma's exact degeneracy is symmetry-forced."""
        det = subspace_detail(self.model, self.spin_at, self.cfg,
                              [0.0, 0.0, 0.0], 1.0, 0.0, "circ+", (0, 1),
                              n_step=20, m_sp=4, time_reversal=True)
        self.assertTrue(det["trim"])
        self.assertTrue(det["symmetry_forced_degeneracy"])
        self.assertTrue(det["residual_is_numerical"])
        self.assertEqual(det["splitting_interpretation"],
                         "numerical_residual")
        self.assertEqual(det["status"], "WARN")
        self.assertTrue(any("残差" in n for n in det["notes"]))
        # same point without TRS information: no symmetry claim, only the
        # projection is judged
        det2 = subspace_detail(self.model, self.spin_at, self.cfg,
                               [0.0, 0.0, 0.0], 1.0, 0.0, "circ+", (0, 1),
                               n_step=20, m_sp=4)
        self.assertFalse(det2["symmetry_forced_degeneracy"])

    def test_needs_two_bands(self):
        det = subspace_detail(self.model, self.spin_at, self.cfg,
                              [0.05, 0.03, 0.0], 1.0, 0.0, "circ+", (0,),
                              n_step=20, m_sp=4)
        self.assertEqual(det["status"], "NOT_APPLICABLE")
        det2 = subspace_detail(self.model, self.spin_at, self.cfg,
                               [0.05, 0.03, 0.0], 1.0, 0.0, "circ+", (7, 8),
                               n_step=20, m_sp=4)
        self.assertEqual(det2["group"], [])

    # --------------------------------------------------- run_scan / save
    def test_run_scan_default_has_no_semantic_key(self):
        self.assertNotIn("semantic", self.res_plain)
        for key in ("alpha", "delta_spin", "pst", "static", "points"):
            self.assertIn(key, self.res_plain)

    def test_run_scan_semantic_block(self):
        res = self.res_semantic
        self.assertIn("semantic", res)
        for key in ("hw", "gammas", "pols", "points", "static", "alpha",
                    "delta_spin", "pst"):
            self.assertIn(key, res)
        sem = res["semantic"]
        for key in ("overall", "points", "criterion", "criterion_source",
                    "subspace_criterion", "unusable", "tol_meV", "dimensions",
                    "classes", "availability_legend", "groups"):
            self.assertIn(key, sem)
        # K has a 94 meV gap (single-band-valid), Gamma is degenerate
        k_prec = sem["points"]["K"]["g0_circ+"]["precision"]
        g_prec = sem["points"]["Γ"]["g0_circ+"]["precision"]
        self.assertEqual(k_prec["counts"]["single_band_valid"], 2)
        self.assertEqual(g_prec["counts"]["near_degenerate_subspace"], 2)
        self.assertEqual(sem["points"]["K"]["g0_circ+"]["subspaces"]
                         ["valence_pair"]["status"], "WARN")
        self.assertEqual(sem["points"]["K"]["g0_circ+"]["subspaces"]
                         ["conduction_pair"]["status"], "NOT_APPLICABLE")
        dims = sem["dimensions"]
        self.assertIn(dims["matching_quality"]["status"], {"PASS", "WARN",
                                                           "NEEDS_INPUT"})
        self.assertEqual(dims["label_determinacy"]["status"], "WARN")
        self.assertIn(dims["subspace_validity"]["status"],
                      {"PASS", "WARN", "NOT_VALIDATED", "NOT_APPLICABLE"})
        self.assertTrue(any("引用级别" in u for u in sem["unusable"]))
        json.dumps(res)                       # nothing non-serialisable leaks

    def test_save_writes_semantic_report_and_keeps_json_keys(self):
        with tempfile.TemporaryDirectory() as td:
            out = save(self.res_semantic, td)
            self.assertTrue(os.path.exists(out["semantic_md"]))
            for name in ("soc_scan.json", "soc_scan.csv", "soc_scan.png"):
                self.assertTrue(os.path.exists(os.path.join(td, name)))
            with open(out["json"], encoding="utf-8") as f:
                payload = json.load(f)
            for key in ("hw", "gammas", "pols", "points", "static", "alpha",
                        "delta_spin", "pst", "semantic"):
                self.assertIn(key, payload)
            with open(out["semantic_md"], encoding="utf-8") as f:
                text = f.read()
            for needle in ("不可用", "outputs/", "single_band_valid",
                           "matching_quality", "label_determinacy",
                           "subspace_validity", "结论可用性", "Kramers"):
                self.assertIn(needle, text)

    def test_save_without_semantic_keeps_the_old_return(self):
        with tempfile.TemporaryDirectory() as td:
            out = save(self.res_plain, td)
            self.assertEqual(sorted(out), ["csv", "figure", "json"])


@unittest.skipUnless(os.path.exists(os.path.join(PT_DIR, "Pt.chk"))
                     and os.path.exists(PT_CFG),
                     "Pt tutorial data not available")
class TestPtRealData(unittest.TestCase):
    """Gated real-data run: Pt is PT-symmetric, so Kramers degeneracy is forced."""

    @classmethod
    def setUpClass(cls):
        from floquet_soc.cli import build_model, load_config
        cls.cfg = load_config(PT_CFG)
        cls.model = build_model(cls.cfg)

    def test_static_gaps_vanish_at_high_symmetry_points(self):
        ne = self.cfg["num_electrons"]
        for k in ([0.0, 0.0, 0.0], [0.5, 0.0, 0.5], [0.5, 0.25, 0.75]):
            targets = _static_gap_targets(self.model, k, ne)
            self.assertEqual(len(targets), 4)
            for name, entry in targets.items():
                self.assertLess(entry["static_gap"], 1e-8,
                                f"{k} {name} gap {entry['static_gap']:.2e} eV")
            p = semantic_precision(targets, k=k, cfg=self.cfg)
            self.assertEqual(p["counts"]["symmetry_forced_exact"], 4,
                             f"{k}: {p['counts']}")
            self.assertEqual(p["counts"]["single_band_valid"], 0)
            self.assertEqual(p["dimensions"]["matching_quality"]["status"],
                             "PASS")
            self.assertEqual(p["dimensions"]["label_determinacy"]["status"],
                             "WARN")

    def test_spin_projected_status_and_finiteness(self):
        from floquet_soc.core.spin_operator import load_spin_for_model
        spin = load_spin_for_model(self.cfg, self.model)
        out = decompose(cfg_on=self.cfg, model_on=self.model,
                        kpts=[[0.02, 0.0, 0.02]], spin_ops=spin["spin_at_k"],
                        num_electrons=self.cfg["num_electrons"])
        self.assertEqual(out["method"], "spin_projected")
        self.assertIn(out["status"], {"OK", "WARN", "NOT_VALIDATED"})
        metrics = out["soc_matrix_metrics"]
        for key in ("max_asym", "max_abs_scalar", "max_abs_soc",
                    "reconstruction_error"):
            self.assertTrue(np.isfinite(metrics[key]), key)
        self.assertLess(metrics["max_asym"], 1e-10)
        self.assertLess(metrics["reconstruction_error"], 1e-10)
        json.dumps(out)

    def test_single_k_spin_projected_matches_decompose(self):
        from floquet_soc.core.spin_operator import load_spin_for_model
        spin = load_spin_for_model(self.cfg, self.model)
        res = spin_projected_split(self.model, spin["spin_at_k"],
                                   [0.05, 0.0, 0.0], axis=2)
        self.assertIn(res["status"], {"OK", "WARN", "NOT_VALIDATED"})
        self.assertEqual(len(res["spin_eigenvalues"]), self.model.nw)
        self.assertTrue(all(np.isfinite(res["spin_eigenvalues"])))
        rec = (res["matrices"]["H_scalar"] + res["matrices"]["H_soc"]
               - res["matrices"]["H"])
        self.assertLess(float(np.max(np.abs(rec))), 1e-10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
