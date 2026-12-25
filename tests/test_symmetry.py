# -*- coding: utf-8 -*-
"""Tests for ``floquet_soc.core.symmetry``.

Covered:
* ``find_kpairs`` keeps its historical behaviour (regression: the Wannier
  spin-operator check imports it);
* ``kramers_points`` finds the TRIM of an arbitrary k list (a 2x2x2 mesh has
  all 8 points, a 4x4 mesh only 4, a non-mesh list still works);
* ``trs_partner_deviation`` implements the **validated** criterion
  ``sorted eig S(-k) == -reverse(sorted eig S(k))``, per component -- not the
  element-wise ``E_i + E_j`` test that was the documented bug.  The
  unitary-rotation test below fails for the wrong criterion and passes for the
  right one;
* ``symmetry_breaking_report``'s PASS / WARN / NOT_VALIDATED logic, including
  "no -k partner can never be a PASS".

Note on matrix size: the T-Kramers criterion constrains the *eigenvalue
spectrum* of each spin component.  A traceless 2x2 matrix (e.g. a spin-1/2
operator) has a spectrum symmetric about zero, so the invariant is vacuous
there; the informative case -- and the one that matches a DFT/Wannier spin
operator -- has more bands, which is why the fixtures below use ``nw = 3``.
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from floquet_soc.core.symmetry import (  # noqa: E402
    find_kpairs,
    kramers_points,
    symmetry_breaking_report,
    trs_partner_deviation,
)


def _hermitian(evals, seed):
    """Hermitian matrix with the requested (generally asymmetric) spectrum."""
    rng = np.random.default_rng(seed)
    n = len(evals)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    return Q @ np.diag(np.asarray(evals, float)) @ Q.conj().T


KPERFECT = np.array([[0.0, 0.0, 0.0],
                     [0.31, 0.17, 0.0],
                     [-0.31, -0.17, 0.0],
                     [0.13, -0.42, 0.0],
                     [-0.13, 0.42, 0.0]])


def _trs_mats(nw=3, broken=False):
    """Spin matrices on ``KPERFECT`` with spec S(-k) = -spec S(k).

    ``broken=True`` replaces the odd partners by even ones (S(-k) = S(k)), which
    violates the T-Kramers relation because the spectrum is not symmetric about
    zero.
    """
    S = np.zeros((len(KPERFECT), 3, nw, nw), dtype=complex)
    # TRIM: its own partner, so the spectrum itself must be symmetric about 0
    ev_trim = np.linspace(-0.4, 0.4, nw)
    S[0] = np.array([_hermitian(ev_trim, 1),
                     _hermitian(ev_trim * 0.5, 2),
                     _hermitian(ev_trim * 0.2, 3)])
    # generic pairs: S(-k) = -S(k)
    for (i, j), seed, ev in (((1, 2), 4, (0.1, 0.5, -0.2)),
                             ((3, 4), 5, (0.7, -0.1, 0.25))):
        if nw != 3:
            ev = np.linspace(-0.5, 0.5, nw)
        S[i] = np.array([_hermitian(ev, seed),
                         _hermitian(np.asarray(ev) * 0.6, seed + 10),
                         _hermitian(np.asarray(ev) * 0.3, seed + 20)])
        S[j] = -S[i] if not broken else S[i]
    return S


class TestFindKPairsRegression(unittest.TestCase):
    """The historical API is imported by core/spin_wannier.py -- do not break."""

    def test_partner_self_and_pair(self):
        kpts = np.array([[0.0, 0.0, 0.0],
                         [0.2, 0.1, 0.0],
                         [-0.2, -0.1, 0.0]])
        self.assertEqual(find_kpairs(kpts).tolist(), [0, 2, 1])

    def test_unmatched_is_minus_one(self):
        kpts = np.array([[0.1, 0.0, 0.0], [0.3, 0.2, 0.0]])
        self.assertEqual(find_kpairs(kpts).tolist(), [-1, -1])

    def test_single_point_and_wrapping(self):
        self.assertEqual(find_kpairs([[0.0, 0.0, 0.0]]).tolist(), [0])
        # -(-0.75) = 0.75 -> same point modulo G
        self.assertEqual(find_kpairs([[-0.75, 0.0, 0.0],
                                      [0.75, 0.0, 0.0]]).tolist(), [1, 0])

    def test_tolerance(self):
        kpts = np.array([[0.0, 0.0, 0.0], [1e-5, 0.0, 0.0]])
        self.assertEqual(find_kpairs(kpts, tol=1e-8).tolist(), [0, -1])
        self.assertEqual(find_kpairs(kpts, tol=1e-3).tolist(), [0, 0])


class TestKramersPoints(unittest.TestCase):
    def test_two_by_two_by_two_grid_has_eight_trim(self):
        grid = np.array([[i / 2, j / 2, n / 2] for i in (0, 1) for j in (0, 1)
                         for n in (0, 1)], float)
        res = kramers_points(grid)
        self.assertEqual(res["n"], 8)
        self.assertEqual(int(res["mask"].sum()), 8)
        self.assertEqual(res["indices"].tolist(), list(range(8)))
        self.assertEqual(res["frac"].shape, (8, 3))
        self.assertEqual(res["labels"][0], "Γ")

    def test_four_by_four_grid_has_four_trim(self):
        grid = np.array([[i / 4, j / 4, 0.0] for i in range(4)
                         for j in range(4)])
        res = kramers_points(grid)
        self.assertEqual(res["n"], 4)
        expect = {(0.0, 0.0), (0.0, 0.5), (0.5, 0.0), (0.5, 0.5)}
        got = {(round(x, 9), round(y, 9)) for x, y, _ in res["frac"]}
        self.assertEqual(got, expect)

    def test_arbitrary_list_not_a_mesh(self):
        kpts = np.array([[0.0, 0.0, 0.0],
                         [0.5, 0.5, 0.5],
                         [0.2, 0.1, 0.0]])
        res = kramers_points(kpts)
        self.assertEqual(res["n"], 2)
        self.assertEqual(res["indices"].tolist(), [0, 1])
        self.assertEqual(res["labels"][0], "Γ")
        self.assertFalse(bool(res["mask"][2]))

    def test_no_trim(self):
        res = kramers_points(np.array([[0.2, 0.1, 0.0], [0.3, -0.4, 0.1]]))
        self.assertEqual(res["n"], 0)
        self.assertEqual(len(res["indices"]), 0)
        self.assertEqual(res["frac"].shape, (0, 3))
        self.assertEqual(res["labels"], [])

    def test_rejects_bad_shape(self):
        with self.assertRaises(ValueError):
            kramers_points(np.zeros((3, 2)))


class TestTrsPartnerDeviation(unittest.TestCase):
    def test_perfect_trs(self):
        S = _trs_mats()
        res = trs_partner_deviation(S, KPERFECT)
        self.assertEqual(res["n_pairs"], 3)          # (0,0), (1,2), (3,4)
        self.assertLess(res["max_dev"], 1e-10)
        self.assertLess(res["median_dev"], 1e-10)
        self.assertEqual(sorted(res["per_k"]), [0, 1, 2, 3, 4])
        self.assertEqual(res["worst_k"], KPERFECT[res["worst_index"]].tolist())

    def test_criterion_is_spectral_not_elementwise(self):
        """A unitary rotation in the partner preserves the *spectrum*.

        The documented bug tested ``E_i + E_j`` element-wise, which would flag
        this as symmetry breaking even though spec S(-k) = -spec S(k) holds.
        """
        S = _trs_mats()
        rng = np.random.default_rng(11)
        U, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
        S[2] = np.einsum("ij,cjk,kl->cil", U, -S[1], U.conj().T)
        element_wise = float(np.max(np.abs(S[2] + S[1])))
        self.assertGreater(element_wise, 1e-2)       # naive test would fail
        self.assertLess(trs_partner_deviation(S, KPERFECT)["max_dev"], 1e-10)

    def test_broken_trs_detected(self):
        S = _trs_mats(broken=True)
        res = trs_partner_deviation(S, KPERFECT)
        self.assertGreater(res["max_dev"], 1e-2)
        self.assertGreater(res["median_dev"], 1e-2)
        self.assertEqual(res["n_pairs"], 3)

    def test_no_partner(self):
        kpts = np.array([[0.1, 0.0, 0.0], [0.3, 0.2, 0.0]])
        res = trs_partner_deviation(_trs_mats()[:2], kpts)
        self.assertEqual(res["n_pairs"], 0)
        self.assertEqual(res["per_k"], {})
        self.assertTrue(np.isinf(res["max_dev"]))
        self.assertTrue(np.isinf(res["median_dev"]))
        self.assertIsNone(res["worst_k"])

    def test_without_kpts_is_not_measured(self):
        res = trs_partner_deviation(_trs_mats())
        self.assertEqual(res["n_pairs"], 0)
        self.assertTrue(np.isinf(res["max_dev"]))

    def test_shape_validation(self):
        with self.assertRaises(ValueError):
            trs_partner_deviation(np.zeros((4, 2, 2, 2)), KPERFECT[:4])
        S = _trs_mats()
        with self.assertRaises(ValueError):
            trs_partner_deviation(S, KPERFECT[:2])


class TestSymmetryBreakingReport(unittest.TestCase):
    def test_pass_only_with_pairs(self):
        rep = symmetry_breaking_report(_trs_mats(), KPERFECT)
        self.assertEqual(rep["status"], "PASS")
        self.assertLess(rep["max_dev"], 1e-10)
        self.assertIsNotNone(rep["kramers"])
        self.assertEqual(rep["kramers"]["n"], 1)     # only Gamma is a TRIM here
        self.assertGreaterEqual(len(rep["notes"]), 2)

    def test_warn_above_tolerance(self):
        rep = symmetry_breaking_report(_trs_mats(broken=True), KPERFECT,
                                      pass_tol=1e-2)
        self.assertEqual(rep["status"], "WARN")
        self.assertGreater(rep["max_dev"], 1e-2)
        # the tolerance is what decides PASS vs WARN
        self.assertEqual(symmetry_breaking_report(_trs_mats(broken=True),
                                                  KPERFECT,
                                                  pass_tol=10.0)["status"],
                         "PASS")

    def test_not_validated_without_pairs(self):
        kpts = np.array([[0.1, 0.0, 0.0], [0.3, 0.2, 0.0]])
        rep = symmetry_breaking_report(_trs_mats()[:2], kpts)
        self.assertEqual(rep["status"], "NOT_VALIDATED")
        self.assertNotEqual(rep["status"], "PASS")
        self.assertTrue(np.isinf(rep["max_dev"]))
        self.assertIsNone(rep["worst_k"])
        self.assertTrue(any("NOT_VALIDATED" in n for n in rep["notes"]))

    def test_not_validated_without_kpts(self):
        rep = symmetry_breaking_report(_trs_mats())
        self.assertEqual(rep["status"], "NOT_VALIDATED")
        self.assertIsNone(rep["kramers"])
        self.assertEqual(rep["n_pairs"], 0)

    def test_payload_is_json_serialisable(self):
        import json
        rep = symmetry_breaking_report(_trs_mats(), KPERFECT)
        rep_json = dict(rep)
        rep_json.pop("kramers")                 # numpy arrays inside
        json.dumps(rep_json)                    # must not raise
        self.assertEqual(set(rep) >= {"status", "kramers", "max_dev",
                                      "median_dev", "worst_k", "notes"}, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
