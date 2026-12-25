# -*- coding: utf-8 -*-
"""Benchmark 4 tests: Kane-Mele intrinsic-SOC model on the honeycomb lattice.

The model is two bands (spin up/down), NN kinetic hopping plus the Haldane
(NNN) intrinsic SOC plus an optional Rashba term; see
``floquet_soc/benchmarks/kane_mele.py`` for the conventions.  Here we re-derive
the analytic expectations independently of the benchmark's own report:

* Dirac-point gap ``3 sqrt3 |lambda_SO|`` (relative error < 1e-8);
* ``[H, sigma_z] = 0`` exactly for ``lambda_R = 0``, broken for
  ``lambda_R != 0``;
* ``E(k) = E(-k)``;
* gap closes at K/K' for ``lambda_SO = 0`` and opens linearly (slope 3 sqrt3,
  R^2 > 0.999) with opposite mass sign in the two valleys;
* ``gamma = 0`` Floquet run reproduces the static quasienergies and spin;
* the benchmark is registered and ``cli benchmark --which kane_mele`` exits 0.
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from floquet_soc.benchmarks import BENCHMARKS  # noqa: E402
from floquet_soc.benchmarks.kane_mele import GAP_FACTOR, MASS_FACTOR, KaneMeleModel, run  # noqa: E402
from floquet_soc.cli import main as cli_main  # noqa: E402
from floquet_soc.core.spin_operator import SPIN_HALF  # noqa: E402
from floquet_soc.core.validation import FAIL  # noqa: E402
from floquet_soc.drives.peierls import Drive  # noqa: E402
from floquet_soc.observables.floquet_spin import floquet_spin_observables  # noqa: E402
from floquet_soc.observables.spin_texture import spin_texture  # noqa: E402
from floquet_soc.solvers.evolution import floquet_modes, fold_quasienergy  # noqa: E402

TMP = os.path.join(HERE, "outputs", "_tests_bench4")
CHECKS = ("kane_mele_bulk_gap", "kane_mele_spin_conservation",
          "kane_mele_trs", "kane_mele_dirac_points",
          "kane_mele_floquet_static_recovery", "kane_mele_floquet_vs_sambe")


class TestKaneMeleModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = KaneMeleModel(t=0.10, lambda_so=0.05, lambda_r=0.0)
        cls.K = cls.m.K
        cls.Kp = cls.m.Kprime

    # ---------------------------------------------------------- interface
    def test_model_interface_matches_rashba(self):
        m = self.m
        self.assertEqual(m.nw, 2)
        self.assertEqual(m.kind, "analytic")
        self.assertEqual(np.asarray(m.lattice).shape, (3, 3))
        self.assertAlmostEqual(m.a_ref, 1.0)
        self.assertEqual(np.asarray(m.spin_ops()).shape, (3, 2, 2))
        kb = np.array([[0.1, 0.0, 0.0], [0.2, 0.3, 0.0]])
        Hb = m.Hk_batch(kb)
        self.assertEqual(Hb.shape, (2, 2, 2))
        self.assertLess(float(np.max(np.abs(Hb[1] - m.Hk(kb[1])))), 1e-14)
        self.assertEqual(m.static_bands(kb).shape, (2, 2))
        # fractional <-> cartesian round trip through the reciprocal vectors
        frac = np.array([0.21, -0.37, 0.0])
        self.assertLess(float(np.max(np.abs(
            m.kfrac(m.kcart(frac)) - frac))), 1e-12)
        # the Dirac points sit where the NN structure factor vanishes
        gam = np.sum(np.exp(1j * (m.deltas[:, :2] @ self.K[:2])))
        self.assertLess(abs(gam), 1e-12)

    def test_hk_hermitian(self):
        rng = np.random.default_rng(7)
        kpts = rng.uniform(-1.5, 1.5, size=(24, 3))
        kpts[:, 2] = 0.0
        for mr in (self.m, KaneMeleModel(lambda_r=0.02)):
            for k in np.vstack([kpts, [self.K, self.Kp]]):
                H = mr.Hk(k)
                self.assertLess(float(np.max(np.abs(H - H.conj().T))), 1e-14)
                # k-independent trace: only sigma_0 carries the kinetic term
                self.assertLess(abs(np.trace(H) - 2 * mr.d0(k)), 1e-13)

    # ------------------------------------------------------------- physics
    def test_dirac_point_gap_is_3sqrt3_lambda(self):
        lam = self.m.lambda_so
        analytic = GAP_FACTOR * abs(lam)
        for k in (self.K, self.Kp):
            gap = self.m.gap(k)
            self.assertLess(abs(gap / analytic - 1.0), 1e-8,
                            f"Delta = {gap:.12f} vs {analytic:.12f}")
            # the gap is 2 * |Dirac mass|
            self.assertLess(abs(abs(self.m.dz(k)) - MASS_FACTOR * lam), 1e-12)

    def test_gap_scales_with_lambda_so(self):
        lam = 0.037
        m = KaneMeleModel(t=self.m.t, lambda_so=lam)
        expected = GAP_FACTOR * lam
        for k in (m.K, m.Kprime):
            self.assertLess(abs(m.gap(k) / expected - 1.0), 1e-8)

    def test_spin_conservation(self):
        ktest = np.array([[0.30, 0.17, 0.0], [0.52, -0.21, 0.0], [-0.2, 0.4, 0.0]])
        for k in ktest:
            self.assertLess(self.m.spin_commutator(k), 1e-12)
            # sharp S_z: the eigenvectors of H(k) are sigma_z eigenstates
            spins = spin_texture(self.m.Hk(k), SPIN_HALF)["spins"]
            self.assertLess(float(np.max(np.abs(np.abs(spins[:, 2]) - 0.5))),
                            1e-12)
        mr = KaneMeleModel(t=self.m.t, lambda_so=self.m.lambda_so, lambda_r=1e-2)
        comm = max(mr.spin_commutator(k) for k in ktest)
        self.assertGreater(comm, 1e-3,
                           "Rashba must break S_z conservation")
        # ... and the commutator is linear in lambda_R
        mr2 = KaneMeleModel(t=self.m.t, lambda_so=self.m.lambda_so, lambda_r=2e-2)
        comm2 = max(mr2.spin_commutator(k) for k in ktest)
        self.assertLess(abs(comm2 / comm - 2.0), 1e-10)

    def test_time_reversal(self):
        kpts = np.array([[0.31, 0.22, 0.0], [0.74, -0.35, 0.0], [1.05, 0.61, 0.0]])
        for k in kpts:
            self.assertLess(float(np.max(np.abs(
                np.linalg.eigvalsh(self.m.Hk(k))
                - np.linalg.eigvalsh(self.m.Hk(-k))))), 1e-10)
            self.assertLess(abs(self.m.dz(k) + self.m.dz(-k)), 1e-13)

    def test_dirac_points_close_and_open_linearly(self):
        m0 = KaneMeleModel(t=self.m.t, lambda_so=0.0)
        self.assertLess(max(m0.gap(self.K), m0.gap(self.Kp)), 1e-10)
        lams = np.linspace(0.0, 0.05, 11)
        gaps = np.array([KaneMeleModel(t=self.m.t, lambda_so=x).gap(self.K)
                         for x in lams])
        slope, inter = np.polyfit(lams, gaps, 1)
        pred = slope * lams + inter
        r2 = 1.0 - np.sum((gaps - pred) ** 2) / np.sum((gaps - gaps.mean()) ** 2)
        self.assertGreater(r2, 0.999)
        self.assertLess(abs(slope / GAP_FACTOR - 1.0), 1e-6)
        # valley-contrasting mass
        m = KaneMeleModel(t=self.m.t, lambda_so=0.05)
        self.assertLess(m.dz(self.K) * m.dz(self.Kp), 0.0)

    # ------------------------------------------------------------- Floquet
    def test_floquet_static_recovery(self):
        m = self.m
        d0 = Drive(hw=1.0, gamma=0.0, a_ref=m.a_ref, polarization="circular")
        fl = floquet_modes(m, d0, self.K, n_step=200)
        stat = np.linalg.eigvalsh(m.Hk(self.K))
        self.assertLess(float(np.max(np.abs(
            np.sort(fl["eps"]) - np.sort(fold_quasienergy(stat, d0.hw))))),
            1e-10)
        obs = floquet_spin_observables(m, d0, self.K, SPIN_HALF, n_step=200,
                                       m_sp=12)
        static_spin = spin_texture(m.Hk(self.K), SPIN_HALF)["spins"]
        self.assertLess(float(np.max(np.abs(obs["S_bar"] - static_spin))), 1e-10)


class TestKaneMeleBenchmark(unittest.TestCase):
    def test_registered(self):
        self.assertIn("kane_mele", BENCHMARKS)
        self.assertIs(BENCHMARKS["kane_mele"], run)
        for name, fn in BENCHMARKS.items():
            self.assertTrue(callable(fn), name)

    def test_run_report_contract(self):
        res = run(outdir=None)
        rep = res["report"]
        self.assertEqual(rep.count(FAIL), 0)
        names = [c.name for c in rep.checks]
        for want in CHECKS:
            self.assertIn(want, names)
        self.assertEqual(len(res["checks"]), len(CHECKS))
        self.assertEqual([c[0] for c in res["checks"]], names)
        self.assertTrue(all(passed for _, passed, _ in res["checks"]))
        self.assertEqual(res["summary"]["PASS"], len(CHECKS))
        self.assertGreater(res["gaps"]["K"], 0.0)
        self.assertLess(abs(res["gaps"]["K"] / res["gaps"]["analytic"] - 1.0),
                        1e-8)

    def test_cli_benchmark_exit_zero(self):
        rc = cli_main(["benchmark", "--which", "kane_mele",
                       "--outdir", TMP])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.exists(os.path.join(TMP, "kane_mele",
                                                    "report.md")))
        self.assertTrue(os.path.exists(os.path.join(TMP, "kane_mele",
                                                    "benchmark_kane_mele.png")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
