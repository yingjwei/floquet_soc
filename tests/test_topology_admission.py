# -*- coding: utf-8 -*-
"""Tests for the topology admission gate (fixed-rank subspace checks)."""
import numpy as np

from floquet_soc.observables.topology_admission import (admission_check,
                                                        mesh_metrics)

PAULI = [np.array([[0, 1], [1, 0]], complex),
         np.array([[0, -1j], [1j, 0]], complex),
         np.array([[1, 0], [0, -1]], complex)]


def _qi_wu_zhang(k, m=-1.0):
    """Qi-Wu-Zhang Chern insulator: C = +1 for -2 < m < 0 on the lattice."""
    kx, ky = 2 * np.pi * np.asarray(k, float)[:2]
    d = np.array([np.sin(kx), np.sin(ky),
                  m + np.cos(kx) + np.cos(ky)])
    return sum(d[i] * PAULI[i] for i in range(3))


def test_qwz_chern_and_admission_pass():
    Hfn = lambda k: _qi_wu_zhang(k, m=-1.0)
    m = mesh_metrics(Hfn, (15, 15), 1)
    assert abs(abs(m["chern"]) - 1.0) < 1e-6
    assert m["direct_gap_ev"] > 0.1
    assert m["min_link_singular_value"] > 0.9
    res = admission_check(Hfn, (15, 15), 1)
    assert res["status"] == "PASS"
    assert all(res["checks"].values())


def test_trivial_phase_has_zero_chern():
    Hfn = lambda k: _qi_wu_zhang(k, m=3.0)
    m = mesh_metrics(Hfn, (11, 11), 1)
    assert abs(m["chern"]) < 1e-6
    res = admission_check(Hfn, (11, 11), 1)
    assert res["status"] == "PASS"


def test_coarse_mesh_fails_fhs_or_grid_stability():
    Hfn = lambda k: _qi_wu_zhang(k, m=-1.0)
    res = admission_check(Hfn, (3, 3), 1)
    assert res["status"] != "PASS"
    assert (not res["checks"]["fhs_link_singular_values_ok"]
            or not res["checks"]["grid_stable_chern"])
