# -*- coding: utf-8 -*-
"""Streaming FHS Chern number and topology-admission regression tests.

Covers the P0-3 requirements: Haldane/Qi-Wu-Zhang, Kane-Mele, random
non-Abelian U(N) gauge transformations, coarse/fine meshes, the streaming
memory contract (rows iterator), and separation of subspace topology from
the direct/indirect gap in topology_admission.
"""
import subprocess
import sys
import types

import numpy as np
import pytest

from floquet_soc.observables.topology import (fhs_from_mesh, fhs_from_rows,
                                              mesh2d)
from floquet_soc.observables.topology_admission import (admission_check,
                                                       mesh_metrics)

SX = np.array([[0.0, 1.0], [1.0, 0.0]], complex)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], complex)
SZ = np.diag([1.0, -1.0]).astype(complex)


def _qwz(m=1.0):
    def H(k):
        kx, ky = 2 * np.pi * k[0], 2 * np.pi * k[1]
        return (np.sin(kx) * SX + np.sin(ky) * SY
                + (m + np.cos(kx) + np.cos(ky)) * SZ)
    return H


def _states(Hfn, nk, n_occ=1):
    n1, n2 = nk
    kpts = mesh2d((n1, n2))
    states = []
    for iy in range(n2):
        row = []
        for ix in range(n1):
            k = kpts[iy * n1 + ix]
            vec = np.linalg.eigh(Hfn(k))[1]
            row.append(vec[:, :n_occ].T.copy())
        states.append(row)
    return states


def _brute_chern(states):
    ny, nx = len(states), len(states[0])

    def link(a, b):
        S = b.conj() @ a.T
        return float(np.angle(np.linalg.det(S)))

    total = 0.0
    for iy in range(ny):
        for ix in range(nx):
            x = (ix + 1) % nx
            y = (iy + 1) % ny
            a = states[iy][ix]
            bx = states[iy][x]
            by = states[y][ix]
            bxy = states[y][x]
            ang = (link(a, bx) + link(bx, bxy)
                   - link(by, bxy) - link(a, by))
            total += float(np.angle(np.exp(1j * ang)))
    return total / (2 * np.pi)


def _random_states(nk, n_occ, dim, seed=0):
    n1, n2 = nk
    rng = np.random.default_rng(seed)
    states = []
    for _ in range(n2):
        row = []
        for _ in range(n1):
            G = (rng.normal(size=(dim, n_occ))
                 + 1j * rng.normal(size=(dim, n_occ)))
            Q, _ = np.linalg.qr(G)
            row.append(Q.T.copy())
        states.append(row)
    return states


class TestFHSStreaming:
    def test_haldane_qwz_sign_and_refinement(self):
        for nk in ((11, 11), (21, 21)):
            r = fhs_from_mesh(_states(_qwz(1.0), nk))
            assert abs(r["chern"] + 1.0) < 1e-8
            assert r["min_link_singular_value"] > 0.9
            assert r["max_plaquette_deg"] < 30.0
            r2 = fhs_from_mesh(_states(_qwz(-1.0), nk))
            assert abs(r2["chern"] - 1.0) < 1e-8

    def test_kane_mele_is_time_reversal_symmetric(self):
        def km(k):
            kx, ky = 2 * np.pi * k[0], 2 * np.pi * k[1]
            up = (np.sin(kx) * SX + np.sin(ky) * SY
                  + (1.0 + np.cos(kx) + np.cos(ky)) * SZ)
            dn = up.conj()
            out = np.zeros((4, 4), complex)
            out[:2, :2] = up
            out[2:, 2:] = dn
            return out

        for nk in ((11, 11), (21, 21)):
            r = fhs_from_mesh(_states(km, nk, n_occ=2))
            assert abs(r["chern"]) < 1e-8
            assert r["min_link_singular_value"] > 0.9

    def test_random_u_n_gauge_invariance_and_no_abelian_assumption(self):
        # two identical occupied copies (C = -2) mixed by a random U(2) at
        # every k point: the determinant of the link overlap is invariant.
        # two identical QWZ blocks (C = -1 each) give a two-dimensional
        # occupied subspace with C = -2; a random U(2) rotation at every k
        # must leave the determinant (hence C) unchanged.
        def H2(k):
            h = _qwz(1.0)(k)
            out = np.zeros((4, 4), complex)
            out[:2, :2] = h
            out[2:, 2:] = h
            return out

        nk = (11, 11)
        n1, n2 = nk
        base = _states(H2, nk, n_occ=2)
        rng = np.random.default_rng(3)
        states = []
        for iy in range(n2):
            row = []
            for ix in range(n1):
                G = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
                Q, _ = np.linalg.qr(G)
                row.append(Q @ base[iy][ix])
            states.append(row)
        r = fhs_from_mesh(states)
        assert abs(r["chern"] + 2.0) < 1e-8

    def test_random_states_match_bruteforce(self):
        for n_occ, dim, seed in ((1, 3, 1), (2, 4, 2), (3, 5, 3)):
            st = _random_states((7, 5), n_occ, dim, seed=seed)
            r = fhs_from_mesh(st)
            assert abs(r["chern"] - _brute_chern(st)) < 1e-9
            # orthonormal rows -> link singular values stay bounded
            assert r["min_link_singular_value"] > 0.0

    def test_streaming_rows_are_consumed_once_and_periodic(self):
        st = _states(_qwz(1.0), (11, 11))
        seen = []

        def rows():
            for row in st:
                seen.append(1)
                yield row

        r = fhs_from_rows(rows())
        assert len(seen) == 11
        assert r["n_rows"] == 11
        assert abs(r["chern"] + 1.0) < 1e-8
        assert r["plaquette_phases"].shape == (11, 11)
        # wrong row width is an error, never a silent truncation
        bad = [list(row) for row in st]
        bad[3] = bad[3][:-1]
        with pytest.raises(Exception):
            fhs_from_mesh(bad)


class TestTopologyAdmissionSeparation:
    def test_gapped_qwz_is_chern_insulator(self):
        res = admission_check(_qwz(1.0), (11, 11), 1)
        assert res["is_chern_insulator"] is True
        assert res["subspace_chern_valid"] is True
        assert abs(res["subspace_chern"] + 1.0) < 1e-8
        assert res["categories"]["insulator_gap"]["status"] == "PASS"
        assert res["categories"]["convergence"]["status"] == "PASS"
        assert res["classification"] == "Chern insulator"
        assert res["status"] == "PASS"

    def test_direct_gap_open_indirect_gap_closed_is_not_chern_insulator(self):
        # 3-band model: occupied band is the lower band of a QWZ model
        # (C = -1) plus a diagonal third band that crosses the occupied band
        # only in energy between different k points, leaving a positive
        # direct gap (0.1 eV) at every k and a negative indirect gap.
        def H(k):
            kx, ky = 2 * np.pi * k[0], 2 * np.pi * k[1]
            dz = 1.0 + np.cos(kx) + np.cos(ky)
            d = np.sqrt(np.sin(kx) ** 2 + np.sin(ky) ** 2 + dz ** 2)
            out = np.zeros((3, 3), complex)
            out[:2, :2] = (np.sin(kx) * SX + np.sin(ky) * SY + dz * SZ)
            out[2, 2] = -d + 0.1
            return out

        m = mesh_metrics(H, (11, 11), 1)
        assert m["direct_gap_ev"] > 0.0
        assert m["indirect_gap_ev"] < 0.0
        assert abs(m["chern"] + 1.0) < 1e-8
        res = admission_check(H, (11, 11), 1)
        assert res["is_chern_insulator"] is False
        assert res["subspace_chern_valid"] is True
        assert abs(res["subspace_chern"] + 1.0) < 1e-8
        assert "not a Chern insulator" in res["classification"]
        assert res["categories"]["insulator_gap"]["status"] == "FAIL"
        assert res["categories"]["subspace_topology"]["status"] == "PASS"
        assert res["checks"]["direct_gap_positive"] is True
        assert res["checks"]["indirect_gap_positive"] is False


def test_run_wanniertools_records_version_and_exit_code(tmp_path, monkeypatch):
    """run_wanniertools records version/exit code and never upgrades
    validation_status beyond NOT_VALIDATED."""
    from floquet_soc.io import wanniertools as wt

    exe = tmp_path / "fake_wt"
    exe.write_text("placeholder", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    (work / "wt.in").write_text("&TB_FILE\n/\n", encoding="utf-8")

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        proc = types.SimpleNamespace()
        if "--version" in cmd or "-v" in cmd:
            proc.stdout = "WannierTools v2.5.1 (test build)\n"
            proc.stderr = ""
            proc.returncode = 0
        else:
            proc.stdout = "finished normally\n"
            proc.stderr = ""
            proc.returncode = 0
        return proc

    monkeypatch.setattr(wt.subprocess, "run", fake_run)
    rec = wt.run_wanniertools(str(exe), str(work))
    assert rec["status"] == "RAN"
    assert rec["exit_code"] == 0
    assert rec["wt_version"] == "WannierTools v2.5.1 (test build)"
    assert rec["validation_status"] == "NOT_VALIDATED"
    assert rec["wt_in"] == "wt.in"
    assert any(c[0] and c[0][0].endswith("fake_wt") for c in calls)

    # non-zero exit is FAILED but still NOT_VALIDATED
    def fail_run(cmd, **kwargs):
        if "--version" in cmd or "-v" in cmd:
            return types.SimpleNamespace(stdout="", stderr="", returncode=2)
        return types.SimpleNamespace(stdout="boom", stderr="error",
                                     returncode=3)

    monkeypatch.setattr(wt.subprocess, "run", fail_run)
    rec2 = wt.run_wanniertools(str(exe), str(work))
    assert rec2["status"] == "FAILED"
    assert rec2["exit_code"] == 3
    assert rec2["validation_status"] == "NOT_VALIDATED"
    assert rec2["wt_version"] == "unknown"

    # missing wt.in -> NEEDS_INPUT before any solver call
    rec3 = wt.run_wanniertools(str(exe), str(tmp_path / "empty"))
    assert rec3["status"] == "NEEDS_INPUT"
    assert rec3["exit_code"] is None
