# -*- coding: utf-8 -*-
"""Tests for the physics-reliability remediation (input audit, validity
criteria, tracked Floquet identity, tiered gap scan).

They use a miniature synthetic Wannier90 dataset so they run anywhere.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from floquet_soc.core.input_validation import (audit_wout,
                                               compare_wsvec_modes,
                                               inspect_wannier_input)
from floquet_soc.core.model_factory import build_model
from floquet_soc.core.wannier import write_hr
from floquet_soc.drives.peierls import Drive
from floquet_soc.solvers.continuity import (classify_floquet_modes,
                                            match_states, track_states)
from floquet_soc.solvers.validity import (ValidityThresholds,
                                          build_validity_report,
                                          photon_resonance_diagnostics)
from floquet_soc.workflows.field_gaps import (describe_polarizations,
                                              effective_hr_cached,
                                              evaluate_fourier_bands,
                                              fractional_grid,
                                              run_field_gap_scan,
                                              static_hr, tiered_grid_scan)


# ------------------------------------------------------------------ toy files
def _write_toy(tmp_path, name="toy", spinors=True, kpoints="0 0 0",
               num_electrons=1):
    a = 10.0
    A = np.array([[0.12, 0.18 + 0.06j], [0.09 - 0.04j, -0.11]])
    B = np.array([[-0.08, 0.05 - 0.09j], [0.11 + 0.03j, 0.09]])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0],
                  [0, 1, 0], [0, -1, 0]])
    H = np.zeros((5, 2, 2), complex)
    H[0] = np.diag([0.25, -0.35])
    H[1], H[2] = A, A.conj().T
    H[3], H[4] = B, B.conj().T
    deg = np.array([1, 2, 2, 1, 1], int)
    hr_path = tmp_path / f"{name}_hr.dat"
    write_hr(str(hr_path), 2, R, deg, H, decimals=15)
    win_path = tmp_path / f"{name}.win"
    win_path.write_text(
        "num_wann = 2\nnum_bands = 2\n"
        + ("spinors = .true.\n" if spinors else "")
        + "begin unit_cell_cart\nAngstrom\n"
        f"{a} 0 0\n0 {a} 0\n0 0 {a}\nend unit_cell_cart\n"
        f"begin kpoints\n{kpoints}\nend kpoints\n", encoding="utf-8")
    cen_path = tmp_path / f"{name}_centres.xyz"
    cen_path.write_text("2\ncentres\nX 0.0 0.0 0.0\nX 1.0 0.5 0.0\n",
                        encoding="utf-8")
    cfg = {
        "name": "ToyRemediation", "kind": "wannier90",
        "files": {"win": str(win_path), "hr": str(hr_path),
                  "centres": str(cen_path)},
        "num_electrons": num_electrons,
        "kpath": [["G", [0.0, 0.0, 0.0]], ["X", [0.5, 0.0, 0.0]]],
        "nk_seg": 3,
        "band_window": [-2.5, 2.5],
        "drive": {"hw": 2.0, "gamma": 0.9, "polarization": "circular",
                  "sign": -1},
        "numerics": {"n_step": 16, "pmax": 3, "m_sp": 4},
    }
    return cfg


def _drive(cfg, model):
    return Drive.from_config(cfg["drive"], a_ref=model.a_ref)


# ------------------------------------------------------------ §3 input audit
class TestInputValidation:

    def test_soc_occupancy_not_divided_by_two(self, tmp_path):
        cfg = _write_toy(tmp_path)
        model = build_model(cfg)
        rep = inspect_wannier_input(cfg, model)
        assert rep["schema"] == "floquet_soc.input_validation/1"
        assert rep["spinors"] is True
        occ = rep["occupancy"]
        assert occ["num_electrons"] == 1
        assert occ["n_occupied_bands"] == 1
        assert occ["divided_by_two"] is False
        assert rep["lattice"]["volume_ang3"] == pytest.approx(1000.0)
        codes = {i["code"] for i in rep["issues"]}
        assert "WOUT_MISSING" in codes          # no .wout next to the .win
        assert rep["status"] in ("complete", "complete_with_warnings")
        assert not any(i["severity"] == "error" for i in rep["issues"])

    def test_undeclared_spinors_and_missing_gamma_are_flagged(self, tmp_path):
        cfg = _write_toy(tmp_path, name="bad", spinors=False,
                         kpoints="0.25 0.25 0.0")
        rep = inspect_wannier_input(cfg)
        codes = {i["code"] for i in rep["issues"]}
        assert "SPINORS_UNDECLARED" in codes
        assert "KMESH_NO_GAMMA" in codes
        assert rep["kmesh"]["has_gamma"] is False

    def test_wout_convergence_records(self, tmp_path):
        bad = tmp_path / "bad.wout"
        bad.write_text(
            "Disentanglement convergence criteria not satisfied\n"
            "WANNIERISE\n"
            "Maximum number of WF iterations reached\n", encoding="utf-8")
        rep = audit_wout(str(bad))
        assert rep["found"] is True
        assert rep["disentanglement"]["converged"] is False
        assert rep["localisation"]["converged"] is False

        good = tmp_path / "good.wout"
        good.write_text(
            "Disentanglement: Extraction of optimally-connected subspace "
            "converged\n"
            "WANNIERISE\n"
            "Final total spread Omega Total = 12.345678\n", encoding="utf-8")
        rep = audit_wout(str(good))
        assert rep["disentanglement"]["converged"] is True
        assert rep["localisation"]["converged"] is True
        assert rep["localisation"]["omega_total"] == pytest.approx(12.345678)

        # issues are raised on the input audit when the wout is unconverged
        cfg = _write_toy(tmp_path)
        cfg["files"]["wout"] = str(bad)
        rep = inspect_wannier_input(cfg)
        codes = {i["code"] for i in rep["issues"]}
        assert "WOUT_DISENTANGLEMENT_UNCONVERGED" in codes
        assert "WOUT_LOCALISATION_UNCONVERGED" in codes

    def test_wsvec_comparison_not_applicable_without_file(self, tmp_path):
        cfg = _write_toy(tmp_path)
        res = compare_wsvec_modes(cfg, [[0.0, 0.0, 0.0]])
        assert res["status"] == "NOT_APPLICABLE"


# --------------------------------------------------------- §4 validity rules
class TestValidityCriteria:

    def test_thresholds_roundtrip_and_unknown_rejected(self):
        th = ValidityThresholds()
        d = th.to_dict()
        assert ValidityThresholds.from_dict(d) == th
        with pytest.raises(ValueError):
            ValidityThresholds.from_dict({"not_a_threshold": 1.0})
        th2 = ValidityThresholds.from_dict({"bessel_tail_warn": 1e-4})
        assert th2.bessel_tail_warn == 1e-4
        assert th2.bessel_tail_fail == th.bessel_tail_fail

    def test_report_without_measurements_is_not_validated(self):
        rep = build_validity_report()
        assert rep["schema"] == "floquet_soc.physics_validity/1"
        assert rep["physics_status"] == "NOT_VALIDATED"
        assert rep["physics_valid"] is False
        for name in ("harmonic_truncation", "photon_resonance",
                     "high_frequency_expansion", "k_mesh_discretization",
                     "wannier_interpolation"):
            assert rep["components"][name]["status"] == "NOT_EVALUATED"

    def test_harmonic_convergence_alone_is_not_evidence(self):
        rep = build_validity_report(
            bessel={"truncation_residual": 0.002,
                    "truncation_residual_actual": 0.002},
            pmax_eigen_diff_ev=1e-5,
            kgrid_gap_diff_ev=1e-4,
            wannier_diff_ev=1e-5)
        comps = rep["components"]
        assert comps["harmonic_truncation"]["status"] == "WARN"
        assert comps["k_mesh_discretization"]["status"] == "PASS"
        assert comps["high_frequency_expansion"]["status"] == "NOT_EVALUATED"
        assert "NOT" in comps["harmonic_truncation"]["note"]
        assert rep["physics_status"] == "NOT_VALIDATED"

    def test_harmonic_failure_fails_overall(self):
        rep = build_validity_report(
            bessel={"truncation_residual": 0.05,
                    "truncation_residual_actual": 0.05},
            pmax_eigen_diff_ev=1e-5)
        assert rep["components"]["harmonic_truncation"]["status"] == "FAIL"
        assert rep["physics_status"] == "NOT_VALIDATED"

    def test_photon_resonance_uses_time_averaged_basis(self, tmp_path):
        cfg = _write_toy(tmp_path)
        model = build_model(cfg)
        drive = _drive(cfg, model)
        res = photon_resonance_diagnostics(
            model, drive, [0.25, 0.0, 0.0], n_occ=1,
            thresholds=ValidityThresholds(), pmax=3)
        assert res["reference_basis"] == "eigenbasis of time-averaged H_0(k)"
        assert res["status"] in ("STRONG_RESONANCE", "NEAR_DEGENERATE",
                                 "NO_STRONG_RESONANCE")
        assert isinstance(res["resonance_valid"], bool)
        assert res["p_range"] == [-3, 3]
        assert res["n_strong_resonance_channels"] >= 0


# ------------------------------------------------ §5 Floquet state identity
class TestStateTracking:

    def test_match_states_flags_ambiguous_pair(self):
        prev = np.eye(2, dtype=complex)
        ang = 0.45
        cur = np.array([[0.9, 0.9],
                        [ang, -ang]], complex)   # nearly equal |first row|
        res = match_states(prev, cur, min_overlap=0.5, margin=0.05)
        assert res["status"] == "BAND_TRACKING_AMBIGUOUS"
        assert res["ambiguous_states"] == [1, 2]
        assert res["duplicate_matches"] == []
        assert sorted(res["perm"].tolist()) == [0, 1]

    def test_duplicate_columns_detected_and_repaired(self):
        from floquet_soc.solvers.continuity import (_duplicate_entries,
                                                    _repair_perm)
        M = np.array([[0.9, 0.1, 0.0],
                      [0.8, 0.7, 0.1],
                      [0.0, 0.1, 0.9]])
        bad = np.array([0, 0, 2])
        dups = _duplicate_entries(bad, 3)
        assert dups and dups[0]["reason"] == "duplicate_column"
        fixed = _repair_perm(bad, M, 3)
        assert sorted(fixed.tolist()) == [0, 1, 2]
        assert fixed[1] == 1
        # the public matcher always returns a bijection
        rng = np.random.default_rng(4)
        Q, _ = np.linalg.qr(rng.normal(size=(4, 4))
                            + 1j * rng.normal(size=(4, 4)))
        res = match_states(np.eye(4, dtype=complex), Q)
        assert sorted(res["perm"].tolist()) == [0, 1, 2, 3]
        assert res["duplicate_matches"] == []
        assert res["duplicates_repaired"] is False

    def test_degenerate_multiplet_matched_as_subspace(self):
        c, s = 0.6, 0.8
        prev = np.eye(3, dtype=complex)
        cur = np.array([[c, -s, 0.0],
                        [s, c, 0.0],
                        [0.0, 0.0, 1.0]], complex)
        res = match_states(prev, cur, prev_eps=[0.0, 1e-5, 1.0],
                           cur_eps=[0.0, 1e-5, 1.0],
                           degenerate_tol=1e-3)
        assert res["degenerate_states"] == [1, 2]
        subs = res["subspace_matches"]
        assert len(subs) == 1
        entry = subs[0]
        assert entry["prev_cluster"] == [1, 2]
        assert entry["dimension_match"] is True
        assert entry["subspace_min_singular_value"] > 0.999
        assert res["status"] == "OK"
        # the multiplet's individual margin is not a meaningful diagnostic
        assert np.isnan(res["margin"][0]) and np.isnan(res["margin"][1])

    def test_track_states_reports_ambiguity_per_point(self):
        e0 = np.eye(2, dtype=complex)
        eps0 = np.array([0.0, 1.0])
        e1 = np.array([[0.9, 0.9], [0.45, -0.45]], complex)
        eps1 = np.array([0.0, 1.0])
        modes = [dict(eps_u=eps0, Ebar=eps0, evec=e0),
                 dict(eps_u=eps1, Ebar=eps1, evec=e1)]
        tr = track_states(modes, hw=2.0)
        assert tr["status"] == "BAND_TRACKING_AMBIGUOUS"
        assert bool(tr["ambiguous"][1]) is True
        assert tr["ambiguous_states"][1] == [1, 2]
        assert tr["matches"][1]["status"] == "BAND_TRACKING_AMBIGUOUS"

    def test_classify_floquet_modes_parent_reference(self):
        hw = 1.0
        static = [0.0, 0.4, 0.9]
        eps = np.array([0.0, 0.4, 0.9])
        fl = dict(
            eps_u=eps,
            wspec=dict(
                ms=[-1, 0, 1],
                wm=np.ones(3),
                w_sum=np.ones(3),
                w0=np.array([0.9, 0.1, 0.05]),
                w_main=np.array([0.9, 0.9, 0.9]),
                m_dom=np.array([0, 1, 0])))
        lab = classify_floquet_modes(fl, static_eps=static, hw=hw,
                                     wmain_min=0.5, w0_min=0.25)
        # state 2 has its weight in harmonic m=1 (replica of static band 2)
        assert lab["labels"] == ["physical", "photon_replica", "physical"]
        assert lab["m_parent_harmonic"].tolist() == [0, 0, 0]
        assert lab["n_physical"] == 2 and lab["n_replica"] == 1
        assert lab["mixed_mask"].tolist() == [False, False, True]
        # perm reorders the labels to the tracked-state order
        lab2 = classify_floquet_modes(fl, perm=[1, 0, 2],
                                      static_eps=static, hw=hw)
        assert lab2["labels"][0] == "photon_replica"

    def test_track_field_continuation_toy(self, tmp_path):
        from floquet_soc.solvers.continuity import track_field_continuation
        cfg = _write_toy(tmp_path)
        model = build_model(cfg)
        drive = _drive(cfg, model)
        tr = track_field_continuation(
            model, drive, [0.25, 0.0, 0.0], n_fields=2, n_step=16, m_sp=4,
            pmax=3)
        assert tr["band_ids"].tolist() == [1, 2]
        assert tr["field_values"] == [0.0, 0.45, 0.9]
        assert tr["status"] in ("OK", "BAND_TRACKING_AMBIGUOUS")
        assert len(tr["overlaps"]) == 2
        assert np.all(tr["overlaps"] <= 1.0 + 1e-12)
        assert np.all(tr["confidence"] <= 1.0 + 1e-12)
        assert len(tr["steps"]) == 2
        assert tr["perm"].shape == (2,)
        # tracked state energies continue the static reference; the first
        # column is never re-sorted by folded quasienergy
        assert np.all(np.diff(tr["static_eps"]) > 0)
        assert tr["Ebar"][0] < tr["Ebar"][1]
        assert "note" in tr and "never re-sorted" in tr["note"]


# --------------------------------------------- §6/§7 tiered gap scan + cache
class TestFieldGapScan:

    def test_fractional_grid_and_fourier_sum(self, tmp_path):
        pts = fractional_grid(3, 3)
        assert pts.shape == (9, 3)
        assert any(np.allclose(k, [0, 0, 0]) for k in pts)
        # 2D grid stays in the kz=0 plane
        assert np.allclose(pts[:, 2], 0.0)
        pts4 = fractional_grid(2, 2, 2)
        assert pts4.shape == (8, 3)

        cfg = _write_toy(tmp_path)
        model = build_model(cfg)
        R, H = static_hr(model)
        kpts = np.array([[0, 0, 0], [0.25, 0, 0], [0.5, 0.0, 0.0],
                         [0.1, 0.3, 0.0]])
        e_fourier = evaluate_fourier_bands(R, H, kpts)
        e_model = model.static_bands(kpts)
        assert np.max(np.abs(e_fourier - e_model)) < 1e-10

    def test_effective_hr_cache_hit(self, tmp_path):
        cfg = _write_toy(tmp_path)
        model = build_model(cfg)
        drive = _drive(cfg, model)
        cache = tmp_path / "cache"
        e1 = effective_hr_cached(model, drive, 3, cache_dir=str(cache))
        e2 = effective_hr_cached(model, drive, 3, cache_dir=str(cache))
        assert e1["cached"] is False
        assert e2["cached"] is True
        assert np.max(np.abs(e1["H"] - e2["H"])) < 1e-12
        assert e1["key"] == e2["key"]
        # a different drive is a different cache entry
        cfg2 = _write_toy(tmp_path, name="toy2")
        cfg2["drive"]["hw"] = 2.5
        d2 = _drive(cfg2, model)
        e3 = effective_hr_cached(model, d2, 3, cache_dir=str(cache))
        assert e3["cached"] is False
        assert e3["key"] != e1["key"]

    def test_model_key_distinguishes_wsvec_expansion(self):
        from types import SimpleNamespace
        from floquet_soc.workflows.field_gaps import _model_key
        R = np.zeros((1, 3), int)
        H = np.ones((1, 2, 2), complex)
        base = dict(Rlist=R, HR=H, ndegen=np.ones(1),
                    lattice=np.eye(3), nw=2)
        m_off = SimpleNamespace(**base, Rlist_full=None, HR_full=None)
        m_on = SimpleNamespace(**base, Rlist_full=R.copy(),
                               HR_full=H.copy())
        m_on2 = SimpleNamespace(
            **base, Rlist_full=np.array([[0, 0, 0], [1, 0, 0]]),
            HR_full=np.stack([H[0], 0.5 * H[0]]))
        k_off, k_on, k_on2 = (_model_key(m) for m in (m_off, m_on, m_on2))
        assert k_off != k_on != k_on2
        assert k_off != k_on2
        assert k_on == _model_key(SimpleNamespace(**base, Rlist_full=R.copy(),
                                                  HR_full=H.copy()))

    def test_tiered_grid_scan_structure_and_refinement(self, tmp_path):
        cfg = _write_toy(tmp_path)
        model = build_model(cfg)
        drive = _drive(cfg, model)
        eff = effective_hr_cached(model, drive, 3,
                                  cache_dir=str(tmp_path / "cache"))
        sR, sH = static_hr(model)
        scan = tiered_grid_scan(
            eff["R"], eff["H"], 1, grids=(5, 7), local_n=5,
            refinement_rounds=1, n_refine_centers=1, candidate_gap_ev=0.05,
            converged_ev=1e-3, static_R=sR, static_H=sH)
        assert scan["status"] == "PASS"
        assert scan["finest_grid"] == 7
        assert [g["grid"][0] for g in scan["grids"]] == [5, 7]
        assert len(scan["grid_convergence"]) == 1
        gc = scan["grid_convergence"][0]
        assert gc["from_grid"] == 5 and gc["to_grid"] == 7
        assert isinstance(gc["converged"], bool)
        assert scan["refined_min_gap"] is not None
        assert scan["local_refinement"]
        cf = np.asarray(scan["local_refinement"][0]["center_final"])
        assert np.all(cf[:2] >= -0.5 - 1e-9) and np.all(cf[:2] <= 0.5 + 1e-9)
        assert "k" in scan["global_min_direct_gap"]
        assert "points" in scan["candidates"]
        assert scan["static_on_finest_grid"] is not None
        assert scan["static_gap"]["direct_gap_ev"] > 0
        assert scan["numerical_resolution_ev"] == pytest.approx(1e-3)
        assert scan["topology_status"].startswith("NOT_EVALUATED")

    def test_polarization_variants_keep_amplitude(self, tmp_path):
        cfg = _write_toy(tmp_path)
        model = build_model(cfg)
        drive = _drive(cfg, model)
        variants = describe_polarizations(drive)
        labels = [v["label"] for v in variants]
        assert labels == ["circular+", "circular-", "linear",
                          "elliptical_0.25", "elliptical_0.5",
                          "elliptical_0.75", "elliptical_1"]
        for v in variants:
            d = v["drive"]
            assert d.gamma == pytest.approx(drive.gamma)
            assert d.e_peak == pytest.approx(drive.e_peak)
        assert variants[0]["sign"] == 1 and variants[1]["sign"] == -1
        el = {v["label"]: v for v in variants}["elliptical_0.5"]
        assert el["polarization"] == "elliptical"
        assert el["ellipticity"] == pytest.approx(0.5)
        assert el["drive"].ratio == pytest.approx(0.5)

    def test_run_scan_outputs_and_status_separation(self, tmp_path):
        cfg = _write_toy(tmp_path)
        model = build_model(cfg)
        outdir = tmp_path / "scan"
        rep = run_field_gap_scan(
            cfg, model, str(outdir), grids=(5, 7), polarizations=["configured"],
            do_exact=True, exact_points=[[0.0, 0.0, 0.0]],
            exact_n_harm=1, exact_n_step=12, exact_n_fields=2,
            pmax=3, local_n=5, refinement_rounds=1,
            cache_dir=str(tmp_path / "cache"))
        files = set(os.listdir(outdir))
        assert {"gap_report.json", "field_scan.csv", "candidate_points.csv",
                "convergence.json", "validation.json",
                "scan_config.json"} <= files
        assert not any(f.endswith((".pdf", ".svg", ".in"))
                       or f.startswith("wt") for f in files)
        val = json.loads((outdir / "validation.json").read_text())
        assert val["status"] == "PASS"                 # technical execution
        assert val["physics_status"] == rep["physics_status"]
        assert val["physics_reliable"] == (
            rep["physics_status"] == "VALIDATED_NONRESONANT")
        assert val["topology_status"].startswith("NOT_EVALUATED")
        assert rep["schema"] == "floquet_soc.field_gap_scan/1"
        assert rep["model"]["n_occupied"] == 1
        assert rep["topology_status"].startswith("NOT_EVALUATED")
        assert len(rep["exact_checks"]) >= 1
        ex = rep["exact_checks"][0]
        assert ex["k"] == [0.0, 0.0, 0.0]
        assert ex["polarization_variant"] == rep["variants"][0]["label"]
        assert np.isfinite(ex["difference"]["vv_minus_exact_folded_ev"])
        assert "photon_resonance" in ex
        assert ex["status"] in ("OK", "BAND_TRACKING_AMBIGUOUS",
                                "VV_UNRELIABLE", "NOT_VALIDATED")

    def test_not_validated_still_exports_diagnostics(self, tmp_path):
        cfg = _write_toy(tmp_path)
        model = build_model(cfg)
        outdir = tmp_path / "scan_noexact"
        rep = run_field_gap_scan(
            cfg, model, str(outdir), grids=(5, 7),
            polarizations=["configured"], do_exact=False, pmax=3,
            local_n=5, refinement_rounds=1,
            cache_dir=str(tmp_path / "cache"))
        assert rep["physics_status"] == "NOT_VALIDATED"
        val = json.loads((outdir / "validation.json").read_text())
        assert val["status"] == "PASS"
        assert val["physics_reliable"] is False
        assert (outdir / "gap_report.json").is_file()
        assert json.loads((outdir / "gap_report.json").read_text())[
            "physics_status"] == "NOT_VALIDATED"


# --------------------------------------------------------- §9 acceptance
class TestAcceptanceCriteria:

    def test_zero_field_effective_model_matches_static(self, tmp_path):
        from floquet_soc.drives.peierls import peierls_fourier_components
        cfg = _write_toy(tmp_path)
        model = build_model(cfg)
        drive0 = Drive(hw=2.0, gamma=0.0, a_ref=model.a_ref,
                       polarization="circular", sign=1)
        rng = np.random.default_rng(11)
        kpts = np.column_stack([rng.random(6), rng.random(6), np.zeros(6)])
        # k-space: only p=0 survives at zero field and equals model.Hk(k)
        for k in kpts:
            hp = peierls_fourier_components(model, drive0, k, pmax=3)
            H0 = model.Hk(k)
            assert np.max(np.abs(hp[0] - H0)) < 1e-12
            for p in (-3, -2, -1, 1, 2, 3):
                assert np.max(np.abs(hp[p])) < 1e-12
        # real-space effective model at gamma=0 reproduces static bands
        eff = effective_hr_cached(model, drive0, 3,
                                  cache_dir=str(tmp_path / "cache"))
        e_eff = evaluate_fourier_bands(eff["R"], eff["H"], kpts)
        e_static = model.static_bands(kpts)
        assert np.max(np.abs(e_eff - e_static)) < 1e-10

    def test_fourier_quadrature_matches_analytic_bessel(self, tmp_path):
        from floquet_soc.drives.peierls import (peierls_Hk,
                                                peierls_fourier_components)
        cfg = _write_toy(tmp_path)
        model = build_model(cfg)
        drive = _drive(cfg, model)
        k = np.array([0.17, 0.23, 0.0])
        Hp = peierls_fourier_components(model, drive, k, pmax=4)
        T = drive.period
        ns = 512
        ts = np.arange(ns) * (T / ns)
        At = drive.A(ts)
        Ht = np.stack([peierls_Hk(model, k, A) for A in At])
        for p in range(-4, 5):
            ph = np.exp(-1j * p * drive.omega * ts)
            Hnum = (Ht * ph[:, None, None]).mean(axis=0)
            assert np.max(np.abs(Hnum - Hp[p])) < 1e-10

    def test_ambiguous_tracking_is_an_explicit_flag(self, tmp_path):
        from floquet_soc.core.model_factory import load_config
        cfg = _write_toy(tmp_path)
        cfg_path = tmp_path / "toy_config.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        loaded = load_config(str(cfg_path))
        assert loaded["drive"]["hw"] == 2.0
        # ambiguous tracking must be an explicit flag, never a silent sort
        e0 = np.eye(2, dtype=complex)
        eps = np.array([0.0, 1.0])
        e1 = np.array([[0.9, 0.9], [0.45, -0.45]], complex)
        tr = track_states([dict(eps_u=eps, Ebar=eps, evec=e0),
                           dict(eps_u=eps, Ebar=eps, evec=e1)], hw=2.0)
        assert tr["status"] == "BAND_TRACKING_AMBIGUOUS"
        # any duplicate match would also force the ambiguous status
        from floquet_soc.solvers.continuity import match_states
        res = match_states(e0, e1)
        assert sorted(res["perm"].tolist()) == [0, 1]
        assert res["duplicate_matches"] == [] or res["duplicates_repaired"]

    def test_three_failure_categories_are_distinct(self, tmp_path):
        # (i) software/technical status, (ii) physics-approximation status,
        # (iii) material topology (never evaluated here)
        cfg = _write_toy(tmp_path)
        model = build_model(cfg)
        outdir = tmp_path / "scan"
        rep = run_field_gap_scan(
            cfg, model, str(outdir), grids=(5, 7),
            polarizations=["configured"], do_exact=False, pmax=3,
            local_n=5, refinement_rounds=1,
            cache_dir=str(tmp_path / "cache"))
        val = json.loads((outdir / "validation.json").read_text())
        # (i) technical execution succeeded and files exist
        assert val["status"] == "PASS"
        # (ii) physics is unvalidated because exact checks were not run
        assert val["physics_status"] == "NOT_VALIDATED"
        assert "physics_reliable" in val and val["physics_reliable"] is False
        # (iii) no topology claim is made either way
        assert val["topology_status"].startswith("NOT_EVALUATED")
        assert rep["topology_status"].startswith("NOT_EVALUATED")
        # a material that stays gapped/metallic without a topological change
        # still exports all diagnostic files
        assert (outdir / "gap_report.json").is_file()
        # a physics approximation failure does not flip the format status
        vfail = build_validity_report(
            bessel={"truncation_residual": 0.05,
                    "truncation_residual_actual": 0.05},
            pmax_eigen_diff_ev=1e-5)
        assert vfail["physics_status"] == "NOT_VALIDATED"

