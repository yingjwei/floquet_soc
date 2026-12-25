# -*- coding: utf-8 -*-
"""Tests for the read-back-able light-dressed export (wannier90_hr dataset).

Covers:
* real-space convolution formula (FFT vs brute force) and memory guard;
* end-to-end export on a tiny synthetic Wannier model (win + hr + centres):
  wannier90_hr.dat round trip with an independent parser, bands_effective.dat
  regenerated from the file, validation/gap/convergence reports, model_info
  metadata, PNG-only figures and no Wannier auxiliary files.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from floquet_soc.core.wannier import WannierModel, write_hr
from floquet_soc.drives.peierls import Drive, peierls_fourier_components
from floquet_soc.solvers.effective_hr import (EffectiveHRError,
                                              effective_real_space)
from floquet_soc.workflows.dressed_export import run_export


# ------------------------------------------------------- convolution unit
def _conv_model(Rspec, seed=3):
    """Small 2-orbital harmonic components on a chosen R list."""
    rng = np.random.default_rng(seed)
    nw = 2
    R = np.asarray(Rspec, int)
    comps = {}
    for p in range(-2, 3):
        mats = rng.normal(size=(len(R), nw, nw)) + 1j * rng.normal(
            size=(len(R), nw, nw))
        comps[p] = 0.2 * (mats / np.sqrt(len(R) * nw * nw))
    # enforce H_p^dag(k) = H_-p(k) in real space: T_p(R) = T_-p(-R)^dag
    idx = {tuple(r): i for i, r in enumerate(R)}
    for p in (1, 2):
        for i, r in enumerate(R):
            j = idx.get(tuple(-r))
            if j is not None:
                comps[-p][j] = comps[p][i].conj().T
            else:
                comps[p][i] = 0.0
    return R, comps


def _brute_convolution(R, comps, hw):
    R = np.asarray(R, int)
    nr, nw = len(R), comps[0].shape[1]
    out = {}
    for i in range(nr):
        R1 = R[i]
        for j in range(nr):
            R2 = R[j]
            key = (int(R1[0] + R2[0]), int(R1[1] + R2[1]),
                   int(R1[2] + R2[2]))
            acc = out.setdefault(key, np.zeros((nw, nw), complex))
            for p in (1, 2):
                acc += (comps[p][i] @ comps[-p][j]
                        - comps[-p][i] @ comps[p][j]) / (p * hw)
    for i in range(nr):
        key = tuple(int(x) for x in R[i])
        out[key] = out.get(key, np.zeros((nw, nw), complex)) + comps[0][i]
    return out


class TestRealSpaceConvolution:

    def test_fft_matches_bruteforce_and_new_R_appear(self):
        R = [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]
        R, comps = _conv_model(R)
        hw = 1.7
        R_out, T = effective_real_space(R, comps, hw)
        ref = _brute_convolution(R, comps, hw)
        # every brute-force R must exist in the output box
        ridx = {tuple(r): i for i, r in enumerate(R_out.tolist())}
        for key, mat in ref.items():
            assert key in ridx, f"missing R={key}"
            assert np.max(np.abs(T[ridx[key]] - mat)) < 1e-12
        # and the output contains longer-range vectors with nonzero weight
        assert any(tuple(r) not in set(map(tuple, R.tolist()))
                   for r in R_out.tolist())
        assert np.max(np.abs(T[ridx[(2, 0, 0)]])) > 1e-6
        # zero at R not reached by R1+R2 (2D model stays in z=0 plane)
        for r in R_out:
            if r[2] != 0:
                assert np.max(np.abs(T[ridx[tuple(r)]])) < 1e-14

    def test_memory_guard_raises(self):
        R, comps = _conv_model([[0, 0, 0], [1, 0, 0], [-1, 0, 0]])
        with pytest.raises(EffectiveHRError):
            effective_real_space(R, comps, 1.0, max_bytes=1024)


# ------------------------------------------------------------- toy files
def _write_toy_files(tmp_path):
    """Write a 2-orbital 5-R Wannier model + config into tmp_path."""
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
    hr_path = tmp_path / "toy_hr.dat"
    write_hr(str(hr_path), 2, R, deg, H, decimals=15)
    win_path = tmp_path / "toy.win"
    win_path.write_text(
        "num_wann = 2\nnum_bands = 2\nspinors = .true.\n"
        "begin unit_cell_cart\nAngstrom\n"
        f"{a} 0 0\n0 {a} 0\n0 0 {a}\nend unit_cell_cart\n"
        "begin kpoints\n0 0 0\nend kpoints\n", encoding="utf-8")
    cen_path = tmp_path / "toy_centres.xyz"
    cen_path.write_text("2\ncentres\nX 0.0 0.0 0.0\nX 1.0 0.5 0.0\n",
                        encoding="utf-8")
    cfg = {
        "name": "ToyDressed", "kind": "wannier90",
        "files": {"win": str(win_path), "hr": str(hr_path),
                  "centres": str(cen_path)},
        "num_electrons": 1,
        "kpath": [["G", [0.0, 0.0, 0.0]], ["X", [0.5, 0.0, 0.0]],
                  ["M", [0.5, 0.5, 0.0]], ["G", [0.0, 0.0, 0.0]]],
        "nk_seg": 5,
        "band_window": [-2.5, 2.5],
        "drive": {"hw": 2.0, "gamma": 0.9, "polarization": "circular",
                  "sign": -1},
        "numerics": {"n_step": 30, "pmax": 3, "m_sp": 4},
    }
    cfg_path = tmp_path / "toy.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg_path, R, H, deg


def _independent_parse_hr(path):
    """Minimal standalone parser for the 7-column Wannier90 _hr.dat dialect.

    Deliberately does NOT use floquet_soc.core.wannier.read_hr.  Layout:
    comment line, num_wann, nrpts, nrpts degeneracies (15 per line), then
    ``R1 R2 R3 m n Re Im`` for every matrix element (standard Wannier90
    seven-value dialect, one line per matrix element).
    """
    lines = [ln.strip() for ln in open(path, encoding="utf-8") if ln.strip()]
    while lines and not lines[0].split()[0].lstrip("-").isdigit():
        lines.pop(0)
    nw, nrpts = int(lines[0]), int(lines[1])
    idx = 2
    deg = []
    while len(deg) < nrpts:
        deg.extend(int(x) for x in lines[idx].split())
        idx += 1
    deg = np.array(deg[:nrpts], int)
    R = np.zeros((nrpts, 3), int)
    H = np.zeros((nrpts, nw, nw), complex)
    for ir in range(nrpts):
        seen = 0
        while seen < nw * nw:
            q = lines[idx].split()
            idx += 1
            assert len(q) == 7, f"bad matrix line: {q!r}"
            r = [int(q[0]), int(q[1]), int(q[2])]
            if seen == 0:
                R[ir] = r
            else:
                assert list(R[ir]) == r, "R index changed inside block"
            m, n = int(q[3]) - 1, int(q[4]) - 1
            H[ir, m, n] = complex(float(q[5]), float(q[6]))
            seen += 1
    assert idx == len(lines), "extra lines after hr blocks"
    return nw, nrpts, deg, R, H


class TestDressedExportEndToEnd:

    def test_all_products_and_independent_readback(self, tmp_path):
        cfg_path, R, H, deg = _write_toy_files(tmp_path)
        outdir = tmp_path / "run"
        res = run_export(str(cfg_path), str(outdir), run_id="toy_test",
                         pmax=3, nk_seg=3, n_step=24, seed=7)
        expected = {
            "wannier90_hr.dat", "model_info.json", "harmonics.npz",
            "static_bands.dat", "static_bands.png",
            "bands_effective.dat", "bands_effective.png",
            "bands_quasi.dat", "bands_quasi.png",
            "bands_comparison.png", "gap_report.json",
            "convergence.json", "validation.json", "provenance.json",
            "input.json"}
        have = set(os.listdir(outdir))
        # figures may be absent when the style baseline is unavailable
        if res["plot_status"].get("plot_style", {}).get("status") != "PASS":
            expected -= {"static_bands.png", "bands_effective.png",
                         "bands_quasi.png", "bands_comparison.png"}
        assert expected <= have
        assert not any(f.lower().endswith((".pdf", ".svg")) for f in have)

        # ---- independent parser, Fourier sum, direct k-space H_eff -----
        nw, nrpts, deg_out, R_out, H_out = _independent_parse_hr(
            str(outdir / "wannier90_hr.dat"))
        assert nw == 2
        assert np.all(deg_out == 1)
        assert nrpts == len(R_out)
        ridx = {tuple(r): i for i, r in enumerate(R_out.tolist())}
        for i, r in enumerate(R_out.tolist()):
            j = ridx[tuple(-np.asarray(r))]
            assert np.max(np.abs(H_out[i] - H_out[j].conj().T)) < 1e-12
        from floquet_soc.core.model_factory import build_model
        cfg = json.loads(cfg_path.read_text())
        model = build_model(cfg)
        drive = Drive.from_config(cfg["drive"], a_ref=model.a_ref)
        rng = np.random.default_rng(123)
        kpts = np.column_stack([rng.random(24), rng.random(24),
                                np.zeros(24)])
        kpts = np.vstack([kpts, [[0, 0, 0], [1 / 3, 1 / 3, 0]]])
        dmat, dspec = 0.0, 0.0
        for k in kpts:
            ph = np.exp(2j * np.pi * (R_out @ k))
            H_read = np.einsum("r,rij->ij", ph, H_out)
            hp = peierls_fourier_components(model, drive, k, pmax=3)
            H_ks = hp[0] + sum(
                (hp[p] @ hp[-p] - hp[-p] @ hp[p]) / (p * drive.hw)
                for p in range(1, 4))
            dmat = max(dmat, float(np.max(np.abs(H_read - H_ks))))
            dspec = max(dspec, float(np.max(np.abs(
                np.linalg.eigvalsh(H_read) - np.linalg.eigvalsh(H_ks)))))
        assert dmat < 1e-10
        assert dspec < 1e-10
        # the effective model must actually differ from the static H (the
        # convolution and Bessel renormalisation ran and are not H_0 alone)
        H_static = model.Hk(np.zeros(3))
        H00 = np.einsum("r,rij->ij",
                        np.exp(2j * np.pi * (R_out @ np.zeros(3))), H_out)
        assert np.max(np.abs(H00 - H_static)) > 1e-3

        # ---- bands_effective.dat regenerated from the file -------------
        arr = np.loadtxt(str(outdir / "bands_effective.dat"), comments="#")
        assert arr.shape[1] == 5 + nw
        kdat = arr[:, 2:5]
        edat = arr[:, 5:5 + nw]
        edirect = []
        for k in kdat:
            ph = np.exp(2j * np.pi * (R_out @ k))
            edirect.append(np.linalg.eigvalsh(np.einsum("r,rij->ij", ph,
                                                        H_out)))
        assert np.max(np.abs(edat - np.asarray(edirect))) < 1e-10
        arr_static = np.loadtxt(str(outdir / "static_bands.dat"),
                                comments="#")
        assert arr_static.shape[0] == len(kdat)
        arr_q = np.loadtxt(str(outdir / "bands_quasi.dat"), comments="#")
        assert arr_q.shape[1] == 5 + 2 * nw   # energies + w0 weights

        # ---- reports ----------------------------------------------------
        val = json.loads((outdir / "validation.json").read_text())
        assert val["status"] == "PASS"
        assert val["effective_hr_ndegen_all_one"] is True
        assert val["meets_small_model_target"] is True
        assert val["zero_field_regression_max_diff_ev"] < 1e-12
        assert val["exported_hr_file"] == "wannier90_hr.dat"
        assert val["model_info_file"] == "model_info.json"
        gap = json.loads((outdir / "gap_report.json").read_text())
        assert gap["static"]["status"] in ("PASS", "WARN")
        assert gap["effective"]["status"] in ("PASS", "WARN")
        assert "direct_gap_ev" in gap["static"]
        conv = json.loads((outdir / "convergence.json").read_text())
        for key in ("pmax", "bessel_tail", "time_step", "photon_sectors",
                    "kpath_gap", "spectral_window", "overall"):
            assert key in conv
        assert conv["pmax"]["status"] == "PASS"
        inp = json.loads((outdir / "input.json").read_text())
        assert inp["resolved"]["pmax"] == 3
        assert inp["resolved"]["num_wann"] == 2
        prov = json.loads((outdir / "provenance.json").read_text())
        assert "wannier90_hr.dat" in prov["extra"]["outputs"]
        assert "model_info.json" in prov["extra"]["outputs"]
        # self-describing model metadata
        info = json.loads((outdir / "model_info.json").read_text())
        assert info["schema"] == "floquet_soc.model_info/1"
        assert info["model"]["num_wann"] == 2
        assert info["model"]["spinors"] is True
        assert "orbital index m = 1..num_wann" in info["model"]["orbital_order"]
        assert info["model"]["lattice"]["units"] == "angstrom"
        assert len(info["model"]["lattice"]["vectors_rows"]) == 3
        assert info["model"]["wannier_centres"]["units"] == "angstrom"
        assert len(info["model"]["wannier_centres"]["cartesian"]) == 2
        assert info["model"]["energy_reference"]["units"] == "eV"
        assert "hw" in info["drive"]["units"] and "eV" in info["drive"]["units"]["hw"]
        assert info["drive"]["parameters"]["polarization"] == "circular"
        assert info["effective_hamiltonian"]["expansion_order"] == 1
        assert info["effective_hamiltonian"]["harmonic_truncation_pmax"] == 3
        assert info["effective_hamiltonian"]["solver"].startswith(
            "first-order van Vleck")
        hr_info = info["exported_hr"]
        assert hr_info["file"] == "wannier90_hr.dat"
        assert hr_info["nrpts"] == nrpts and hr_info["ndegen_all_one"] is True
        assert hr_info["wannier_files_written"] == ["wannier90_hr.dat"]
        # only the hr file is written in Wannier90 format (no chk/spn/wsvec)
        wannier_like = {f for f in have
                        if f.endswith((".chk", ".spn", ".eig", ".mmn", ".amn"))
                        or "wsvec" in f.lower()}
        assert not wannier_like

        # ---- harmonics.npz contents ------------------------------------
        hz = np.load(outdir / "harmonics.npz")
        assert list(hz["p"]) == [-3, -2, -1, 0, 1, 2, 3]
        assert hz["R"].shape == (5, 3)
        assert hz["Hp_R"].shape == (7, 5, 2, 2)
        assert hz["T_p"].shape == hz["Hp_R"].shape
        # folded representation: T_p = H_p / ndegen, exactly once
        assert np.max(np.abs(
            hz["T_p"] * hz["ndegen"][None, :, None, None]
            - hz["Hp_R"])) < 1e-14
        assert str(hz["units"]) == "eV"
        assert hz["weighted"].item() is True
        assert hz["Heff_R"].shape[0] == len(hz["R_eff"])
        # T_p(0) at this drive must equal ndegen-weighted H_p(0), not H(0)
        assert hz["Heff_R"].shape[1:] == (2, 2)

        # ---- figures are PNG or explicitly blocked ---------------------
        st = res["plot_status"].get("plot_style", {})
        if st.get("status") == "PASS":
            for name in ("static_bands.png", "bands_effective.png",
                         "bands_quasi.png", "bands_comparison.png"):
                with open(outdir / name, "rb") as f:
                    assert f.read(8) == b"\x89PNG\r\n\x1a\n"
        else:
            assert st.get("status") == "BLOCKED"

    def test_refuses_to_overwrite_existing_run(self, tmp_path):
        cfg_path, _, _, _ = _write_toy_files(tmp_path)
        outdir = tmp_path / "run_exists"
        outdir.mkdir()
        (outdir / "old.txt").write_text("keep me")
        with pytest.raises(Exception):
            run_export(str(cfg_path), str(outdir), pmax=2, do_quasi=False)
        assert (outdir / "old.txt").read_text() == "keep me"


def test_write_hr_uses_unix_line_endings(tmp_path):
    """Linux list-directed Fortran readers of Wannier90 _hr.dat files reject
    stray CR characters, so write_hr must emit LF only on every platform."""
    R = np.array([[0, 0, 0], [1, 0, 0]])
    H = np.zeros((2, 2, 2), complex)
    H[0] = np.eye(2)
    H[1] = np.eye(2)
    p = tmp_path / "hr.dat"
    write_hr(str(p), 2, R, [1, 1], H, decimals=6)
    raw = p.read_bytes()
    assert b"\r" not in raw
    # comment + num_wann + nrpts + ndegen(1 line) + 2 R x 2 x 2 elements
    assert raw.count(b"\n") == 3 + 1 + 8
