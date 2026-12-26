# -*- coding: utf-8 -*-
"""Scenario regression matrix for the light-dressed Wannier90 hr export.

Each scenario builds a small synthetic Wannier90 model (or reads the shipped
48-band spinor dataset), runs :func:`floquet_soc.workflows.dressed_export.run_export`,
parses the exported ``wannier90_hr.dat`` with a standalone parser that does
not use the package reader, and checks:

* the exported real-space Hamiltonian is Hermitian under R -> -R;
* ndegen is 1 everywhere (the degeneracy was already resolved into T_p(R));
* the plain Fourier sum at arbitrary k equals the direct k-space first-order
  van Vleck Hamiltonian (matrix and eigenvalues, target <= 1e-8 eV);
* zero field reproduces the original static Wannier model;
* the hr file uses LF endings, 15 decimals, the input orbital ordering and
  num_wann, and no reconstructed chk / spn / wsvec files are written;
* model_info.json records the geometry, basis, drive and solver metadata.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from floquet_soc.core.model_factory import build_model, load_config
from floquet_soc.core.wannier import write_hr, ws_supercell
from floquet_soc.drives.peierls import drive_from_cfg, peierls_fourier_components
from floquet_soc.workflows.dressed_export import run_export

TARGET_EV = 1e-8


# ------------------------------------------------------------ helpers
def _write_win(path, nw, lattice, spinors=True, atoms="X 0 0 0",
               projections="X: s"):
    txt = (f"num_wann = {nw}\nnum_bands = {nw}\n"
           f"spinors = {'T' if spinors else 'F'}\n")
    txt += "begin unit_cell_cart\nAngstrom\n"
    for row in lattice:
        txt += " ".join(f"{x:.10f}" for x in row) + "\n"
    txt += "end unit_cell_cart\nbegin atoms_frac\n" + atoms
    txt += f"\nend atoms_frac\nbegin projections\n{projections}\nend projections\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)


def _write_centres(path, tau):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(tau)}\ncentres\n")
        for t in tau:
            f.write("X " + " ".join(f"{x:.8f}" for x in t) + "\n")


def _parse_hr_independent(path):
    """Standalone 7-column Wannier90 hr parser (does not import the package)."""
    raw = open(path, "rb").read()
    assert b"\r" not in raw, "hr file must use LF line endings"
    lines = [ln.strip() for ln in raw.decode().splitlines() if ln.strip()]
    # header comment line, then num_wann, nrpts
    assert not lines[0].split()[0].lstrip("-").isdigit()
    nw, nrpts = int(lines[1]), int(lines[2])
    idx = 3
    deg = []
    while len(deg) < nrpts:
        deg.extend(int(x) for x in lines[idx].split())
        idx += 1
    deg = np.array(deg[:nrpts], int)
    R = np.zeros((nrpts, 3), int)
    H = np.zeros((nrpts, nw, nw), complex)
    n_matrix_lines = 0
    for ir in range(nrpts):
        for k in range(nw * nw):
            q = lines[idx].split()
            idx += 1
            assert len(q) == 7, f"bad matrix line: {q!r}"
            r = tuple(int(x) for x in q[:3])
            if k == 0:
                R[ir] = r
            else:
                assert tuple(R[ir]) == r, "R index changed inside block"
            m, n = int(q[3]), int(q[4])
            assert 1 <= m <= nw and 1 <= n <= nw
            H[ir, m - 1, n - 1] = complex(float(q[5]), float(q[6]))
            n_matrix_lines += 1
    assert idx == len(lines), "extra lines after hr blocks"
    return nw, nrpts, deg, R, H, n_matrix_lines


def _direct_heff(model, drive, k, pmax):
    hp = peierls_fourier_components(model, drive, k, pmax=pmax)
    H = np.array(hp[0], complex)
    for p in range(1, pmax + 1):
        H += (hp[p] @ hp[-p] - hp[-p] @ hp[p]) / (p * drive.hw)
    return H


def _verify_export(outdir, cfg_path, pmax, *, zero_field=False, nk=10,
                   seed=17):
    cfg = load_config(cfg_path)
    model = build_model(cfg)
    drive = drive_from_cfg(cfg, model)
    outdir = str(outdir)

    nw, nrpts, deg, R, H, nlines = _parse_hr_independent(
        os.path.join(outdir, "wannier90_hr.dat"))
    assert nw == model.nw
    assert np.all(deg == 1)
    assert nrpts == len(R)
    assert nlines == nrpts * nw * nw

    # Hermiticity in real space: every R has -R and H(R)^dag = H(-R)
    ridx = {tuple(r): i for i, r in enumerate(R.tolist())}
    for i, r in enumerate(R.tolist()):
        j = ridx.get(tuple(-np.asarray(r, int)))
        assert j is not None, f"missing -R for R={r}"
        assert np.max(np.abs(H[i] - H[j].conj().T)) < 1e-11

    rng = np.random.default_rng(seed)
    kpts = rng.random((nk, 3))
    dmat = dspec = 0.0
    for k in kpts:
        ph = np.exp(2j * np.pi * (R @ k))
        H_read = np.einsum("r,rij->ij", ph, H)
        H_dir = _direct_heff(model, drive, k, pmax)
        dmat = max(dmat, float(np.max(np.abs(H_read - H_dir))))
        dspec = max(dspec, float(np.max(np.abs(
            np.linalg.eigvalsh(H_read) - np.linalg.eigvalsh(H_dir)))))
        if zero_field:
            assert np.max(np.abs(H_read - model.Hk(k))) < 1e-10
    assert dmat < TARGET_EV, f"matrix error {dmat:.3e} eV"
    assert dspec < TARGET_EV, f"spectral error {dspec:.3e} eV"

    val = json.loads(open(os.path.join(outdir, "validation.json"),
                          encoding="utf-8").read())
    assert val["status"] == "PASS"
    assert val["exported_hr_file"] == "wannier90_hr.dat"
    assert val["model_info_file"] == "model_info.json"
    assert val["effective_hr_ndegen_all_one"] is True
    assert val["meets_small_model_target"] is True
    assert val["max_matrix_abs_diff_ev"] < TARGET_EV
    assert val["max_spectral_abs_diff_ev"] < 1e-6

    info = json.loads(open(os.path.join(outdir, "model_info.json"),
                           encoding="utf-8").read())
    assert info["schema"] == "floquet_soc.model_info/1"
    assert info["model"]["num_wann"] == model.nw
    assert info["model"]["spinors"] is True
    assert "m = 1..num_wann" in info["model"]["orbital_order"]
    lat = np.asarray(info["model"]["lattice"]["vectors_rows"], float)
    assert np.allclose(lat, model.lattice)
    assert info["model"]["wannier_centres"]["units"] == "angstrom"
    assert len(info["model"]["wannier_centres"]["cartesian"]) == model.nw
    assert info["model"]["wannier_centres"]["source"] == model.tau_source
    assert info["model"]["energy_reference"]["units"] == "eV"
    assert info["model"]["energy_reference"]["n_occupied"] == cfg["num_electrons"]
    assert info["drive"]["parameters"]["polarization"] == \
        cfg["drive"]["polarization"]
    assert "eV" in info["drive"]["units"]["hw"]
    assert info["drive"]["units"]["q0"] == "1/angstrom"
    assert info["effective_hamiltonian"]["expansion_order"] == 1
    assert info["effective_hamiltonian"]["harmonic_truncation_pmax"] == pmax
    assert info["exported_hr"]["file"] == "wannier90_hr.dat"
    assert info["exported_hr"]["nrpts"] == nrpts
    assert info["exported_hr"]["wannier_files_written"] == ["wannier90_hr.dat"]
    assert info["validation"]["status"] == "PASS"

    files = set(os.listdir(outdir))
    assert not any(f.endswith((".chk", ".spn", ".eig", ".mmn", ".amn"))
                   or "wsvec" in f.lower() for f in files)
    assert not any(f.lower().endswith((".pdf", ".svg")) for f in files)
    return dict(nw=nw, nrpts=nrpts, dmat=dmat, dspec=dspec)


def _simple_model(tmp, name, nw=2, gamma=0.5, polarization="circular",
                  sign=-1, ellipticity=None, phi=0.5 * np.pi, hw=2.0,
                  spinors=True, centres=None, pmax=2, nk_seg=2, n_step=10):
    """Write a small 2-orbital square-lattice model and config."""
    rng = np.random.default_rng(11)
    a = 10.0
    lat = np.diag([a, a, a])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    deg = np.array([1, 2, 2, 1, 1], int)
    H = np.zeros((len(R), nw, nw), complex)
    h0 = rng.normal(size=(nw, nw)) + 1j * rng.normal(size=(nw, nw))
    H[0] = 0.1 * (h0 + h0.conj().T)
    idx = {tuple(r): i for i, r in enumerate(R.tolist())}
    for i, r in enumerate(R.tolist()):
        if tuple(r) > (0, 0, 0):
            M = 0.06 * (rng.normal(size=(nw, nw))
                        + 1j * rng.normal(size=(nw, nw)))
            H[i] = M
            H[idx[tuple(-np.asarray(r, int))]] = M.conj().T
    win = os.path.join(tmp, f"{name}.win")
    hr = os.path.join(tmp, f"{name}_hr.dat")
    cen = os.path.join(tmp, f"{name}_centres.xyz")
    _write_win(win, nw, lat, spinors=spinors)
    write_hr(hr, nw, R, deg, H, decimals=15)
    if centres is None:
        centres = [[0.1, 0.2, 0.0], [1.3, 0.7, 0.05]] + \
                  [[0.5 * k, 0.3 * k, 0.0] for k in range(2, nw)]
    _write_centres(cen, centres[:nw])
    drive = {"hw": hw, "gamma": gamma, "polarization": polarization}
    if polarization == "circular":
        drive["sign"] = sign
    if polarization == "elliptical":
        drive["ellipticity"] = ellipticity
        drive["phi"] = phi
    cfg = {
        "name": name, "kind": "wannier90",
        "files": {"win": win, "hr": hr, "centres": cen},
        "num_electrons": max(1, nw // 2),
        "kpath": [["G", [0.0, 0.0, 0.0]], ["X", [0.5, 0.0, 0.0]],
                  ["G", [0.0, 0.0, 0.0]]],
        "nk_seg": nk_seg,
        "band_window": [-2.0, 2.0],
        "drive": drive,
        "numerics": {"n_step": n_step, "pmax": pmax, "m_sp": 2},
    }
    cfg_path = os.path.join(tmp, f"{name}.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return cfg_path


# ------------------------------------------------------------ scenarios
@pytest.mark.parametrize("label,drive_kw", [
    ("zero_field", dict(gamma=0.0, polarization="linear")),
    ("linear", dict(gamma=0.25, polarization="linear")),
    ("circular_left", dict(gamma=0.25, polarization="circular", sign=1)),
    ("circular_right", dict(gamma=0.25, polarization="circular", sign=-1)),
    ("elliptical", dict(gamma=0.25, polarization="elliptical",
                        ellipticity=0.45, phi=0.4)),
])
def test_polarization_scenarios(tmp_path, label, drive_kw):
    cfg_path = _simple_model(tmp_path, label, **drive_kw)
    outdir = tmp_path / f"out_{label}"
    res = run_export(str(cfg_path), str(outdir), run_id=label, pmax=2,
                     nk_seg=2, n_step=10, do_quasi=False, seed=5)
    assert res["status"] == "PASS"
    rec = _verify_export(outdir, cfg_path, pmax=2,
                         zero_field=(label == "zero_field"))
    if label == "zero_field":
        assert rec["dmat"] < 1e-10
        assert rec["dspec"] < 1e-10
    assert (outdir / "bands_comparison.png").is_file()


def test_multiorbital_centre_displacement(tmp_path):
    """4 orbitals with inequivalent Wannier-centre positions (d_ij != R)."""
    centres = [[0.15, -0.30, 0.05], [1.40, 2.10, 0.20],
               [-0.70, 1.25, -0.10], [2.20, -0.45, 0.30]]
    cfg_path = _simple_model(tmp_path, "centres4", nw=4, gamma=0.2,
                             polarization="circular", sign=1,
                             centres=centres, pmax=2)
    outdir = tmp_path / "out_centres"
    res = run_export(str(cfg_path), str(outdir), run_id="centres4", pmax=2,
                     nk_seg=2, n_step=10, do_quasi=False, seed=6)
    assert res["status"] == "PASS"
    rec = _verify_export(outdir, cfg_path, pmax=2)
    info = json.loads((outdir / "model_info.json").read_text())
    tau = np.asarray(info["model"]["wannier_centres"]["cartesian"], float)
    assert np.allclose(tau, np.asarray(centres))
    assert "wannier90_centres" in info["model"]["wannier_centres"]["source"]
    assert rec["nw"] == 4


def test_nontrivial_ndegen_model(tmp_path):
    """4x4 ws_supercell R list with ndegen in {1, 2, 4} and 4 orbitals."""
    rng = np.random.default_rng(4)
    a = 5.0
    lat = np.diag([a, a, 8.0])
    nw = 4
    R, deg = ws_supercell([4, 4, 1], lat)
    assert set(int(x) for x in deg) >= {1, 2}
    H = np.zeros((len(R), nw, nw), complex)
    h0 = rng.normal(size=(nw, nw)) + 1j * rng.normal(size=(nw, nw))
    H[0] = 0.25 * (h0 + h0.conj().T)
    idx = {tuple(r): i for i, r in enumerate(R.tolist())}
    for i, r in enumerate(R.tolist()):
        t = tuple(r)
        if t > (0, 0, 0):
            M = 0.08 * (rng.normal(size=(nw, nw))
                        + 1j * rng.normal(size=(nw, nw)))
            H[i] = M
            H[idx[tuple(-np.asarray(r, int))]] = M.conj().T
    win = tmp_path / "nd.win"
    hr = tmp_path / "nd_hr.dat"
    cen = tmp_path / "nd_centres.xyz"
    _write_win(str(win), nw, lat, atoms="X 0 0 0\nX 0.5 0.5 0")
    write_hr(str(hr), nw, R, deg, H, decimals=15)
    tau = [[0.1, 0.2, 0.0], [1.1, 0.2, 0.0], [1.4, 1.6, 0.1], [2.6, 1.1, 0.2]]
    _write_centres(str(cen), tau)
    cfg = {
        "name": "ndegen", "kind": "wannier90",
        "files": {"win": str(win), "hr": str(hr), "centres": str(cen)},
        "num_electrons": 2,
        "kpath": [["G", [0, 0, 0]], ["X", [0.5, 0, 0]], ["G", [0, 0, 0]]],
        "nk_seg": 2,
        "drive": {"hw": 2.0, "gamma": 0.08, "polarization": "elliptical",
                  "ellipticity": 0.6, "phi": 0.4},
        "numerics": {"n_step": 10, "pmax": 2, "m_sp": 2},
    }
    cfg_path = tmp_path / "nd.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    outdir = tmp_path / "out_nd"
    res = run_export(str(cfg_path), str(outdir), run_id="ndegen", pmax=2,
                     nk_seg=2, n_step=10, do_quasi=False, seed=7)
    assert res["status"] == "PASS"
    rec = _verify_export(outdir, cfg_path, pmax=2)
    assert rec["nw"] == nw
    hz = np.load(outdir / "harmonics.npz")
    assert hz["weighted"].item() is True
    assert hz["ndegen"].min() == 1 and hz["ndegen"].max() >= 2


def test_wsvec_expanded_model(tmp_path):
    """Folded hr + wannier90_wsvec.dat with +-N supercell shifts."""
    rng = np.random.default_rng(9)
    a = 5.0
    lat = np.diag([a, a, 8.0])
    nw, N = 2, 4
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
                  [1, 1, 0], [-1, -1, 0]])
    deg = np.array([1, 2, 2, 1, 1, 2, 2], int)
    H = np.zeros((len(R), nw, nw), complex)
    H[0] = np.array([[0.2, 0.05 + 0.04j], [0.05 - 0.04j, -0.25]])
    idx = {tuple(r): i for i, r in enumerate(R.tolist())}
    for i, r in enumerate(R.tolist()):
        if tuple(r) > (0, 0, 0):
            M = 0.07 * (rng.normal(size=(nw, nw))
                        + 1j * rng.normal(size=(nw, nw)))
            H[i] = M
            H[idx[tuple(-np.asarray(r, int))]] = M.conj().T
    win = tmp_path / "wv.win"
    hr = tmp_path / "wv_hr.dat"
    cen = tmp_path / "wv_centres.xyz"
    wsv = tmp_path / "wv_wsvec.dat"
    _write_win(str(win), nw, lat, atoms="X 0 0 0\nX 0.5 0.5 0")
    write_hr(str(hr), nw, R, deg, H, decimals=15)
    _write_centres(str(cen), [[0.1, 0.2, 0.0], [1.3, 0.7, 0.05]])
    lines = [" use_ws_distance=.true."]
    for r in R.tolist():
        for a_i in range(nw):
            for b_i in range(nw):
                if a_i == 0 and b_i == 1:
                    shifts = [(0, 0, 0), (N, 0, 0)]
                elif a_i == 1 and b_i == 0:
                    shifts = [(0, 0, 0), (-N, 0, 0)]
                else:
                    shifts = [(0, 0, 0)]
                lines.append(f"{r[0]} {r[1]} {r[2]} {a_i + 1} {b_i + 1}")
                lines.append(str(len(shifts)))
                for s in shifts:
                    lines.append(f"{s[0]} {s[1]} {s[2]}")
    wsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg = {
        "name": "wsvec", "kind": "wannier90",
        "files": {"win": str(win), "hr": str(hr), "centres": str(cen),
                  "wsvec": str(wsv)},
        "num_electrons": 1,
        "kpath": [["G", [0, 0, 0]], ["X", [0.5, 0, 0]], ["G", [0, 0, 0]]],
        "nk_seg": 2,
        "drive": {"hw": 1.8, "gamma": 0.06, "polarization": "circular",
                  "sign": -1},
        "numerics": {"n_step": 10, "pmax": 2, "m_sp": 2},
    }
    cfg_path = tmp_path / "wv.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    outdir = tmp_path / "out_wv"
    res = run_export(str(cfg_path), str(outdir), run_id="wsvec", pmax=2,
                     nk_seg=2, n_step=10, do_quasi=False, seed=8)
    assert res["status"] == "PASS"
    rec = _verify_export(outdir, cfg_path, pmax=2)
    info = json.loads((outdir / "model_info.json").read_text())
    assert "expanded" in info["model"]["wsvec"]
    assert info["exported_hr"]["ndegen_all_one"] is True
    # exported hr is flat (ndegen=1, explicit R list), so plain Fourier works
    assert rec["nrpts"] > len(R)


@pytest.mark.external_data
def test_real_soc_material_export(tmp_path):
    """Real spinor (SOC) dataset: 48-band 1T'-MoS2 model.

    The Wannier90 files are not redistributed with the package; see
    ``tests/cases/soc_material/README.md`` for the download instructions.
    """
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.join(repo, "tests", "cases", "soc_material")
    win_path = os.path.join(root, "wannier90.win")
    hr_path = os.path.join(root, "wannier90_hr.dat")
    if not (os.path.isfile(win_path) and os.path.isfile(hr_path)):
        pytest.skip("tests/cases/soc_material data not present")
    # automatic integrity check of the downloaded external dataset
    import hashlib
    ref = json.loads(open(os.path.join(root, "reference.json"),
                          encoding="utf-8").read())
    for name, path in (("wannier90.win", win_path),
                       ("wannier90_hr.dat", hr_path)):
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        assert h.hexdigest() == ref["dataset"]["files"][name]["sha256"], (
            f"SHA-256 mismatch for external dataset file {name}")
    cfg = {
        "name": "MoS2_1Tp", "kind": "wannier90", "root": root,
        "files": {"win": "wannier90.win", "hr": "wannier90_hr.dat"},
        "num_electrons": 28,
        "kpath": [["G", [0.0, 0.0, 0.0]], ["X", [0.5, 0.0, 0.0]]],
        "nk_seg": 2,
        "drive": {"hw": 0.4, "gamma": 0.02, "polarization": "circular",
                  "sign": -1},
        "numerics": {"n_step": 20, "pmax": 2, "m_sp": 4},
    }
    cfg_path = tmp_path / "mos2.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    outdir = tmp_path / "out_mos2"
    res = run_export(str(cfg_path), str(outdir), run_id="mos2", pmax=2,
                     nk_seg=2, n_step=20, do_quasi=False, seed=4)
    assert res["status"] == "PASS"
    rec = _verify_export(outdir, cfg_path, pmax=2, nk=4)
    assert rec["nw"] == 48
    val = json.loads((outdir / "validation.json").read_text())
    assert val["max_matrix_abs_diff_ev"] < TARGET_EV
    assert val["zero_field_regression_max_diff_ev"] < 1e-10
    raw = open(outdir / "wannier90_hr.dat", "rb").read()
    assert b"\r" not in raw
