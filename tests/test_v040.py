# -*- coding: utf-8 -*-
"""v0.4.0 usability, BandData, plotting, units, discovery and workflow tests."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from floquet_soc import band_plot, plotting as P
from floquet_soc.cli import main
from floquet_soc.core.band_data import BandData, BandDataError
from floquet_soc.core.geometry import kpath_distance
from floquet_soc.core.input_file import InputFileError, parse_input
from floquet_soc.core.plot_config import PlotConfig
from floquet_soc.core.wannier_discovery import (WannierDiscoveryError,
                                                resolve_wannier_files)
from floquet_soc.examples import write_haldane_example
from floquet_soc.workflows.v040 import (load_v040_input, run_v040,
                                        run_field_scan_v040, Progress,
                                        V040Error)


# ------------------------------------------------------------------ helpers
def _capture_fig(monkeypatch):
    """Capture the figure passed to plotting.save_png before it is closed."""
    seen = []
    orig = P.save_png

    def spy(fig, path, dpi=None, **kw):
        seen.append((fig, path, dpi, kw))
        return orig(fig, path, dpi=dpi, **kw)

    monkeypatch.setattr(P, "save_png", spy)
    monkeypatch.setattr(band_plot.P, "save_png", spy)
    return seen


def _make_band_data(nbands=7, nk=21, e_ref=0.0):
    x = np.linspace(0.0, 1.2, nk)
    energies = np.column_stack([np.linspace(-2 + b * 0.5, 2 + b * 0.5, nk)
                                for b in range(nbands)])
    kpts = np.column_stack([x / 1.2 * 0.5, np.zeros(nk), np.zeros(nk)])
    return BandData(x=x, energies=energies, kpts=kpts,
                    labels=["G", "X", "G"], node_indices=[0, 10, 20],
                    lattice=np.diag([4.0, 4.0, 12.0]),
                    energy_reference="fermi", e_ref=e_ref,
                    name="toy", source_format="computed",
                    metadata={"num_wann": nbands})


# --------------------------------------------- 2.1 BandData & DAT formats
def test_band_data_roundtrip_and_band_count_in_figure(tmp_path, monkeypatch):
    data = _make_band_data(nbands=7)
    dat = data.save_dat(tmp_path / "bands_static.dat")
    npz = data.save_npz(tmp_path / "bands_static.band.npz")
    for path in (dat, npz):
        loaded = BandData.load_any(path)
        assert loaded.n_bands == 7
        assert loaded.nk == data.nk
        assert np.allclose(loaded.energies, data.energies)
        assert loaded.labels == ["G", "X", "G"]
        assert loaded.node_indices == [0, 10, 20]
        assert np.allclose(loaded.x, data.x)

    seen = _capture_fig(monkeypatch)
    out = band_plot.render(loaded, None, path=str(tmp_path / "check.png"),
                           pc=PlotConfig.from_config(), mode="static")
    assert os.path.isfile(out)
    fig = seen[0][0]
    lines = [ln for ln in fig.axes[0].get_lines()
             if len(ln.get_xdata()) == data.nk]
    assert len(lines) == 7, "plotted band count must equal orbital count"


def test_legacy_v032_dat_formats_parse_without_guessing(tmp_path, monkeypatch):
    nk, nw = 5, 4
    kpts = np.linspace(0, 0.5, nk)
    e = np.column_stack([np.arange(nk) * 0.1 + b for b in range(nw)])
    # Format 1: x kx ky kz E1..En (eV)
    f1 = tmp_path / "bands_static.dat"
    with open(f1, "w", encoding="utf-8") as fh:
        fh.write("# bands (static): x kx ky kz E1..En (eV)\n")
        for i, k in enumerate(kpts):
            fh.write(" ".join([f"{k:.6e}", "0", "0", "0"]
                              + [f"{v:.6e}" for v in e[i]]) + "\n")
    d1 = BandData.load_dat(f1)
    assert d1.n_bands == nw
    assert np.allclose(d1.energies, e)

    # Two-band legacy file has only 6 columns and must still be accepted.
    f1b = tmp_path / "bands_two_bands.dat"
    with open(f1b, "w", encoding="utf-8") as fh:
        fh.write("# bands (2 bands): x kx ky kz E1..En (eV)\n")
        for i, k in enumerate(kpts):
            fh.write(" ".join([f"{k:.6e}", "0", "0", "0"]
                              + [f"{v:.6e}" for v in e[i, :2]]) + "\n")
    d1b = BandData.load_dat(f1b)
    assert d1b.n_bands == 2
    assert np.allclose(d1b.energies, e[:, :2])

    # Format 2: ik kdist kx ky kz E1..En (kz must NOT be read as a band)
    f2 = tmp_path / "bands_effective.dat"
    with open(f2, "w", encoding="utf-8") as fh:
        fh.write("# columns: ik kdist kx_fx ky_fx kz_fx "
                 + " ".join(f"E{i+1}_eV" for i in range(nw)) + "\n")
        for i, k in enumerate(kpts):
            fh.write(" ".join([str(i), f"{k * 3.0:.6e}",
                               f"{k:.6e}", "0", "0.25"]
                              + [f"{v:.6e}" for v in e[i]]) + "\n")
    d2 = BandData.load_dat(f2)
    assert d2.n_bands == nw
    assert np.allclose(d2.energies, e)
    assert np.allclose(d2.kpts[:, 2], 0.25)

    seen = _capture_fig(monkeypatch)
    pc = PlotConfig.from_config()
    band_plot.render(d1, d2, path=str(tmp_path / "cmp.png"), pc=pc,
                     mode="overlay")
    lines = [ln for ln in seen[0][0].axes[0].get_lines()
             if len(ln.get_xdata()) == nk]
    assert len(lines) == 2 * nw, "overlay must draw exactly 2 x n_bands curves"

    # Headerless table is rejected (no guessing)
    bad = tmp_path / "headerless.dat"
    bad.write_text("0 0 0 0 0 1 2 3 4\n", encoding="utf-8")
    with pytest.raises(BandDataError, match="no '# columns:'"):
        BandData.load_dat(bad)


# --------------------------------------------- 2.2 / 2.3 geometry & energy
def test_kpath_distance_full_3d_and_nonorthogonal():
    A = np.array([[3.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.5, 8.0]])
    kpts = np.array([[0.0, 0.0, 0.0], [0.25, 0.1, 0.2], [0.5, 0.3, 0.6]])
    x = kpath_distance(kpts, A)
    B = 2.0 * np.pi * np.linalg.inv(A).T
    kc = kpts @ B
    assert np.allclose(x, np.concatenate([[0.0],
                                          np.cumsum(np.linalg.norm(
                                              np.diff(kc, axis=0), axis=1))]))
    # A path with only kz motion must not collapse to zero distance
    xz = kpath_distance([[0, 0, 0], [0, 0, 0.5]], A)
    assert xz[-1] > 0.0


def test_shared_energy_reference_for_static_and_effective(tmp_path,
                                                          monkeypatch):
    static = _make_band_data(nbands=3, e_ref=0.0)
    eff = _make_band_data(nbands=3, e_ref=0.0)
    eff.energies = eff.energies + 0.35   # genuine light-induced band shift
    seen = _capture_fig(monkeypatch)
    band_plot.render(static, eff, path=str(tmp_path / "shared.png"),
                     pc=PlotConfig.from_config(), mode="overlay",
                     energy_reference="fermi", e_ref=0.7)
    lines = [ln for ln in seen[0][0].axes[0].get_lines()
             if len(ln.get_xdata()) == static.nk]
    assert len(lines) == 6
    assert np.allclose(lines[0].get_ydata(), static.energies[:, 0] - 0.7)
    assert np.allclose(lines[3].get_ydata(), eff.energies[:, 0] - 0.7)


# -------------------------------------------------------- 2.4 strict units
def test_strict_units_and_duplicate_keywords():
    cfg = parse_input("hw = 1500 meV\nkA = 0.05 1/Ang\nE0 = 0.75 V/nm\n"
                      "gamma = 0.15\nphi = 90 deg\n"
                      'plot_effective_color = "#C62828"\n'
                      "calc = bands; export_dressed\n", source="floquet.in")
    assert cfg["drive"]["hw"] == pytest.approx(1.5)
    assert cfg["drive"]["amplitude"] == pytest.approx(0.05)
    assert cfg["drive"]["phi"] == pytest.approx(np.pi / 2)
    assert cfg["plot"]["effective_color"] == "#C62828"
    assert cfg["calc"] == ["bands", "export_dressed"]

    cfg2 = parse_input("plot_effective_color = #C62828\n")
    assert cfg2["plot"]["effective_color"] == "#C62828"

    for text, needle in [
        ("hw = 2 Ang\n", "hw:"),
        ("kA = 1500 meV\n", "kA:"),
        ("gamma = 0.5 eV\n", "gamma:"),
        ("hw = 1.0\nhw = 2.0\n", "duplicate parameter"),
        ("phi = 90 deg\ngamma = 0.5\nkA = 1.0\n",
         None),  # valid, explicit angle
    ]:
        if needle is None:
            parse_input(text)
            continue
        with pytest.raises(InputFileError) as exc:
            parse_input(text, source="floquet.in")
        assert "floquet.in:" in str(exc.value)
        assert needle.lower() in str(exc.value).lower()


def test_e0_and_gamma_consistency():
    cfg = parse_input("hw = 3.0 eV\nE0 = 1.5 V/nm\n", source="f.in")
    assert cfg["drive"]["amplitude"] == pytest.approx(0.05)
    with pytest.raises(InputFileError, match="inconsistent"):
        parse_input("hw = 3.0 eV\nE0 = 1.5 V/nm\nkA = 0.1\n")


# --------------------------------------------------------- 5 discovery
def test_wannier_discovery_and_ambiguity(tmp_path):
    for seed in ("wannier90", "other"):
        (tmp_path / f"{seed}.win").write_text(
            "num_wann = 2\nbegin unit_cell_cart\nAngstrom\n"
            "3 0 0\n0 3 0\n0 0 10\nend unit_cell_cart\n", encoding="utf-8")
        (tmp_path / f"{seed}_hr.dat").write_text("", encoding="utf-8")
    cfg = {"_config_dir": str(tmp_path), "root": str(tmp_path)}
    with pytest.raises(WannierDiscoveryError, match="multiple Wannier models"):
        resolve_wannier_files(cfg)
    cfg = {"_config_dir": str(tmp_path), "root": str(tmp_path),
           "seedname": "other", "files": {"win": "wannier90.win"}}
    rep = resolve_wannier_files(cfg)
    assert cfg["files"]["hr"].endswith("other_hr.dat")
    assert cfg["files"]["win"].endswith("wannier90.win")
    assert any("centres" in w for w in rep["warnings"])


# ------------------------------------------------- 8 / 12 / 11 workflow
def test_v040_output_levels_and_independent_replot(tmp_path, monkeypatch):
    ex = write_haldane_example(str(tmp_path / "model"))
    for level, required in [
        ("minimal", {"wannier90_hr.dat", "bands_comparison.png",
                     "result.json", "run.log"}),
        ("standard", {"bands_static.dat", "bands_effective.dat",
                      "bands_comparison.png", "gap_report.csv",
                      "bands_data.npz"}),
        ("debug", {"harmonics.npz", "effective_hr.npz",
                   "convergence.json", "physics_validity.json"}),
    ]:
        outdir = tmp_path / f"out_{level}"
        cfg = load_v040_input(ex["input_file"], output_level=level)
        res = run_v040(cfg, str(outdir))
        assert res["status"] == "OK"
        files = {p.name for p in outdir.iterdir()}
        assert required <= files
        assert not any(f.endswith((".pdf", ".svg")) for f in files)
        meta = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
        assert meta["model"]["num_wann"] == 2
        assert meta["model"]["num_occupied_bands"] == 1
        assert meta["model"]["lattice_rows_angstrom"]
        assert meta["model"]["wannier_centres"]
        assert meta["export_validation"]["status"] == "PASS"
        assert meta["physics_validity"]["status"] == "NOT_VALIDATED"
        if level == "minimal":
            assert files == {"wannier90_hr.dat", "bands_comparison.png",
                             "result.json", "run.log"}
        if level == "standard":
            # v0.4.1: no duplicate bands.png hardlink/copy
            assert not (outdir / "bands.png").exists()

    # Independent replot must never call the physics solver
    def _forbid(*a, **kw):
        raise AssertionError("replot must not recompute Hamiltonians")

    monkeypatch.setattr("floquet_soc.solvers.effective.effective_hamiltonian",
                        _forbid)
    replot = tmp_path / "replot"
    code = main(["plot", str(tmp_path / "out_standard"),
                 "--emin", "-1", "--emax", "1", "--outdir", str(replot),
                 "--mode", "overlay"])
    assert code == 0
    assert (replot / "bands_comparison.png").is_file()
    # Independent replot emits only the requested figure
    assert not (replot / "bands_side_by_side.png").exists()


def test_scan_resume_and_cache_key(tmp_path):
    ex = write_haldane_example(str(tmp_path / "model"))
    (tmp_path / "model" / "scan.in").write_text(
        "calc = field_scan\nname = haldane_qwz\nseedname = wannier90\n"
        "root = .\nnum_occupied = 1\nfermi_ev = 0.0\n"
        "polarization = circular\nhw = 20.0 eV\nkA = 0.05 1/Ang\n"
        "sign = 1\nscan_hw = 5.0, 10.0\nscan_kA = 0.0, 0.02\n"
        "scan_nk = 4 4 1\ncalc_mode = fast\n", encoding="utf-8")
    outdir = tmp_path / "scan"
    cfg = load_v040_input(str(tmp_path / "model" / "scan.in"))
    info, model = __import__(
        "floquet_soc.workflows.v040", fromlist=["check_v040_input"]
    ).check_v040_input(cfg, verbose=False)
    s1 = run_field_scan_v040(cfg, model, str(outdir), Progress(4))
    assert s1["points"] == 4
    cache = json.loads((outdir / "field_scan_cache.json").read_text())
    assert len(cache) == 4
    cfg2 = load_v040_input(str(tmp_path / "model" / "scan.in"), resume=True)
    _i, model2 = __import__(
        "floquet_soc.workflows.v040", fromlist=["check_v040_input"]
    ).check_v040_input(cfg2, verbose=False)
    prog = Progress(4)
    s2 = run_field_scan_v040(cfg2, model2, str(outdir), prog)
    assert s2["points"] == 4
    assert prog.done == 4
    assert all("cache_key" in r for r in s2["rows"])


def test_cli_no_args_check_and_missing_input(tmp_path, monkeypatch):
    ex = write_haldane_example(str(tmp_path / "model"))
    monkeypatch.chdir(tmp_path / "model")
    assert main(["check"]) == 0
    code = main([])
    assert code == 0
    assert (tmp_path / "model" / "results" / "result.json").is_file()
    monkeypatch.chdir(tmp_path)
    assert main(["check", "nonexistent.in"]) == 2


def test_arial_font_baseline():
    """All plotting entry points inherit one Arial-first sans-serif stack."""
    from floquet_soc import plotting as P
    from floquet_soc.core.plot_config import PlotConfig

    assert P.BASE_RC["font.family"] == "sans-serif"
    assert P.BASE_RC["font.sans-serif"][0] == "Arial"
    assert P.BASE_RC["mathtext.fontset"] != "stix"
    for kind in P.PRESETS:
        rc = P.build_rc(kind, **PlotConfig().rc_overrides())
        assert rc["font.family"] == "sans-serif"
        assert rc["font.sans-serif"][0] == "Arial"
