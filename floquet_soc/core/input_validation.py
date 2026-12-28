# -*- coding: utf-8 -*-
"""Wannier90 input-data audit (metadata, interpolation and fit records).

The goal is to make every assumption about an input dataset explicit instead of
silently filling gaps.  The audit is read-only: it never rewrites a ``.win``,
``_hr.dat`` or ``_centres.xyz`` file and never wraps Wannier centres into the
unit cell (changing centres without changing the real-space hopping vectors and
the gauge would be a physically different model).

Checks
------
* spinor / scalar character, ``num_wann``, ``num_electrons`` (occupied *bands*;
  for spinor Wannier functions one band holds one electron, so the count is
  **never** divided by two), lattice vectors and Wannier centres;
* Wannier90 disentanglement / localisation convergence records in ``.wout``;
* whether the original k mesh contains Gamma;
* Wannier90 ``use_ws_distance`` interpolation: resolved from
  ``wannier90_wsvec.dat`` (header, or the documented "wsvec file exists"
  inference) and from an explicit config override -- never silently disabled;
* incomplete inputs (missing centres, missing wout, missing wsvec, ...);
* optional static/light-dressed comparison with and without wsvec shifts.
"""
from __future__ import annotations

import copy
import os
import re

import numpy as np

__all__ = [
    "audit_wout",
    "inspect_wannier_input",
    "compare_wsvec_modes",
    "wrap_report",
]


# ------------------------------------------------------------------ wout
_RE_OMEGA = {
    "omega_total": re.compile(r"Omega\s*Total\s*=\s*([+-]?[\d.eEdD+-]+)"),
    "omega_i": re.compile(r"Omega\s*I\s*=\s*([+-]?[\d.eEdD+-]+)"),
    "omega_d": re.compile(r"Omega\s*D\s*=\s*([+-]?[\d.eEdD+-]+)"),
    "omega_od": re.compile(r"Omega\s*OD\s*=\s*([+-]?[\d.eEdD+-]+)"),
}


def _float(txt):
    try:
        return float(str(txt).replace("D", "E").replace("d", "e"))
    except (TypeError, ValueError):
        return None


def audit_wout(path: str | None) -> dict:
    """Parse Wannier90 output for disentanglement/localisation convergence.

    Returns ``found=False`` when the file is missing.  ``disentanglement`` and
    ``localisation`` each carry a tri-state ``converged`` (``True``/``False``/
    ``None`` when the record cannot be found).  A failed convergence record is
    a warning about the *input fit*, not a solver error.
    """
    out = dict(
        path=path, found=False,
        disentanglement=dict(converged=None, iterations=None,
                             omega_i=None, omega_d=None, omega_od=None,
                             notes=[]),
        localisation=dict(converged=None, omega_total=None, notes=[]),
        final_spread_ang2=None, notes=[],
    )
    if not path or not os.path.isfile(path):
        out["notes"].append("wannier90 .wout file not found; disentanglement/"
                            "localisation convergence could not be checked")
        return out
    with open(path, encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    out["found"] = True
    low = txt.lower()

    dis = out["disentanglement"]
    if re.search(r"maximum number of disentanglement iterations reached", txt, re.I):
        dis["converged"] = False
        dis["notes"].append("disentanglement iteration limit reached")
    elif re.search(r"disentanglement convergence criteria not satisfied", txt, re.I):
        dis["converged"] = False
        dis["notes"].append("disentanglement convergence criteria not satisfied")
    elif ("disentangl" in low
          and re.search(r"extraction of optimally-connected subspace|"
                        r"disentanglement\s+converg|final omega_i", low)):
        dis["converged"] = True
        dis["notes"].append("optimal subspace extraction record found")
    if dis["converged"] is None and "dis_win" not in low:
        dis["notes"].append("no disentanglement record (possibly a non-"
                            "disentangled run)")

    loc = out["localisation"]
    # Only look inside the WANNIERISE section: the disentanglement banner also
    # contains the phrase "convergence criteria not satisfied".
    mw = txt.rfind("WANNIERISE")
    loc_txt = txt[mw:] if mw >= 0 else ""
    if re.search(r"maximum number of (wf|wannier) iterations reached", loc_txt, re.I):
        loc["converged"] = False
        loc["notes"].append("localisation iteration limit reached")
    elif re.search(r"convergence\s+(?:criteria\s+)?not\s+(?:achieved|satisfied)",
                   loc_txt, re.I):
        loc["converged"] = False
        loc["notes"].append("localisation convergence not achieved")
    elif re.search(r"total spread|omega\s*total\s*=", loc_txt.lower() or low):
        loc["converged"] = True
        loc["notes"].append("final spread record found in the WANNIERISE section")

    for key, pat in _RE_OMEGA.items():
        m = None
        for mm in pat.finditer(txt):
            m = mm
        if m:
            val = _float(m.group(1))
            if key in ("omega_total",):
                loc["omega_total"] = val
                out["final_spread_ang2"] = val
            else:
                dis[key] = val
    # iteration counts (Wannier90 prints "in N iterations")
    for key, pat in (("dis", r"disentanglement.{0,80}?in\s+(\d+)\s+iterations"),
                     ("loc", r"(?:localisation|wannier).{0,80}?in\s+(\d+)\s+iterations")):
        m = re.search(pat, txt, re.I | re.S)
        if m:
            if key == "dis":
                dis["iterations"] = int(m.group(1))
            else:
                loc.setdefault("iterations", int(m.group(1)))

    if dis["converged"] is False:
        out["notes"].append("disentanglement did not converge in the Wannier90 run")
    if loc["converged"] is False:
        out["notes"].append("localisation did not converge in the Wannier90 run")
    if out["final_spread_ang2"] is not None:
        out["notes"].append(f"final spread Omega_total = "
                            f"{out['final_spread_ang2']:.6f} Ang^2")
    return out


# ------------------------------------------------------------------ helpers
def _find_wout(cfg: dict) -> str | None:
    files = cfg.get("files") or {}
    p = files.get("wout")
    if p and os.path.isfile(p):
        return p
    bases = []
    for key, suffixes in (("win", (".win",)),
                          ("hr", ("_hr.dat", ".dat")),
                          ("chk", (".chk",))):
        src = files.get(key)
        if not src:
            continue
        d = os.path.dirname(src)
        base = os.path.basename(src)
        for suf in suffixes:
            if base.endswith(suf):
                bases.append(os.path.join(d, base[:-len(suf)] + ".wout"))
                break
    for cand in bases:
        if os.path.isfile(cand):
            return cand
    return None


def _kmesh_info(cfg: dict, model, win: dict) -> dict:
    """Original Wannier90 k mesh: size, Gamma presence, source."""
    info = dict(n_kpts=None, mp_grid=None, has_gamma=None, source=None,
                min_k_abs=None, gamma_tol=1e-6, notes=[])
    kpts = None
    grid = win.get("mp_grid") if isinstance(win, dict) else None
    if isinstance(win, dict) and win.get("kpoints") is not None:
        kpts = np.asarray(win["kpoints"], float).reshape(-1, 3)
        info["source"] = "win kpoints"
    if kpts is None and model is not None:
        mw = getattr(model, "win", {}) or {}
        if mw.get("kpoints") is not None:
            kpts = np.asarray(mw["kpoints"], float).reshape(-1, 3)
            info["source"] = str(mw.get("source") or "model.win kpoints")
        if grid is None and mw.get("mp_grid") is not None:
            grid = mw.get("mp_grid")
    if grid is not None:
        try:
            info["mp_grid"] = [int(x) for x in grid]
        except (TypeError, ValueError):
            info["mp_grid"] = None
    if kpts is not None:
        info["n_kpts"] = int(len(kpts))
        frac = np.mod(kpts, 1.0)
        dev = np.minimum(frac, 1.0 - frac)
        d = np.linalg.norm(dev, axis=1)
        info["min_k_abs"] = float(d.min()) if len(d) else None
        info["has_gamma"] = bool(len(d) and d.min() <= info["gamma_tol"])
        if not info["has_gamma"]:
            info["notes"].append(
                "original Wannier90 k mesh does NOT contain Gamma (k=0 mod 1); "
                "Gamma-point symmetry/Kramers checks are not directly anchored "
                "on the input mesh")
    else:
        info["notes"].append("original k-point list not available in the win "
                             "file; Gamma presence cannot be verified")
    if info["mp_grid"] and info["n_kpts"] is not None:
        nprod = int(np.prod(info["mp_grid"]))
        if nprod != info["n_kpts"]:
            info["notes"].append(f"mp_grid product {nprod} != n_kpts "
                                 f"{info['n_kpts']}")
    return info


def wrap_report(tau, lattice) -> dict:
    """Report Wannier centres outside the home cell.  Never modifies them."""
    tau = np.asarray(tau, float).reshape(-1, 3)
    lat = np.asarray(lattice, float).reshape(3, 3)
    try:
        frac = tau @ np.linalg.inv(lat)
    except np.linalg.LinAlgError:
        return dict(available=False, reason="singular lattice",
                    modified=False, n_outside=None, notes=["singular lattice"])
    frac = frac - np.floor(frac)
    # A centre outside [0,1)^3 cannot be detected after mod 1; measure the
    # distance to the nearest periodic image of the home cell instead.
    raw = np.asarray(tau, float) @ np.linalg.inv(lat)
    imgs = np.floor(raw)
    outside = np.any(np.abs(imgs) > 1e-6, axis=1)
    uniq = len(np.unique(np.round(frac, 10), axis=0))
    return dict(
        available=True, modified=False,
        n_complex=len(tau), n_unique_mod_cell=int(uniq),
        coord_units="input Cartesian (Angstrom)",
        cartesian_range_min=tau.min(axis=0).tolist() if len(tau) else None,
        cartesian_range_max=tau.max(axis=0).tolist() if len(tau) else None,
        fractional_range_min=np.floor(raw).min(axis=0).tolist() if len(tau) else None,
        fractional_range_max=np.floor(raw).max(axis=0).tolist() if len(tau) else None,
        n_outside_home_cell=int(outside.sum()),
        notes=("centres are passed to the Peierls phase exactly as read; no "
               "wrapping or folding is applied (moving centres requires "
               "changing H(R) and the gauge consistently)"),
    )


def _wsvec_info(cfg: dict, model) -> dict:
    files = cfg.get("files") or {}
    path = files.get("wsvec")
    override = files.get("wsvec_use_ws_distance")
    m = getattr(model, "wsvec_info", None) if model is not None else None
    out = dict(
        available=bool(path and os.path.isfile(path)), path=path,
        config_override=override, auto_detected=False,
        use_ws_distance=False, applied_to_model=False, source=None,
        header_use_ws_distance=None, notes=[],
    )
    if m is not None:
        out.update(
            use_ws_distance=bool(m.get("use_ws_distance")),
            applied_to_model=bool(m.get("applied_to_model")),
            source=m.get("use_ws_distance_source"),
            header_use_ws_distance=m.get("header_use_ws_distance"),
            auto_detected=bool(override is None and m.get("use_ws_distance_source")
                               in ("header", "inferred (wsvec.dat exists)")),
            n_blocks=m.get("n_blocks"),
        )
        if not out["available"] and m.get("path"):
            out["available"] = os.path.isfile(m["path"])
    elif out["available"]:
        out["notes"].append("model not built; wsvec resolution not evaluated")
    else:
        out["source"] = "no wsvec.dat (folded R list convention)"
        if override:
            out["notes"].append("wsvec_use_ws_distance=true requested but no "
                                "wannier90_wsvec.dat file was supplied")
    if override is not None:
        out["notes"].append("explicit config override files.wsvec_use_ws_distance="
                            f"{bool(override)} takes precedence")
    if out["applied_to_model"]:
        out["notes"].append("wsvec shifts are applied (expanded R list); the "
                            "exported effective hr uses ndegen=1")
    return out


# ------------------------------------------------------------------ main audit
def inspect_wannier_input(cfg: dict, model=None) -> dict:
    """Return a JSON-able audit of the Wannier90 dataset and its metadata."""
    files = cfg.get("files") or {}
    issues = []

    def issue(code, severity, message):
        issues.append(dict(code=code, severity=severity, message=message))

    win = {}
    win_path = files.get("win")
    if win_path and os.path.isfile(win_path):
        try:
            from .wannier import read_win
            win = read_win(win_path)
        except Exception as exc:                          # noqa: BLE001
            issue("WIN_PARSE_FAILED", "error", f"{win_path}: {exc}")
    elif model is not None and isinstance(getattr(model, "win", None), dict):
        win = model.win
    else:
        issue("WIN_MISSING", "error",
              "wannier90 .win file is missing; metadata comes from another "
              "source (chk/u_mat) or is incomplete")

    hr_path = files.get("hr")
    hr = None
    if hr_path and os.path.isfile(hr_path):
        try:
            from .wannier import read_hr
            hr = read_hr(hr_path)
        except Exception as exc:                          # noqa: BLE001
            issue("HR_PARSE_FAILED", "error", f"{hr_path}: {exc}")
    if hr is None and model is not None:
        hr = dict(num_wann=getattr(model, "nw", None), nrpts=None, ndegen=None)
        issue("HR_READ_VIA_MODEL", "info",
              "hr.dat was not re-parsed by the audit; model attributes used")

    num_wann = win.get("num_wann")
    hr_nw = None if hr is None else hr.get("num_wann")
    if num_wann is None:
        num_wann = hr_nw if hr_nw is not None else getattr(model, "nw", None)
    if hr_nw is not None and num_wann is not None and int(hr_nw) != int(num_wann):
        issue("NUM_WANN_MISMATCH", "error",
              f"win num_wann={num_wann} != hr num_wann={hr_nw}")
    if model is not None and num_wann is not None and int(getattr(model, "nw", 0)) != int(num_wann):
        issue("MODEL_NUM_WANN_MISMATCH", "error",
              f"built model nw={getattr(model, 'nw', None)} != {num_wann}")

    # spinors: detect from win key, then from orbital/projection evidence
    spinors = win.get("spinors")
    spinors_source = "win spinors" if spinors is not None else None
    declared = None
    if win_path and os.path.isfile(win_path):
        try:
            with open(win_path, encoding="utf-8", errors="ignore") as fh:
                m = re.search(r"^\s*spinors\s*=\s*(\S+)", fh.read(),
                              re.I | re.M)
            if m:
                declared = "t" in m.group(1).lower()[:4]
        except OSError:
            declared = None
    elif model is not None and isinstance(getattr(model, "win", None), dict):
        mw = model.win
        if "spinors" in mw and mw.get("spinors") is not None:
            declared = bool(mw["spinors"])
    if declared is None:
        # read_win() defaults to False when the keyword is absent; an absent
        # declaration is audited as such (never silently assumed scalar)
        spinors = None
        spinors_source = None
    else:
        spinors = bool(declared)
        spinors_source = "win spinors"
    if spinors is None and isinstance(win.get("projections"), (list, tuple)):
        proj_txt = " ".join(str(x) for x in win["projections"]).lower()
        if "s=" in proj_txt or "spin" in proj_txt:
            spinors = True
            spinors_source = "projections contain spin labels (inferred)"
    if spinors is None:
        spinors = False
        spinors_source = "not declared in win (assumed scalar)"
        issue("SPINORS_UNDECLARED", "warn",
              "the .win file does not declare 'spinors'; assuming scalar "
              "orbitals. Set spinors=.true. explicitly for SOC spinor data")

    ne = cfg.get("num_electrons")
    if ne is None:
        ne = win.get("num_electrons")
    occupancy = dict(
        num_electrons=ne, n_occupied_bands=ne,
        rule="one electron per spinor band; occupied-band count equals "
             "num_electrons and is NOT divided by two for SOC/spinors",
        divided_by_two=False,
    )
    if ne is None:
        issue("NUM_ELECTRONS_MISSING", "warn",
              "num_electrons is not configured; occupied-band count and gaps "
              "are undefined")
    else:
        ne = int(ne)
        if num_wann is not None and not (0 < ne <= int(num_wann)):
            issue("NUM_ELECTRONS_OUT_OF_RANGE", "warn",
                  f"num_electrons={ne} is outside 0 < n <= num_wann={num_wann}")
        if spinors and num_wann == 2 * ne:
            # Legitimate (e.g. half-filled spinor model), but flag because a
            # mistaken extra /2 is a common bug when reading spinor data.
            occupancy["note"] = (
                "num_wann = 2*num_electrons; for spinor bands this is still "
                "interpreted as num_electrons occupied bands (no further /2)")

    lattice = win.get("lattice")
    if lattice is None and model is not None:
        lattice = getattr(model, "lattice", None)
    lattice_info = None
    if lattice is not None:
        lat = np.asarray(lattice, float)
        vol = abs(float(np.linalg.det(lat)))
        lattice_info = dict(source="win unit_cell_cart" if win.get("lattice") is not None
                            else "model.lattice",
                            vectors_rows=lat.tolist(), volume_ang3=vol,
                            a_norms=[float(np.linalg.norm(x)) for x in lat],
                            note=("Wannier90 .win lattice rows are the direct "
                                  "lattice vectors in Angstrom"))
    else:
        issue("LATTICE_MISSING", "error", "no unit_cell_cart found")

    centres_path = files.get("centres")
    tau_source = getattr(model, "tau_source", None) if model is not None else None
    centres = dict(path=centres_path, source=tau_source,
                   available=bool(centres_path and os.path.isfile(centres_path)),
                   count=getattr(model, "tau", np.zeros((0, 3))) is not None and
                   int(len(getattr(model, "tau", []))) if model is not None else None,
                   wrap=None)
    if model is not None and lattice_info is not None:
        try:
            centres["wrap"] = wrap_report(model.tau, model.lattice)
        except Exception as exc:                          # noqa: BLE001
            centres["wrap"] = dict(available=False, reason=str(exc), modified=False)
    if not centres["available"]:
        n_distinct = 0
        if model is not None and getattr(model, "tau", None) is not None:
            tau_arr = np.asarray(model.tau, float).reshape(-1, 3)
            if tau_arr.size:
                n_distinct = len({tuple(np.round(row, 6)) for row in tau_arr})
        rigorous = str(cfg.get("calc_mode", "")).lower() in ("rigorous", "strict")
        detail = (
            "wannier90_centres.xyz is missing or not configured; Wannier "
            "centres fall back to atom positions and the Peierls phase "
            "A.(R+tau_j-tau_i) is approximate. "
            "peierls_geometry = BRAVAIS_ONLY; "
            "wannier_centres_status = MISSING; "
            "physical_validation = LIMITED")
        if n_distinct > 1:
            detail += (
                f" ({n_distinct} distinct fallback centres for "
                f"{num_wann} Wannier functions; atomic positions must not "
                "be used as true Wannier centres)")
            if rigorous:
                detail += (
                    ". Full physical validation mode: please supply the "
                    "original wannier90_centres.xyz (or a wout/chk from which "
                    "the centres can be recovered) before topological "
                    "interpretation")
        issue("CENTRES_MISSING", "warn", detail)
    elif centres["wrap"] and centres["wrap"].get("n_outside_home_cell", 0):
        issue("CENTRES_OUTSIDE_CELL", "info",
              f"{centres['wrap']['n_outside_home_cell']} Wannier centres lie "
              "outside the home cell; they are used as-is, NOT wrapped")

    wout_path = _find_wout(cfg)
    wout = audit_wout(wout_path)
    if not wout["found"]:
        issue("WOUT_MISSING", "warn",
              "wannier90 .wout file not available: disentanglement and "
              "localisation convergence not checked")
    else:
        if wout["disentanglement"]["converged"] is False:
            issue("WOUT_DISENTANGLEMENT_UNCONVERGED", "warn",
                  "Wannier90 disentanglement did not converge (see wout)")
        if wout["localisation"]["converged"] is False:
            issue("WOUT_LOCALISATION_UNCONVERGED", "warn",
                  "Wannier90 localisation did not converge (see wout)")

    kmesh = _kmesh_info(cfg, model, win)
    if kmesh.get("has_gamma") is False:
        issue("KMESH_NO_GAMMA", "warn",
              "the original Wannier90 k mesh does not contain Gamma")
    elif kmesh.get("has_gamma") is None:
        issue("KMESH_UNVERIFIED", "warn",
              "Gamma presence on the original k mesh could not be verified")

    wsvec = _wsvec_info(cfg, model)
    if files.get("wsvec") and not wsvec["available"]:
        issue("WSVEC_MISSING", "warn",
              f"files.wsvec={files.get('wsvec')} does not exist")
    if (wsvec.get("available") and wsvec.get("header_use_ws_distance") is True
            and wsvec.get("config_override") is False):
        issue("WSVEC_HEADER_TRUE_CONFIG_FORCES_OFF", "warn",
              "wannier90_wsvec.dat header says use_ws_distance=.true. but "
              "files.wsvec_use_ws_distance=false overrides it; the folded "
              "convention is used. Run compare_wsvec_modes to quantify the "
              "static/dressed band difference")
    if wsvec.get("auto_detected"):
        wsvec["notes"].append("interpolation mode auto-detected from the "
                              "wsvec header / file presence (not forced off)")

    spinors_flag = None if spinors is None else bool(spinors)
    n_err = sum(1 for x in issues if x["severity"] == "error")
    n_warn = sum(1 for x in issues if x["severity"] == "warn")
    return dict(
        schema="floquet_soc.input_validation/1",
        status="incomplete" if n_err else ("complete_with_warnings" if n_warn
                                           else "complete"),
        files=dict(win=win_path, hr=hr_path, centres=centres_path,
                   wsvec=files.get("wsvec"), wout=wout_path,
                   chk=files.get("chk"), eig=files.get("eig")),
        num_wann=num_wann, num_bands=win.get("num_bands"),
        spinors=spinors_flag, spinors_source=spinors_source,
        occupancy=occupancy,
        lattice=lattice_info,
        centres=centres,
        kmesh=kmesh,
        wsvec=wsvec,
        wout=wout,
        issues=issues,
        counts=dict(errors=n_err, warnings=n_warn),
        notes=["read-only audit: no input file is modified"],
    )


# ------------------------------------------------------- wsvec comparison
def compare_wsvec_modes(cfg: dict, kpts, drive=None, *, pmax: int = 5,
                        n_step: int = 200, model=None) -> dict:
    """Compare static and light-dressed results with wsvec on/off.

    Builds the model twice from ``cfg`` with ``files.wsvec_use_ws_distance``
    forced to ``True`` and ``False``.  If no ``wannier90_wsvec.dat`` is present
    both models are identical and the comparison reports ``not_applicable``.
    """
    from .model_factory import build_model, validate_cfg
    from .wannier import WannierModel

    kpts = np.atleast_2d(np.asarray(kpts, float))
    files = cfg.get("files") or {}
    wsvec_path = files.get("wsvec")
    if not (wsvec_path and os.path.isfile(wsvec_path)):
        return dict(status="NOT_APPLICABLE",
                    reason="no wannier90_wsvec.dat file supplied; the folded "
                           "R-list convention is the only representation")
    if model is not None and not isinstance(model, WannierModel):
        return dict(status="NOT_APPLICABLE",
                    reason="wsvec comparison is defined for wannier90 models")

    models = {}
    for flag in (True, False):
        c2 = copy.deepcopy(cfg)
        c2.setdefault("files", {})["wsvec_use_ws_distance"] = bool(flag)
        validate_cfg(c2)
        models[flag] = build_model(c2)

    res = dict(status="PASS", wsvec_path=wsvec_path,
               method=("same cfg rebuilt with files.wsvec_use_ws_distance "
                       "True vs False; static bands and (if drive given) "
                       "first-order effective bands compared"))
    try:
        e_on = models[True].static_bands(kpts)
        e_off = models[False].static_bands(kpts)
        d_static = float(np.max(np.abs(e_on - e_off)))
        res["static_max_abs_diff_ev"] = d_static
        res["static_band_edge_diff_ev"] = float(np.max(np.abs(
            e_on[:, -1] - e_off[:, -1]))) if e_on.size else None
    except Exception as exc:                              # noqa: BLE001
        res.update(status="FAIL", reason=f"static wsvec comparison failed: {exc}")
        return res

    if drive is not None:
        from ..solvers.effective import effective_hamiltonian
        try:
            b_on = np.stack([np.linalg.eigvalsh(effective_hamiltonian(
                models[True], drive, k, vv_order=1, n_step=n_step, pmax=pmax,
                check_validity=False)) for k in kpts])
            b_off = np.stack([np.linalg.eigvalsh(effective_hamiltonian(
                models[False], drive, k, vv_order=1, n_step=n_step, pmax=pmax,
                check_validity=False)) for k in kpts])
            d_eff = float(np.max(np.abs(b_on - b_off)))
            res["effective_max_abs_diff_ev"] = d_eff
            res["electric_field_note"] = (
                "Peierls phase uses d_ij(R) = R_cart + tau_j - tau_i evaluated "
                "on the same expanded R list as H(k); the difference isolates "
                "the wsvec interpolation convention")
        except Exception as exc:                          # noqa: BLE001
            res.update(status="WARN",
                       reason=f"effective-band wsvec comparison failed: {exc}")
            return res

    tol = 1e-6
    diffs = [v for v in (res.get("static_max_abs_diff_ev"),
                         res.get("effective_max_abs_diff_ev")) if v is not None]
    res["within_tolerance"] = bool(all(v <= tol for v in diffs))
    res["tolerance_ev"] = tol
    if not res["within_tolerance"]:
        res["status"] = "WARN"
        res["reason"] = ("wsvec interpolation changes the bands by more than "
                         f"{tol:g} eV; report which convention is physical "
                         "for this Wannier90 run")
    return res
