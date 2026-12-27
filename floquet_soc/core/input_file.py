# -*- coding: utf-8 -*-
"""Wannier90-style input file parser (v0.4.0 strict units).

One free-format ``floquet.in`` drives the whole calculation::

    calc = bands export_dressed
    name = material
    seedname = wannier90
    num_occupied = 2
    fermi_ev = 0.0
    polarization = circular
    hw = 3.0 eV
    kA = 0.05 1/Ang
    kpath = G 0 0 0 ; X 0.5 0 0 ; G 0 0 0
    nk_seg = 40

Comments start with ``#`` or ``!``.  A hex colour such as
``plot_effective_color = #C62828`` is recognised at the beginning of a value
(quoting it, e.g. ``"#C62828"``, also works).  Every numeric keyword has an
explicit physical category: photon energy accepts eV/meV but never Å;
``kA`` accepts 1/Å but never eV; ``gamma`` and ``E0`` are dimensionless and
V/nm respectively.  Duplicate keywords are refused with both line numbers.
"""
from __future__ import annotations

import math
import os
import re

from . import units as U

# ------------------------------------------------------------ keyword table
# (config_path, value_kind, physical_category)
_STR = "str"
_INT = "int"
_FLOAT = "float"
_BOOL = "bool"
_VEC = "vec"
_VECN = "vecn"
_LIST = "list"
_LIST_INT = "list_int"
_LIST_STR = "list_str"
_RANGE = "range"
_KPATH = "kpath"

KEYWORDS = {
    # 1. calculation tasks
    "calc": ("calc", _LIST_STR, None),
    "calc_mode": ("calc_mode", _STR, None),
    "output_level": ("output_level", _STR, None),
    "overwrite": ("overwrite", _BOOL, None),
    "resume": ("resume", _BOOL, None),
    # 2. Wannier files
    "seedname": ("seedname", _STR, None),
    "name": ("name", _STR, None),
    "kind": ("kind", _STR, None),
    "root": ("root", _STR, None),
    "win": ("files.win", _STR, None),
    "hr": ("files.hr", _STR, None),
    "chk": ("files.chk", _STR, None),
    "eig": ("files.eig", _STR, None),
    "spn": ("files.spn", _STR, None),
    "centres": ("files.centres", _STR, None),
    "wsvec": ("files.wsvec", _STR, None),
    "wout": ("files.wout", _STR, None),
    "use_ws_distance": ("files.wsvec_use_ws_distance", _BOOL, None),
    # 3. system and occupancy
    "num_occupied": ("num_occupied_bands", _INT, None),
    "num_electrons": ("num_electrons", _INT, None),
    "num_wann": ("num_wann", _INT, None),
    "fermi_ev": ("fermi_ev", _FLOAT, "energy"),
    "custom_ef": ("custom_ef", _FLOAT, "energy"),
    "energy_reference": ("energy_reference", _STR, None),
    # analytic validation models (kind = analytic)
    "model_type": ("model.type", _STR, None),
    "model_g": ("model.g", _FLOAT, "energy"),
    "model_q0": ("model.q0", _FLOAT, "inv_length"),
    "model_sign": ("model.sign", _INT, None),
    "model_alpha": ("model.alpha", _FLOAT, None),
    "model_beta": ("model.beta", _FLOAT, None),
    "model_hbar2_over_2m": ("model.hbar2_over_2m", _FLOAT, None),
    "spin_source": ("spin.source", _STR, None),
    # 4. light-field parameters
    "polarization": ("drive.polarization", _STR, None),
    "hw": ("drive.hw", _FLOAT, "energy"),
    "gamma": ("drive.gamma", _FLOAT, "dimensionless"),
    "ellipticity": ("drive.ellipticity", _FLOAT, "dimensionless"),
    "ratio": ("drive.ratio", _FLOAT, "dimensionless"),
    "phi": ("drive.phi", _FLOAT, "angle_rad"),
    "phi_deg": ("drive.phi", _FLOAT, "angle_deg"),
    "theta_deg": ("drive.ellipticity", "theta_deg", "angle_deg"),
    "sign": ("drive.sign", _INT, None),
    "e1": ("drive.e1", _VEC, "dimensionless"),
    "e2": ("drive.e2", _VEC, "dimensionless"),
    "a_ref": ("drive.a_ref", _FLOAT, "length"),
    "kA": ("drive.amplitude", _FLOAT, "inv_length"),
    "E0": ("drive.e0_v_nm", _FLOAT, "electric_field"),
    "incidence": ("drive.incidence", _VEC, "dimensionless"),
    # 5. k-path and k-mesh
    "kpath": ("kpath", _KPATH, None),
    "nk_seg": ("nk_seg", _INT, None),
    "kmesh": ("kmesh", _VECN, None),
    "scan_nk": ("field_scan.scan_nk", _VECN, None),
    "refine_nk": ("field_scan.refine_nk", _VECN, None),
    "candidate_gap": ("field_scan.candidate_gap_ev", _FLOAT, "energy"),
    # 6. numerical solution
    "n_step": ("numerics.n_step", _INT, None),
    "m_sp": ("numerics.m_sp", _INT, None),
    "pmax": ("numerics.pmax", _INT, None),
    "track_fields": ("numerics.track_fields", _INT, None),
    "do_quasi": ("field_scan.do_quasi", _BOOL, None),
    "do_exact": ("field_scan.do_exact", _BOOL, None),
    "jobs": ("jobs", _INT, None),
    "threads": ("threads", _INT, None),
    # 7. plotting
    "plot_mode": ("plot.mode", _STR, None),
    "plot_emin": ("plot.emin", _FLOAT, "energy"),
    "plot_emax": ("plot.emax", _FLOAT, "energy"),
    "plot_width": ("plot.width", _FLOAT, "dimensionless"),
    "plot_height": ("plot.height", _FLOAT, "dimensionless"),
    "plot_fontsize": ("plot.fontsize", _FLOAT, "dimensionless"),
    "plot_ticksize": ("plot.ticksize", _FLOAT, "dimensionless"),
    "plot_symsize": ("plot.symsize", _FLOAT, "dimensionless"),
    "plot_legend_size": ("plot.legend_size", _FLOAT, "dimensionless"),
    "plot_linewidth": ("plot.linewidth", _FLOAT, "dimensionless"),
    "plot_framewidth": ("plot.framewidth", _FLOAT, "dimensionless"),
    "plot_static_color": ("plot.static_color", _STR, None),
    "plot_effective_color": ("plot.effective_color", _STR, None),
    "plot_dpi": ("plot.dpi", _INT, None),
    "plot_legend": ("plot.legend", _BOOL, None),
    "plot_title": ("plot.title", _BOOL, None),
    "plot_ytick_step": ("plot.ytick_step", _FLOAT, "dimensionless"),
    "plot_fontfamily": ("plot.fontfamily", _STR, None),
    "band_window": ("band_window", "window", "energy"),
    # 8. field scan
    "scan_hw": ("field_scan.scan_hw", _RANGE, "energy"),
    "scan_kA": ("field_scan.scan_kA", _RANGE, "inv_length"),
    "scan_gamma": ("field_scan.scan_gamma", _RANGE, "dimensionless"),
    "scan_E0": ("field_scan.scan_E0", _RANGE, "electric_field"),
    "scan_sign": ("field_scan.scan_sign", _RANGE, "dimensionless"),
    "scan_polarization": ("field_scan.polarizations", _LIST_STR, None),
    "scan_ellipticity": ("field_scan.scan_ellipticities", _RANGE,
                         "dimensionless"),
    "scan_ratio": ("field_scan.scan_ellipticities", _RANGE, "dimensionless"),
    "scan_phi": ("field_scan.scan_phis", _RANGE, "angle_rad"),
    "scan_phi_deg": ("field_scan.scan_phis", _RANGE, "angle_deg"),
    "scan_mode": ("field_scan.scan_mode", _STR, None),
    "grids": ("field_scan.grids", "grid_list", None),
    # mNOSP nonlinear-optical response (advanced)
    "opt_nk": ("optics.nk", _VECN, None),
    "opt_eta": ("optics.eta", _FLOAT, "dimensionless"),
    "opt_hv_min": ("optics.hv_min", _FLOAT, "energy"),
    "opt_hv_max": ("optics.hv_max", _FLOAT, "energy"),
    "opt_n_hv": ("optics.n_hv", _INT, None),
    "opt_ne": ("optics.ne_per_cell", _INT, None),
    "opt_solver": ("optics.solver", _STR, None),
    "opt_n_harm": ("optics.n_harm", _INT, None),
    "opt_n_step": ("optics.n_step", _INT, None),
}

#: case-insensitive lookup (``kA``/``KA``/``ka`` all mean the same keyword)
KEYWORD_LOOKUP = {key.lower(): value for key, value in KEYWORDS.items()}

_HEX_COLOR = re.compile(r"#[0-9A-Fa-f]{3}(?:[0-9A-Fa-f]{3})?(?:[0-9A-Fa-f]{2})?\b")


class InputFileError(ValueError):
    """Malformed or unknown content in a floquet_soc input file."""


# ------------------------------------------------------------ value parsing
def _parse_scalar(token: str, kind: str, keyword: str, category,
                  source, lineno):
    try:
        if kind == _INT:
            return U.parse_int(token, source, lineno, keyword)
        if kind == _FLOAT:
            val = U.parse_physical(token, category, source, lineno, keyword)
            return math.radians(val) if category == "angle_deg" else val
        if kind == "theta_deg":
            val = U.parse_physical(token, "angle_deg", source, lineno, keyword)
            return math.tan(math.radians(val))
    except U.UnitError as exc:
        raise InputFileError(str(exc)) from exc
    raise InputFileError(f"{source}:{lineno}: {keyword}: "
                         f"unsupported value kind {kind!r}")


def _parse_value(raw: str, kind: str, keyword: str, category,
                 source, lineno):
    raw = raw.strip()
    try:
        if kind == _LIST_STR:
            return U.parse_list_str(raw, source, lineno, keyword)
        if kind == _BOOL:
            return U.parse_bool(raw, source, lineno, keyword)
        if kind == _STR:
            return U.parse_str(raw, source, lineno, keyword)
        if kind == _VEC:
            return U.parse_vec3(raw, source, lineno, keyword,
                                category or "dimensionless")
        if kind == _VECN:
            toks = raw.split()
            if not toks:
                raise InputFileError(
                    f"{source}:{lineno}: {keyword}: empty vector")
            return [U.parse_physical(t, category or "dimensionless",
                                     source, lineno, keyword) for t in toks]
        if kind == _LIST:
            return U.parse_list_float(raw, source, lineno, keyword,
                                      category or "dimensionless")
        if kind == _LIST_INT:
            toks = raw.split()
            return [U.parse_int(t, source, lineno, keyword) for t in toks]
        if kind == _RANGE:
            vals = U.parse_value_list(raw, source, lineno, keyword,
                                      category or "dimensionless")
            if category == "angle_deg":
                vals = [math.radians(v) for v in vals]
            return vals
        if kind == "window":
            vals = U.parse_list_float(raw, source, lineno, keyword,
                                      category or "energy")
            if len(vals) != 2 or vals[0] > vals[1]:
                raise InputFileError(
                    f"{source}:{lineno}: {keyword}: expected 'emin emax' "
                    f"with emin <= emax, got {raw!r}")
            return vals
        if kind == "grid_list":
            # semicolon-separated integer triples, e.g. "12 12 1 ; 24 24 1"
            grids = []
            for part in raw.split(";"):
                if part.strip():
                    grids.append(U.parse_vec3(part, source, lineno, keyword,
                                              "dimensionless"))
            return grids
    except U.UnitError as exc:
        raise InputFileError(str(exc)) from exc
    return _parse_scalar(raw, kind, keyword, category, source, lineno)


def _strip_comment(line: str) -> str:
    """Remove ``#``/``!`` comments, preserving leading hex colour values."""
    out = []
    quote = None
    after_eq = False
    value_start = True
    i = 0
    while i < len(line):
        char = line[i]
        if quote is not None:
            out.append(char)
            if char == quote:
                quote = None
            i += 1
            continue
        if char in "\"'":
            quote = char
            out.append(char)
            value_start = False
            i += 1
            continue
        if char == "=":
            after_eq = True
            value_start = True
            out.append(char)
            i += 1
            continue
        if char in "#!":
            if (char == "#" and after_eq and value_start
                    and _HEX_COLOR.match(line, i)):
                m = _HEX_COLOR.match(line, i)
                out.append(line[i:m.end()])
                i = m.end()
                value_start = False
                continue
            break
        if not char.isspace():
            value_start = False
        out.append(char)
        i += 1
    return "".join(out)


def parse_lines(text: str, source: str = "<input>") -> dict:
    """Parse the free-format keyword body into a raw config dict."""
    cfg = {}
    seen = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = _strip_comment(raw_line).strip()
        if not line:
            continue
        if "=" not in line:
            raise InputFileError(
                f"{source}:{lineno}: expected 'key = value', got {line!r}; "
                "correct format example: 'hw = 3.0 eV'")
        key, _, value = line.partition("=")
        key = key.strip().lower()
        value = value.strip()
        if not key:
            raise InputFileError(f"{source}:{lineno}: empty keyword")
        entry = KEYWORD_LOOKUP.get(key)
        if entry is None:
            raise InputFileError(
                f"{source}:{lineno}: unknown keyword {key!r}; known: "
                + ", ".join(sorted(KEYWORDS)))
        path, kind, category = entry
        if path in seen:
            first_line, first_key = seen[path]
            raise InputFileError(
                f"{source}:{lineno}: duplicate parameter {key!r} "
                f"(first given at {source}:{first_line} as {first_key!r}); "
                "each parameter may appear only once")
        seen[path] = (lineno, key)
        if kind == _KPATH:
            cfg[path] = _parse_kpath(value, source, lineno)
            continue
        parsed = _parse_value(value, kind, key, category, source, lineno)
        if parsed is None:
            continue
        _set_nested(cfg, path, parsed)
    return cfg


def _parse_kpath(value, source, lineno):
    """``label kx ky kz ; label kx ky kz ; ...`` -> kpath list of pairs."""
    segments = [seg.strip() for seg in value.split(";") if seg.strip()]
    if len(segments) < 2:
        raise InputFileError(
            f"{source}:{lineno}: kpath needs at least two nodes; correct "
            "format example: 'kpath = G 0 0 0 ; X 0.5 0 0 ; G 0 0 0'")
    kpath = []
    for seg in segments:
        tokens = seg.split()
        if len(tokens) != 4:
            raise InputFileError(
                f"{source}:{lineno}: kpath segment must be "
                f"'label kx ky kz', got {seg!r}; correct format example: "
                "'kpath = G 0 0 0 ; X 0.5 0 0 ; G 0 0 0'")
        label = tokens[0]
        try:
            kpt = [U.parse_physical(t, "dimensionless", source, lineno,
                                    "kpath") for t in tokens[1:]]
        except U.UnitError as exc:
            raise InputFileError(str(exc)) from exc
        kpath.append([label, kpt])
    return kpath


def _set_nested(cfg: dict, path: str, value) -> None:
    """Write ``value`` at the dotted ``path`` (blocks created as needed)."""
    parts = path.split(".")
    node = cfg
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def _apply_transforms(cfg: dict) -> dict:
    """Semantic wiring: occupancy alias, E0 conversion, spinor source."""
    # Occupancy: num_occupied (Wannier occupied spinor bands) and legacy
    # num_electrons (total electrons in the cell) are distinct concepts, but
    # for a spinor Wannier model one electron fills one spinor band (no
    # spin-degeneracy factor of 2 anywhere).  Keep num_electrons populated for
    # legacy callers so physics formulas are unchanged.
    occ = cfg.get("num_occupied_bands")
    ne = cfg.get("num_electrons")
    if occ is not None and ne is None:
        cfg["num_electrons"] = occ
    elif occ is None and ne is not None:
        cfg["num_occupied_bands"] = ne

    drv = cfg.get("drive", {})
    if drv.get("polarization") is None and drv.get("ellipticity") is not None:
        drv["polarization"] = "elliptical"
    # E0 [V/nm] = 10 * hw [eV] * kA [1/Ang] (single-axis peak field)
    e0 = drv.get("e0_v_nm")
    if e0 is not None:
        hw = drv.get("hw")
        implied = e0 / (10.0 * hw) if (hw and hw > 0) else None
        amp = drv.get("amplitude")
        gamma = drv.get("gamma")
        if implied is not None:
            if amp is not None and not math.isclose(amp, implied,
                                                    rel_tol=1e-8,
                                                    abs_tol=1e-12):
                raise InputFileError(
                    f"drive: E0={e0} V/nm implies kA={implied:.9g} 1/Ang "
                    f"at hw={hw} eV, but kA={amp}; these field-strength "
                    "inputs are inconsistent")
            if gamma is not None:
                a_ref = drv.get("a_ref")
                if a_ref is not None and not math.isclose(
                        gamma, implied * a_ref, rel_tol=1e-8, abs_tol=1e-12):
                    raise InputFileError(
                        f"drive: E0={e0} V/nm implies gamma="
                        f"{implied * a_ref:.9g} at hw={hw} eV, a_ref={a_ref} "
                        f"Ang, but gamma={gamma}; inputs are inconsistent")
                # Without a_ref at parse time, Drive.from_config checks gamma
                # against amplitude once the model's lattice is available.
            drv["amplitude"] = implied
        # Keep drive.e0_v_nm: field scans with scan_hw = [...] and a scalar
        # E0 need the E0 value per photon energy at scan time (when hw is a
        # list it cannot be converted to kA during parsing).
    files = cfg.get("files", {})
    if files.get("spn"):
        spin = cfg.setdefault("spin", {})
        spin.setdefault("file", files["spn"])
        spin.setdefault("source", "spn")
    return cfg


def parse_input(text: str, source: str = "<input>") -> dict:
    """Parse an input file body and return the canonical config dict."""
    cfg = parse_lines(text, source)
    return _apply_transforms(cfg)


def load_input_file(path: str) -> dict:
    """Parse an input file, auto-discover Wannier files and resolve paths."""
    with open(path, encoding="utf-8-sig") as handle:
        text = handle.read()
    cfg = parse_input(text, source=path)
    cfg["_config_dir"] = os.path.dirname(os.path.abspath(path))
    from .model_factory import resolve_config_paths, validate_cfg  # noqa: PLC0415
    resolve_config_paths(cfg)
    validate_cfg(cfg)
    return cfg
