# -*- coding: utf-8 -*-
"""Wannier90-style input file for floquet_soc.

The framework is driven by one free-format input file (like ``wannier90.win``
or a VASP ``INCAR``): every keyword is ``key = value``, comments start with
``#`` or ``!``, and the whole calculation -- material Wannier files, the
periodic drive, and the requested calculation types -- is specified in the
file.  Running it is a single command::

    floquet-soc run floquet.in

The parser maps flat keywords onto the canonical nested config dict that the
rest of the framework validates through
:class:`floquet_soc.core.config_schema.ConfigSchema` (unknown keys are
refused there, so a typo in the input file is an error, never a silently
ignored option).  JSON configuration files stay fully supported.

Example::

    # Example: Floquet bands and light-dressed hr export
    calc          = validate bands export_dressed
    name          = example
    kind          = wannier90
    root          = ./my_material
    win           = wannier90.win
    hr            = wannier90_hr.dat
    num_electrons = 1
    kpath         = G 0.0 0.0 0.0 ; X 0.5 0.0 0.0 ; M 0.5 0.5 0.0 ; G 0.0 0.0 0.0
    nk_seg        = 20

    polarization  = circular
    hw            = 2.0
    gamma         = 0.5
    sign          = 1

    n_step        = 120
    m_sp          = 8
    pmax          = 4
"""
from __future__ import annotations

import math
import os

# ------------------------------------------------------------ keyword table
# Each entry maps an input keyword to (config_path, kind).  ``kind`` selects
# the value parser; paths are resolved later by ``resolve_config_paths``.
_STR = "str"
_INT = "int"
_FLOAT = "float"
_BOOL = "bool"
_VEC = "vec"       # whitespace separated numbers -> list
_LIST = "list"     # comma separated numbers -> list
_KPATH = "kpath"   # "G 0 0 0 ; X 0.5 0 0 ; ..." segments

KEYWORDS = {
    # calculation
    "calc": ("calc", "list_str"),
    # material identity / Wannier files
    "name": ("name", _STR),
    "kind": ("kind", _STR),
    "root": ("root", _STR),
    "win": ("files.win", _STR),
    "hr": ("files.hr", _STR),
    "chk": ("files.chk", _STR),
    "eig": ("files.eig", _STR),
    "spn": ("files.spn", _STR),
    "centres": ("files.centres", _STR),
    "wsvec": ("files.wsvec", _STR),
    "wout": ("files.wout", _STR),
    "use_ws_distance": ("files.wsvec_use_ws_distance", _BOOL),
    "num_electrons": ("num_electrons", _INT),
    "num_wann": ("num_wann", _INT),
    "fermi_ev": ("fermi_ev", _FLOAT),
    "nk_seg": ("nk_seg", _INT),
    "kpath": ("kpath", _KPATH),
    # analytic validation models (kind = analytic)
    "model_type": ("model.type", _STR),
    "model_g": ("model.g", _FLOAT),
    "model_q0": ("model.q0", _FLOAT),
    "model_sign": ("model.sign", _INT),
    "model_alpha": ("model.alpha", _FLOAT),
    "model_beta": ("model.beta", _FLOAT),
    "model_hbar2_over_2m": ("model.hbar2_over_2m", _FLOAT),
    # spin operator
    "spin_source": ("spin.source", _STR),
    # periodic drive
    "polarization": ("drive.polarization", _STR),
    "hw": ("drive.hw", _FLOAT),
    "gamma": ("drive.gamma", _FLOAT),
    "ellipticity": ("drive.ellipticity", _FLOAT),
    "phi": ("drive.phi", _FLOAT),
    "phi_deg": ("drive.phi", "deg"),
    "sign": ("drive.sign", _INT),
    "e1": ("drive.e1", _VEC),
    "e2": ("drive.e2", _VEC),
    "a_ref": ("drive.a_ref", _FLOAT),
    "kA": ("drive.amplitude", _FLOAT),   # e A0 / hbar in 1/Angstrom
    "theta_deg": ("drive.ellipticity", "theta_deg"),
    # numerics shared by the Floquet solvers
    "n_step": ("numerics.n_step", _INT),
    "m_sp": ("numerics.m_sp", _INT),
    "pmax": ("numerics.pmax", _INT),
    # mNOSP nonlinear-optical response block (calc = mnosp)
    "opt_nk": ("optics.nk", _VEC),
    "opt_eta": ("optics.eta", _FLOAT),
    "opt_hv_min": ("optics.hv_min", _FLOAT),
    "opt_hv_max": ("optics.hv_max", _FLOAT),
    "opt_n_hv": ("optics.n_hv", _INT),
    "opt_ne": ("optics.ne_per_cell", _INT),
    "opt_solver": ("optics.solver", _STR),
    "opt_n_harm": ("optics.n_harm", _INT),
    "opt_n_step": ("optics.n_step", _INT),
}

#: case-insensitive lookup (``kA``/``KA``/``ka`` all mean the same keyword)
KEYWORD_LOOKUP = {key.lower(): value for key, value in KEYWORDS.items()}

class InputFileError(ValueError):
    """Malformed or unknown content in a floquet_soc input file."""


# ------------------------------------------------------------ value parsing
def _parse_scalar(token: str, kind: str, keyword: str):
    """Parse one value token according to ``kind`` (numbers only)."""
    try:
        if kind in (_INT,):
            return int(token)
        if kind in (_FLOAT, "deg"):
            value = float(token)
            return value if kind == _FLOAT else math.radians(value)
    except ValueError:
        pass
    raise InputFileError(
        f"keyword {keyword!r}: expected a number, got {token!r}")


def _strip_units(token: str, keyword: str) -> str:
    """Accept harmless unit suffixes (eV, Ang/AA, 1/Ang); reject unknown ones."""
    body = token
    for suffix in ("1/ang", "1/aa", "ang", "aa", "ev", "mev", "deg"):
        low = token.lower()
        if low.endswith(suffix) and len(low) > len(suffix):
            # suffix must not merge with the number: "0.5ev" ok, "2deg" ok
            body = token[: -len(suffix)]
            break
    return body


def _parse_value(raw: str, kind: str, keyword: str):
    raw = raw.strip()
    if kind == "list_str":
        items = [item for item in raw.replace(",", " ").split() if item]
        if not items:
            raise InputFileError(f"keyword {keyword!r}: empty list")
        return items
    if kind == "theta_deg":
        # polar angle in degrees -> ellipticity ratio Ay/Ax = tan(theta)
        value = _parse_scalar(raw, _FLOAT, keyword)
        return math.tan(math.radians(value))
    if kind in (_VEC,):
        tokens = raw.split()
        return [_parse_scalar(_strip_units(t, keyword), _FLOAT, keyword)
                for t in tokens]
    if kind == _LIST:
        items = [item.strip() for item in raw.split(",") if item.strip()]
        return [_parse_scalar(_strip_units(i, keyword), _FLOAT, keyword)
                for i in items]
    if kind == _BOOL:
        low = raw.lower()
        if low in ("true", ".true.", "t", "yes", "1"):
            return True
        if low in ("false", ".false.", "f", "no", "0"):
            return False
        raise InputFileError(
            f"keyword {keyword!r}: expected .true./.false., got {raw!r}")
    if kind in (_STR,):
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
            return raw[1:-1]
        return raw
    return _parse_scalar(_strip_units(raw, keyword), kind, keyword)


def _strip_comment(line: str) -> str:
    """Remove trailing comments (``#`` and ``!``), honouring quotes."""
    out = []
    quote = None
    for char in line:
        if quote is not None:
            out.append(char)
            if char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
            out.append(char)
            continue
        if char in "#!":
            break
        out.append(char)
    return "".join(out)


def parse_lines(text: str, source: str = "<input>") -> dict:
    """Parse the free-format keyword body into a raw config dict.

    Multi-line vectors are not supported (one keyword per line, Wannier90
    style).  ``kpath`` uses ``;`` separators::

        kpath = G 0.0 0.0 0.0 ; X 0.5 0.0 0.0 ; G 0.0 0.0 0.0
    """
    cfg = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = _strip_comment(raw_line).strip()
        if not line:
            continue
        if "=" not in line:
            raise InputFileError(
                f"{source}:{lineno}: expected 'key = value', got {line!r}")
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
        path, kind = entry
        if kind == _KPATH:
            parsed = _parse_kpath(value, source, lineno)
            cfg[path] = parsed
            continue
        parsed = _parse_value(value, kind, key)
        if parsed is None:
            continue
        if path == "calc" and isinstance(parsed, str):
            parsed = [parsed]
        _set_nested(cfg, path, parsed)
    return cfg


def _parse_kpath(value, source, lineno):
    """``label kx ky kz ; label kx ky kz ; ...`` -> kpath list of pairs."""
    segments = [seg.strip() for seg in value.split(";") if seg.strip()]
    kpath = []
    for seg in segments:
        tokens = seg.split()
        if len(tokens) != 4:
            raise InputFileError(
                f"{source}:{lineno}: kpath segment must be "
                f"'label kx ky kz', got {seg!r}")
        label = tokens[0]
        try:
            kpt = [float(t) for t in tokens[1:]]
        except ValueError:
            raise InputFileError(
                f"{source}:{lineno}: bad k point in kpath segment {seg!r}")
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
    """Post-processing: an ellipticity implies elliptical polarization; the
    ``spn`` keyword wires the spin-operator block."""
    drv = cfg.get("drive", {})
    if drv.get("polarization") is None and drv.get("ellipticity") is not None:
        drv["polarization"] = "elliptical"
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
    """Parse an input file and resolve all paths (like ``load_config``).

    The returned dict carries ``_config_dir`` (the input file's directory)
    and resolved absolute ``files.*`` / ``spin.*`` paths, so it can be handed
    straight to ``build_model`` and the config schema.
    """
    with open(path, encoding="utf-8-sig") as handle:
        text = handle.read()
    cfg = parse_input(text, source=path)
    cfg["_config_dir"] = os.path.dirname(os.path.abspath(path))
    # path resolution shared with model_factory.load_config
    from .model_factory import resolve_config_paths, validate_cfg  # noqa: PLC0415
    resolve_config_paths(cfg)
    validate_cfg(cfg)
    return cfg
