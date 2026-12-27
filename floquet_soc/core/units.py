# -*- coding: utf-8 -*-
"""Strict, physics-aware unit parsing for ``floquet.in`` (v0.4.0).

Every numeric parameter belongs to one physical category with an explicit set
of accepted unit suffixes.  Category mismatches (e.g. ``hw = 2 Ang`` or
``kA = 1500 meV``) are rejected with file, line, keyword and a correct-format
example -- never silently stripped into a bare float.

Categories
----------
* ``energy``            -> eV (accepts eV, meV, ueV, μeV)
* ``inv_length``        -> 1/Angstrom (accepts 1/Ang, Ang^-1, 1/AA, ...)
* ``length``            -> Angstrom (accepts Ang, AA, Å)
* ``dimensionless``     -> bare number only
* ``angle_rad``         -> radians (accepts rad, deg -> converted)
* ``angle_deg``         -> degrees (accepts deg, rad -> converted)
* ``electric_field``    -> V/nm (accepts V/nm)
* ``int`` / ``float`` / ``bool`` / ``str`` / ``path`` / ``vec3`` / ``list``
"""
from __future__ import annotations

import math
import re

#: Canonical conversion factors to the internal unit.
ENERGY_TO_EV = {
    "ev": 1.0,
    "mev": 1.0e-3,
    "uev": 1.0e-6,
    "μev": 1.0e-6,
    "µev": 1.0e-6,
}
INV_LENGTH_TO_INV_ANG = {
    "1/ang": 1.0, "ang^-1": 1.0, "ang-1": 1.0, "1/aa": 1.0,
    "aa^-1": 1.0, "1/å": 1.0, "å^-1": 1.0,
}
LENGTH_TO_ANG = {"ang": 1.0, "aa": 1.0, "å": 1.0}
FIELD_TO_V_NM = {"v/nm": 1.0, "v/ang": 10.0}

#: Examples shown in error messages, per category.
EXAMPLES = {
    "energy": "'hw = 3.0 eV' or 'hw = 1500 meV'",
    "inv_length": "'kA = 0.05 1/Ang' or 'kA = 0.05'",
    "length": "'a_ref = 3.0 Ang' or 'a_ref = 3.0'",
    "dimensionless": "'gamma = 0.25' (no units)",
    "angle_rad": "'phi = 1.5708 rad' or 'phi = 90 deg' (or 'phi_deg = 90')",
    "angle_deg": "'phi_deg = 90' or 'theta_deg = 45'",
    "electric_field": "'E0 = 1.5 V/nm'",
    "int": "'nk_seg = 40' (integer)",
    "float": "'fermi_ev = 0.0' (number)",
    "bool": "'do_quasi = true' or 'do_quasi = false'",
    "str": "'polarization = circular'",
    "vec3": "'e1 = 1 0 0' (three numbers)",
    "list_float": "'scan_kA = 0.00:0.10:0.02' or 'scan_hw = 1.5, 3.0, 5.0'",
    "list_int": "'scan_nk = 24 24 1'",
    "list_str": "'calc = bands export_dressed'",
    "kpath": "'kpath = G 0 0 0 ; X 0.5 0 0 ; G 0 0 0'",
}


class UnitError(ValueError):
    """Physics-category or unit conversion failure in an input file."""

    def __init__(self, source, line, key, message, category=None):
        self.source = source
        self.line = line
        self.key = key
        self.category = category
        example = EXAMPLES.get(category)
        loc = f"{source}:{line}" if source else "<input>"
        text = f"{loc}: {key}: {message}"
        if example:
            text += f"; correct format example: {example}"
        super().__init__(text)


def format_error(source, line, key, message, category=None):
    """Construct a located :class:`UnitError`."""
    return UnitError(source, line, key, message, category)


def _split_number_unit(token: str):
    """Split a numeric token into (number_str, unit_str)."""
    token = token.strip()
    m = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?)(.*)",
                     token)
    if m is None:
        return None, None
    num = m.group(1).replace("D", "e").replace("d", "e")
    unit = m.group(2).strip().lower()
    return num, unit


def parse_physical(raw: str, category: str, source=None, line=None,
                   key=None) -> float:
    """Parse ``raw`` as a physical quantity in ``category`` -> canonical float."""
    num, unit = _split_number_unit(raw)
    if num is None:
        raise format_error(source, line, key,
                           f"cannot parse {raw!r} as a number", category)
    value = float(num)
    # A bare number takes the canonical unit of its category (backwards
    # compatible with v0.3.2 inputs).  A *wrong* unit is always rejected.
    if category == "energy":
        if unit == "":
            return value
        if unit not in ENERGY_TO_EV:
            raise format_error(
                source, line, key,
                f"energy parameter cannot use unit {unit or '(none)'!r} "
                f"(accepted: eV, meV, ueV)", category)
        return value * ENERGY_TO_EV[unit]
    if category == "inv_length":
        if unit == "":
            return value
        if unit not in INV_LENGTH_TO_INV_ANG:
            raise format_error(
                source, line, key,
                f"inverse-length parameter cannot use unit "
                f"{unit or '(none)'!r} (accepted: 1/Ang, Ang^-1, 1/AA)",
                category)
        return value * INV_LENGTH_TO_INV_ANG[unit]
    if category == "length":
        if unit == "":
            return value
        if unit not in LENGTH_TO_ANG:
            raise format_error(
                source, line, key,
                f"length parameter cannot use unit {unit or '(none)'!r} "
                f"(accepted: Ang, AA)", category)
        return value * LENGTH_TO_ANG[unit]
    if category == "electric_field":
        if unit == "":
            return value
        if unit not in FIELD_TO_V_NM:
            raise format_error(
                source, line, key,
                f"electric-field parameter cannot use unit "
                f"{unit or '(none)'!r} (accepted: V/nm)", category)
        return value * FIELD_TO_V_NM[unit]
    if category == "dimensionless":
        if unit:
            raise format_error(
                source, line, key,
                f"dimensionless parameter must not carry unit {unit!r}",
                category)
        return value
    if category == "angle_rad":
        if unit in ("", "rad", "radians", "r"):
            return value
        if unit in ("deg", "degrees", "°"):
            return math.radians(value)
        raise format_error(
            source, line, key,
            f"angle parameter cannot use unit {unit!r} "
            f"(accepted: rad, deg)", category)
    if category == "angle_deg":
        if unit in ("", "deg", "degrees", "°"):
            return value
        if unit in ("rad", "radians", "r"):
            return math.degrees(value)
        raise format_error(
            source, line, key,
            f"angle parameter cannot use unit {unit!r} "
            f"(accepted: deg, rad)", category)
    if category == "float":
        if unit:
            raise format_error(
                source, line, key,
                f"plain numeric parameter cannot carry unit {unit!r}",
                category)
        return value
    raise ValueError(f"unknown physical category {category!r}")


def parse_int(raw: str, source=None, line=None, key=None) -> int:
    num, unit = _split_number_unit(raw.strip())
    if num is None or unit or ("." in num) or ("e" in num.lower()):
        raise format_error(source, line, key,
                           f"expected an integer, got {raw!r}", "int")
    return int(num)


def parse_bool(raw: str, source=None, line=None, key=None) -> bool:
    low = raw.strip().lower()
    if low in ("true", ".true.", "t", "yes", "1"):
        return True
    if low in ("false", ".false.", "f", "no", "0"):
        return False
    raise format_error(source, line, key,
                       f"expected true/false, got {raw!r}", "bool")


def parse_str(raw: str, source=None, line=None, key=None) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        return raw[1:-1]
    if not raw:
        raise format_error(source, line, key, "empty value", "str")
    return raw


def parse_list_str(raw: str, source=None, line=None, key=None) -> list[str]:
    items = [it for it in raw.replace(";", " ").replace(",", " ").split()
             if it]
    if not items:
        raise format_error(source, line, key, "empty list", "list_str")
    return items


def parse_vec3(raw: str, source=None, line=None, key=None,
               category="dimensionless") -> list[float]:
    toks = raw.split()
    if len(toks) != 3:
        raise format_error(source, line, key,
                           f"expected 3 components, got {len(toks)}", "vec3")
    return [parse_physical(t, category, source, line, key) for t in toks]


def parse_list_float(raw: str, source=None, line=None, key=None,
                     category="dimensionless") -> list[float]:
    items = [it.strip() for it in raw.split(",") if it.strip()]
    if not items:
        raise format_error(source, line, key, "empty list", "list_float")
    return [parse_physical(it, category, source, line, key) for it in items]


def parse_range(raw: str, source=None, line=None, key=None,
                category="dimensionless"):
    """Parse ``start:stop:step`` -> list of values (inclusive stop).

    Uses an integer counter to avoid floating-point endpoint drift.
    """
    parts = [p.strip() for p in raw.split(":")]
    if len(parts) != 3:
        raise format_error(
            source, line, key,
            f"expected 'start:stop:step', got {raw!r}", "list_float")
    start, stop, step = [parse_physical(p, category, source, line, key)
                         for p in parts]
    if step == 0 or (stop - start) * step < 0:
        raise format_error(
            source, line, key,
            f"invalid range start:stop:step = {raw!r} (step must advance "
            f"from start toward stop)", "list_float")
    n = int(math.floor((stop - start) / step + 1.0e-9)) + 1
    vals = [start + i * step for i in range(n)]
    if (stop - start) > 0 and vals[-1] < stop - 1e-12 * max(1.0, abs(stop)):
        vals.append(stop)
    elif (stop - start) < 0 and vals[-1] > stop + 1e-12 * max(1.0, abs(stop)):
        vals.append(stop)
    return vals


def parse_value_list(raw: str, source=None, line=None, key=None,
                     category="dimensionless") -> list[float]:
    """Parse comma-separated values and/or ``start:stop:step`` ranges."""
    if ":" in raw:
        return parse_range(raw, source, line, key, category)
    return parse_list_float(raw, source, line, key, category)
