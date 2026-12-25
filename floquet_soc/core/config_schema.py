# -*- coding: utf-8 -*-
"""Strongly typed material-config schema.

The config file used to be validated by two module-level string sets plus a
handful of ad-hoc range checks inside :mod:`floquet_soc.core.model_factory`.
That is classic primitive obsession: ``"polarization": "ciruclar"`` or
``"m_sp": 1`` was either silently ignored (every ``cfg.get`` falls back to a
default) or caught late by an unrelated code path, and nothing in the type
system said which fields a block may contain.

This module owns the schema instead:

* :data:`_KNOWN_TOP_LEVEL_KEYS` / :data:`_KNOWN_SUBKEYS` -- the authoritative
  allowlists (still re-exported from ``core.model_factory`` so existing
  imports keep working);
* one frozen dataclass per config block (:class:`FilesConfig`,
  :class:`SpinConfig`, :class:`DriveConfig`, :class:`NumericsConfig`,
  :class:`KmeshConfig`, :class:`SystemConfig`, :class:`ModelConfig`);
* :class:`BandInfo` -- the gap-edge band set and its labels, built from
  :func:`floquet_soc.observables.floquet_points.target_bands` so that there
  is exactly one definition of "VBM"/"CBM" in the code base;
* :class:`ConfigSchema` -- the aggregate.  :meth:`ConfigSchema.to_dict`
  returns a *plain dict with the original key names*, because hundreds of
  ``cfg.get(...)`` call sites (cli, observables, workflows, benchmarks) must
  keep reading a config the same way.  The typed objects are a validation and
  authoring layer, never the storage format handed to the rest of the code.

Design rules
------------
* Every section remembers which keys the file actually supplied
  (``_present``), so ``to_dict()`` reproduces the input exactly -- a config
  that omits ``drive.hw`` stays a dict without that key instead of gaining a
  ``None``.
* Unknown top-level keys and unknown sub-keys are refused with the same
  readable message as before, listing the known keys.
* Range checks are equal to or stricter than the historical
  ``validate_cfg``: ``gamma >= 0``, ``m_sp >= 2``, ``n_step >= 1``,
  ``jobs >= 1``, plus positivity of physical quantities (``drive.hw > 0``,
  ``a_ref > 0``) and enum membership for ``kind`` / ``spin.source`` /
  ``drive.polarization``.
"""
from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any

__all__ = [
    "BandInfo",
    "ConfigSchema",
    "DriveConfig",
    "EdgeConfig",
    "FilesConfig",
    "KmeshConfig",
    "ModelConfig",
    "ModelKind",
    "NumericsConfig",
    "Polarization",
    "ScanTopologyConfig",
    "SpinConfig",
    "SpinSource",
    "SystemConfig",
    "TopologyConfig",
    "TopoSolver",
]


# ------------------------------------------------------------------ allowlists
# Top-level keys the framework understands.  Everything else is refused: a
# misspelled key is silently ignored by every ``cfg.get``, which is the single
# most common source of "the config looks right but does nothing".
# ``_root`` / ``_config_dir`` are injected by ``model_factory.load_config`` and
# are part of the in-memory contract, so they are legal keys too.
_KNOWN_TOP_LEVEL_KEYS = frozenset({
    "name", "kind", "model", "root", "files", "spin", "drive", "numerics",
    "kmesh", "kmesh_pst", "kmesh_spin_floquet", "kplane", "kpath", "nk_seg",
    "num_electrons", "num_occupied", "num_wann", "band_window", "system",
    "jobs",
    "soc", "pst", "rashba_fit", "scan", "converge", "spectrum", "notes",
    "floquet_match_tol", "floquet_sigma", "spin_inplane_ratio",
    "spin_plot_band", "fermi_ev",
    "calc", "topology", "edge", "scan_topology", "optics",
    "_root", "_config_dir",
})

# Sub-dict keys the framework reads.  A misspelled sub-key is silently ignored
# by every ``block.get("k")`` and wastes hours; refuse it like top-level keys.
# This is the authoritative allowlist -- extend it here when a new option is
# added, then document it in docs/CONFIG_REFERENCE.md.
_KNOWN_SUBKEYS = {
    "files": frozenset({
        "win", "hr", "centres", "chk", "eig", "spn", "amn", "mmn", "wsvec",
        "wout", "bands_ref", "bands_ref_kpt", "wsvec_use_ws_distance",
        "poscar", "u_mat", "u_dis_mat",
    }),
    "spin": frozenset({"source", "file", "chk", "eig", "u_mat", "u_dis_mat",
                       "notes"}),
    "drive": frozenset({"hw", "gamma", "polarization", "sign", "a_ref",
                        "ratio", "phi", "e1", "e2", "ellipticity",
                        "amplitude"}),
    "numerics": frozenset({"n_step", "m_sp", "pmax"}),
    "kmesh": frozenset({"n", "kmax", "dk", "kind"}),
    "kmesh_pst": frozenset({"n", "kmax", "dk", "kind"}),
    "kmesh_spin_floquet": frozenset({"n", "kmax", "dk", "kind"}),
    "scan": frozenset({"hw", "gamma", "kpt", "n_step", "m_sp", "window"}),
    "converge": frozenset({"kpt", "n_step", "m_sp", "window", "tol_ebar",
                           "tol_spin", "tol_wsum"}),
    "rashba_fit": frozenset({"anchor", "direction", "nk", "kmax", "kmin",
                             "step", "r2_thr", "alpha_ratio_thr",
                             "split_r2_thr", "fallback_kmax",
                             "direction_label"}),
    "system": frozenset({"type", "inversion", "time_reversal"}),
    "soc": frozenset({"emin", "emax", "max_gap"}),
    "pst": frozenset({"bands", "min_polarization", "min_splitting"}),
    "spectrum": frozenset({"nE", "emin", "emax", "sigma"}),
    "topology": frozenset({"nk", "solver", "n_harm", "pmax", "emin", "emax",
                           "nE", "spin", "occupied"}),
    "edge": frozenset({"along", "nk", "emin", "emax", "nE", "delta", "solver",
                       "n_harm", "pmax", "occupied"}),
    "scan_topology": frozenset({"param", "from", "to", "n", "nk", "solver",
                                "n_harm", "pmax", "occupied"}),
    "optics": frozenset({"nk", "eta", "hv_min", "hv_max", "n_hv",
                         "ne_per_cell", "solver", "n_harm", "n_step"}),
    "model": frozenset({"type", "hbar2_over_2m", "alpha", "beta",
                        "t", "lambda_so", "lambda_r", "a"}),
}


# ---------------------------------------------------------------------- enums
class ModelKind(str, Enum):
    """What kind of Hamiltonian ``build_model`` should construct."""

    WANNIER90 = "wannier90"
    ANALYTIC = "analytic"


class SpinSource(str, Enum):
    """Where the spin operator comes from."""

    PAULI = "pauli"          # exact Pauli matrices, analytic models
    SPN = "spn"              # Wannier90/VASP .spn rotated with chk/eig


class Polarization(str, Enum):
    """Accepted ``drive.polarization`` spellings.

    The set is exactly the union of what the two consumers accept:

    * :class:`floquet_soc.drives.peierls.Drive` -- ``linear``, ``circular``,
      ``elliptical`` (the canonical form stored in ``Drive``);
    * :func:`floquet_soc.observables.floquet_points.make_drive` -- the
      shorthand aliases ``circ+``/``circ-`` (and their ``sigma±``/``s±``/
      ``circular±`` spellings) plus ``lin``.

    ``circ+``/``circ-`` are handedness shorthands: they build the canonical
    ``circular`` drive with ``sign=+1``/``-1``.  They are listed here so a
    config can say what the CLI says; the enum is the accepted vocabulary,
    not a second implementation of it.
    """

    LINEAR = "linear"
    LIN = "lin"
    CIRCULAR = "circular"
    ELLIPTICAL = "elliptical"
    CIRC_PLUS = "circ+"
    SIGMA_PLUS = "sigma+"
    S_PLUS = "s+"
    CIRCULAR_PLUS = "circular+"
    CIRC_MINUS = "circ-"
    SIGMA_MINUS = "sigma-"
    S_MINUS = "s-"
    CIRCULAR_MINUS = "circular-"


class TopoSolver(str, Enum):
    """Which Hamiltonian the topology/edge diagnostics act on."""

    STATIC = "static"        # plain H(k), no drive applied
    EFFECTIVE = "effective"  # high-frequency van Vleck H_eff(k)
    SAMBE = "sambe"          # full Floquet (Sambe) Hamiltonian


def _parse_enum(enum_cls, value, key):
    if value is None:
        return None
    if isinstance(value, enum_cls):
        return value
    raw = str(value).strip().lower()
    for member in enum_cls:
        if member.value == raw:
            return member
    known = ", ".join(repr(m.value) for m in enum_cls)
    raise ValueError(f"{key} must be one of: {known}; got {value!r}")


# -------------------------------------------------------------- scalar helpers
def _as_str(value, key):
    """str|None.  ``os.PathLike`` is accepted and normalized to ``str``."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a string, got {value!r}")
    if isinstance(value, str):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    raise ValueError(f"{key} must be a string, got {value!r}")


def _as_bool(value, key):
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be true/false, got {value!r}")
    return value


def _as_int(value, key, *, minimum=None):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} is not a number: {value!r}")
    number = int(value)
    if number != value:
        raise ValueError(f"{key} must be an integer, got {value!r}")
    if minimum is not None and number < minimum:
        raise ValueError(f"{key} must be >= {minimum}, got {value!r}")
    return number


def _as_float(value, key, *, minimum=None, strictly_positive=False):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} is not a number: {value!r}")
    number = float(value)
    if minimum is not None and number < minimum:
        raise ValueError(f"{key} must be >= {minimum}, got {value!r}")
    if strictly_positive and not number > 0.0:
        raise ValueError(f"{key} must be > 0, got {value!r}")
    return number


def _as_vector(value, key, *, length=3):
    """Fixed-length numeric vector, kept as a tuple (JSON lists on output)."""
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(
            f"{key} must be a sequence of {length} numbers, got {value!r}")
    items = tuple(value)
    if len(items) != length:
        raise ValueError(
            f"{key} must have {length} components, got {len(items)}: "
            f"{value!r}")
    return tuple(_as_float(item, f"{key}[{i}]", minimum=None)
                 for i, item in enumerate(items))


def _as_block(data, block):
    """Return the raw mapping of a config block, or ``{}`` when absent."""
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ValueError(
            f"config[{block!r}] must be an object, got "
            f"{type(data).__name__}")
    return data


def _check_subkeys(block, data):
    allowed = _KNOWN_SUBKEYS[block]
    bad = sorted(set(data) - allowed)
    if bad:
        raise ValueError(
            f"unknown key(s) in config[{block!r}]: {', '.join(bad)}; "
            f"known: {', '.join(sorted(allowed))}")
    return data


def _plain(value):
    """Serialize a typed value back to JSON-shaped plain Python objects."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, _Section):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return copy.deepcopy(value)


# -------------------------------------------------------------------- base
@dataclass(frozen=True)
class _Section:
    """Base for typed config blocks.

    ``_present`` records which keys the input actually contained; it is what
    makes :meth:`to_dict` a faithful round trip instead of a dump of default
    values.
    """

    _present: frozenset = field(default=frozenset(), repr=False,
                                compare=False)

    def to_dict(self):
        """Plain dict of the supplied keys, in field (i.e. file) order."""
        out = {}
        for item in fields(self):
            if item.name == "_present":
                continue
            if item.name not in self._present:
                continue
            out[item.name] = _plain(getattr(self, item.name))
        return out


# -------------------------------------------------------------------- files
@dataclass(frozen=True)
class FilesConfig(_Section):
    """``files`` block: input file names relative to ``root``.

    Paths stay ``str|None`` -- they are paths, not typed objects; the
    resolution to absolute paths lives in ``model_factory.load_config``.
    """

    win: str | None = None
    hr: str | None = None
    centres: str | None = None
    chk: str | None = None
    eig: str | None = None
    spn: str | None = None
    amn: str | None = None
    mmn: str | None = None
    wsvec: str | None = None
    wout: str | None = None
    bands_ref: str | None = None
    bands_ref_kpt: str | None = None
    poscar: str | None = None
    wsvec_use_ws_distance: bool | None = None
    #: ``seedname_u.mat`` / ``seedname_u_dis.mat``: the alternative transform
    #: source for ``WannierModel.from_u_mat`` (a run that kept
    #: ``write_u_matrices = .true.`` output but no ``.chk``).  Distinct from the
    #: ``spin.u_mat``/``spin.u_dis_mat`` keys, which only feed the spin-operator
    #: rotation; these build the Hamiltonian model itself.
    u_mat: str | None = None
    u_dis_mat: str | None = None

    @classmethod
    def from_dict(cls, data):
        data = _check_subkeys("files", _as_block(data, "files"))
        return cls(
            win=_as_str(data.get("win"), "files.win"),
            hr=_as_str(data.get("hr"), "files.hr"),
            centres=_as_str(data.get("centres"), "files.centres"),
            chk=_as_str(data.get("chk"), "files.chk"),
            eig=_as_str(data.get("eig"), "files.eig"),
            spn=_as_str(data.get("spn"), "files.spn"),
            amn=_as_str(data.get("amn"), "files.amn"),
            mmn=_as_str(data.get("mmn"), "files.mmn"),
            wsvec=_as_str(data.get("wsvec"), "files.wsvec"),
            wout=_as_str(data.get("wout"), "files.wout"),
            bands_ref=_as_str(data.get("bands_ref"), "files.bands_ref"),
            bands_ref_kpt=_as_str(data.get("bands_ref_kpt"),
                                  "files.bands_ref_kpt"),
            poscar=_as_str(data.get("poscar"), "files.poscar"),
            u_mat=_as_str(data.get("u_mat"), "files.u_mat"),
            u_dis_mat=_as_str(data.get("u_dis_mat"), "files.u_dis_mat"),
            wsvec_use_ws_distance=_as_bool(
                data.get("wsvec_use_ws_distance"),
                "files.wsvec_use_ws_distance"),
            _present=frozenset(data),
        )


# --------------------------------------------------------------------- spin
@dataclass(frozen=True)
class SpinConfig(_Section):
    """``spin`` block: spin-operator source and the files it needs."""

    source: SpinSource | None = None
    file: str | None = None
    chk: str | None = None
    eig: str | None = None
    u_mat: str | None = None
    u_dis_mat: str | None = None
    notes: str | None = None

    @classmethod
    def from_dict(cls, data):
        data = _check_subkeys("spin", _as_block(data, "spin"))
        return cls(
            source=_parse_enum(SpinSource, data.get("source"),
                               "spin.source"),
            file=_as_str(data.get("file"), "spin.file"),
            chk=_as_str(data.get("chk"), "spin.chk"),
            eig=_as_str(data.get("eig"), "spin.eig"),
            u_mat=_as_str(data.get("u_mat"), "spin.u_mat"),
            u_dis_mat=_as_str(data.get("u_dis_mat"), "spin.u_dis_mat"),
            notes=_as_str(data.get("notes"), "spin.notes"),
            _present=frozenset(data),
        )


# -------------------------------------------------------------------- drive
@dataclass(frozen=True)
class DriveConfig(_Section):
    """``drive`` block: monochromatic Peierls drive parameters.

    ``polarization`` is the only field with a closed vocabulary; the
    remaining fields are the numbers/vectors ``Drive`` consumes.
    """

    hw: float | None = None
    gamma: float | None = None
    polarization: Polarization | None = None
    sign: int | None = None
    a_ref: float | None = None
    ratio: float | None = None
    phi: float | None = None
    e1: tuple | None = None
    e2: tuple | None = None
    ellipticity: float | None = None
    amplitude: float | None = None

    @classmethod
    def from_dict(cls, data):
        data = _check_subkeys("drive", _as_block(data, "drive"))
        gamma = _as_float(data.get("gamma"), "drive.gamma", minimum=0)
        amplitude = _as_float(data.get("amplitude"), "drive.amplitude",
                              minimum=0)
        a_ref = _as_float(data.get("a_ref"), "drive.a_ref",
                          strictly_positive=True)
        if gamma is not None and amplitude is not None and gamma != 0.0:
            # gamma = amplitude * a_ref with a_ref = |a1| when not given
            ref = a_ref if a_ref is not None else 1.0
            if abs(gamma - amplitude * ref) > 1e-9 * max(1.0, abs(gamma)):
                raise ValueError(
                    f"drive.gamma={gamma} and drive.amplitude={amplitude} "
                    f"are inconsistent (gamma = amplitude*a_ref = "
                    f"{amplitude * ref}); q0/gamma/E_peak must have one "
                    f"source")
        return cls(
            hw=_as_float(data.get("hw"), "drive.hw", strictly_positive=True),
            gamma=gamma,
            polarization=_parse_enum(Polarization, data.get("polarization"),
                                     "drive.polarization"),
            sign=_as_int(data.get("sign"), "drive.sign"),
            a_ref=a_ref,
            ratio=_as_float(data.get("ratio"), "drive.ratio", minimum=0),
            phi=_as_float(data.get("phi"), "drive.phi"),
            e1=_as_vector(data.get("e1"), "drive.e1"),
            e2=_as_vector(data.get("e2"), "drive.e2"),
            ellipticity=_as_float(data.get("ellipticity"),
                                  "drive.ellipticity", minimum=0),
            amplitude=amplitude,
            _present=frozenset(data),
        )


# ----------------------------------------------------------------- numerics
@dataclass(frozen=True)
class NumericsConfig(_Section):
    """``numerics`` block: time slicing, Floquet harmonics, Bessel cutoff."""

    n_step: int | None = None
    m_sp: int | None = None
    pmax: int | None = None

    @classmethod
    def from_dict(cls, data):
        data = _check_subkeys("numerics", _as_block(data, "numerics"))
        return cls(
            n_step=_as_int(data.get("n_step"), "numerics.n_step", minimum=1),
            m_sp=_as_int(data.get("m_sp"), "numerics.m_sp", minimum=2),
            pmax=_as_int(data.get("pmax"), "numerics.pmax", minimum=0),
            _present=frozenset(data),
        )


# -------------------------------------------------------------------- kmesh
@dataclass(frozen=True)
class KmeshConfig(_Section):
    """``kmesh`` / ``kmesh_pst`` / ``kmesh_spin_floquet`` block."""

    n: int | None = None
    kmax: float | None = None
    dk: float | None = None
    kind: str | None = None

    @classmethod
    def from_dict(cls, data, block="kmesh"):
        data = _check_subkeys(block, _as_block(data, block))
        return cls(
            n=_as_int(data.get("n"), f"{block}.n", minimum=1),
            kmax=_as_float(data.get("kmax"), f"{block}.kmax",
                           strictly_positive=True),
            dk=_as_float(data.get("dk"), f"{block}.dk", strictly_positive=True),
            kind=_as_str(data.get("kind"), f"{block}.kind"),
            _present=frozenset(data),
        )


# ------------------------------------------------------------------- system
@dataclass(frozen=True)
class SystemConfig(_Section):
    """``system`` block: symmetry facts used by the validation reports."""

    type: str | None = None
    inversion: bool | None = None
    time_reversal: bool | None = None

    @classmethod
    def from_dict(cls, data):
        data = _check_subkeys("system", _as_block(data, "system"))
        return cls(
            type=_as_str(data.get("type"), "system.type"),
            inversion=_as_bool(data.get("inversion"), "system.inversion"),
            time_reversal=_as_bool(data.get("time_reversal"),
                                   "system.time_reversal"),
            _present=frozenset(data),
        )


# -------------------------------------------------------------------- model
@dataclass(frozen=True)
class TopologyConfig(_Section):
    """``topology`` block: Berry curvature / Chern / spin Chern / AHC / SHC.

    ``nk`` is the 2D Brillouin-zone mesh (``[n1, n2]``); the energy grid
    ``emin..emax`` with ``nE`` points carries the conductivity curves
    ``sigma_xy(E)`` / ``sigma_S_xy(E)``.
    """

    nk: tuple | None = None
    solver: TopoSolver | None = None
    n_harm: int | None = None
    pmax: int | None = None
    emin: float | None = None
    emax: float | None = None
    nE: int | None = None
    spin: bool | None = None
    occupied: int | None = None

    @classmethod
    def from_dict(cls, data):
        data = _check_subkeys("topology", _as_block(data, "topology"))
        nk = data.get("nk")
        if nk is not None:
            parsed = tuple(_as_int(v, "topology.nk[i]", minimum=2)
                           for i, v in enumerate(nk))
            if len(parsed) < 2:
                raise ValueError(
                    f"topology.nk needs at least 2 mesh sizes, got {nk!r}")
            nk = parsed
        emin = _as_float(data.get("emin"), "topology.emin")
        emax = _as_float(data.get("emax"), "topology.emax")
        if emin is not None and emax is not None and emin >= emax:
            raise ValueError(
                f"topology.emin must be < topology.emax, got {emin} >= {emax}")
        return cls(
            nk=nk,
            solver=_parse_enum(TopoSolver, data.get("solver"),
                               "topology.solver"),
            n_harm=_as_int(data.get("n_harm"), "topology.n_harm", minimum=1),
            pmax=_as_int(data.get("pmax"), "topology.pmax", minimum=0),
            emin=emin,
            emax=emax,
            nE=_as_int(data.get("nE"), "topology.nE", minimum=2),
            spin=_as_bool(data.get("spin"), "topology.spin"),
            occupied=_as_int(data.get("occupied"), "topology.occupied",
                             minimum=1),
            _present=frozenset(data),
        )


@dataclass(frozen=True)
class EdgeConfig(_Section):
    """``edge`` block: semi-infinite nanoribbon edge spectral function."""

    along: str | None = None
    nk: int | None = None
    emin: float | None = None
    emax: float | None = None
    nE: int | None = None
    delta: float | None = None
    solver: TopoSolver | None = None
    n_harm: int | None = None
    pmax: int | None = None
    occupied: int | None = None

    @classmethod
    def from_dict(cls, data):
        data = _check_subkeys("edge", _as_block(data, "edge"))
        along = data.get("along")
        if along is not None:
            along = str(along).lower()
            if along not in ("a1", "a2", "b1", "b2"):
                raise ValueError(
                    f"edge.along must be a1/a2/b1/b2, got {along!r}")
        emin = _as_float(data.get("emin"), "edge.emin")
        emax = _as_float(data.get("emax"), "edge.emax")
        if emin is not None and emax is not None and emin >= emax:
            raise ValueError(
                f"edge.emin must be < edge.emax, got {emin} >= {emax}")
        return cls(
            along=along,
            nk=_as_int(data.get("nk"), "edge.nk", minimum=2),
            emin=emin,
            emax=emax,
            nE=_as_int(data.get("nE"), "edge.nE", minimum=2),
            delta=_as_float(data.get("delta"), "edge.delta",
                            strictly_positive=True),
            solver=_parse_enum(TopoSolver, data.get("solver"),
                               "edge.solver"),
            n_harm=_as_int(data.get("n_harm"), "edge.n_harm", minimum=1),
            pmax=_as_int(data.get("pmax"), "edge.pmax", minimum=0),
            occupied=_as_int(data.get("occupied"), "edge.occupied",
                             minimum=1),
            _present=frozenset(data),
        )


@dataclass(frozen=True)
class ScanTopologyConfig(_Section):
    """``scan_topology`` block: Chern number vs one drive parameter."""

    param: str | None = None
    from_: float | None = None
    to_: float | None = None
    n: int | None = None
    nk: tuple | None = None
    solver: TopoSolver | None = None
    n_harm: int | None = None
    pmax: int | None = None
    occupied: int | None = None

    @classmethod
    def from_dict(cls, data):
        data = _check_subkeys("scan_topology", _as_block(data,
                                                         "scan_topology"))
        param = data.get("param")
        if param is not None:
            param = str(param).lower()
            if param not in ("hw", "gamma", "theta_deg", "kA"):
                raise ValueError(
                    f"scan_topology.param must be hw/gamma/theta_deg/kA, "
                    f"got {param!r}")
        nk = data.get("nk")
        if nk is not None:
            parsed = tuple(_as_int(v, "scan_topology.nk[i]", minimum=2)
                           for i, v in enumerate(nk))
            if len(parsed) < 2:
                raise ValueError(
                    f"scan_topology.nk needs at least 2 mesh sizes, got {nk!r}")
            nk = parsed
        return cls(
            param=param,
            from_=_as_float(data.get("from"), "scan_topology.from"),
            to_=_as_float(data.get("to"), "scan_topology.to"),
            n=_as_int(data.get("n"), "scan_topology.n", minimum=2),
            nk=nk,
            solver=_parse_enum(TopoSolver, data.get("solver"),
                               "scan_topology.solver"),
            n_harm=_as_int(data.get("n_harm"), "scan_topology.n_harm",
                           minimum=1),
            pmax=_as_int(data.get("pmax"), "scan_topology.pmax", minimum=0),
            occupied=_as_int(data.get("occupied"), "scan_topology.occupied",
                             minimum=1),
            _present=frozenset(data),
        )


@dataclass(frozen=True)
class ModelConfig(_Section):
    """``model`` block (``kind='analytic'`` only).

    ``type`` stays a string: ``build_model`` owns the registry of analytic
    models, and this schema must not become a second registry that has to be
    edited whenever a benchmark model is added.
    """

    type: str | None = None
    hbar2_over_2m: float | None = None
    alpha: float | None = None
    beta: float | None = None
    #: Kane-Mele / Haldane-type parameters (``type="kane_mele"``): nearest
    #: neighbour hopping, intrinsic SOC and Rashba amplitudes plus the lattice
    #: constant.  Optional so the older Rashba/RD blocks stay valid.
    t: float | None = None
    lambda_so: float | None = None
    lambda_r: float | None = None
    a: float | None = None

    @classmethod
    def from_dict(cls, data):
        data = _check_subkeys("model", _as_block(data, "model"))
        return cls(
            type=_as_str(data.get("type"), "model.type"),
            hbar2_over_2m=_as_float(data.get("hbar2_over_2m"),
                                    "model.hbar2_over_2m"),
            alpha=_as_float(data.get("alpha"), "model.alpha"),
            beta=_as_float(data.get("beta"), "model.beta"),
            t=_as_float(data.get("t"), "model.t"),
            lambda_so=_as_float(data.get("lambda_so"), "model.lambda_so"),
            lambda_r=_as_float(data.get("lambda_r"), "model.lambda_r"),
            a=_as_float(data.get("a"), "model.a"),
            _present=frozenset(data),
        )


# ----------------------------------------------------------------- BandInfo
@dataclass(frozen=True)
class BandInfo:
    """Gap-edge bands and their labels, in one canonical place.

    ``bands``/``names`` are *not* re-derived here: :meth:`from_config`
    delegates to :func:`floquet_soc.observables.floquet_points.target_bands`,
    so the CLI, the observables and this schema can never disagree about
    which band is the "VBM" on a truncated model.
    """

    num_electrons: int | None
    num_wann: int
    bands: tuple
    names: dict

    @classmethod
    def from_config(cls, cfg, num_wann):
        """Build from a config mapping plus the model band count."""
        # Imported lazily: ``core`` must not depend on ``observables`` at
        # module-import time (and floquet_points pulls in scipy).
        from ..observables.floquet_points import target_bands

        nw = _as_int(num_wann, "num_wann", minimum=1)
        ne = None if not cfg else cfg.get("num_electrons")
        shim = _BandCountShim(nw)
        bands, names = target_bands(cfg or {}, shim)
        return cls(
            num_electrons=_as_int(ne, "num_electrons", minimum=0),
            num_wann=nw,
            bands=tuple(int(b) for b in bands),
            names={int(b): str(nm) for b, nm in names.items()},
        )

    def is_valid_band(self, band):
        """True when ``band`` is one of the reported gap-edge bands."""
        try:
            return int(band) in self.bands
        except (TypeError, ValueError):
            return False

    def label(self, band):
        """Label of ``band`` (``VBM``/``CBM``/...); KeyError if absent."""
        return self.names[int(band)]


class _BandCountShim:
    """Minimal stand-in exposing ``nw`` for ``target_bands``."""

    def __init__(self, nw):
        self.nw = nw


# ---------------------------------------------------------------- aggregate
@dataclass(frozen=True)
class ConfigSchema(_Section):
    """The whole material config, validated.

    Field names are exactly the JSON top-level keys, so :meth:`to_dict`
    produces the same dict the rest of the code base expects.  Blocks that
    only a single command reads (``scan``, ``converge``, ...) are kept as
    validated raw mappings -- typing them would buy no safety and would
    duplicate the command parsers.
    """

    name: str | None = None
    kind: ModelKind | None = None
    root: str | None = None
    files: FilesConfig | None = None
    spin: SpinConfig | None = None
    drive: DriveConfig | None = None
    numerics: NumericsConfig | None = None
    num_electrons: int | None = None
    num_occupied: int | None = None
    num_wann: int | None = None
    nk_seg: int | None = None
    kpath: tuple | None = None
    kplane: Any = None
    band_window: tuple | None = None
    kmesh: KmeshConfig | None = None
    kmesh_pst: KmeshConfig | None = None
    kmesh_spin_floquet: KmeshConfig | None = None
    system: SystemConfig | None = None
    model: ModelConfig | None = None
    jobs: int | None = None
    soc: dict | None = None
    pst: dict | None = None
    rashba_fit: dict | None = None
    scan: dict | None = None
    converge: dict | None = None
    spectrum: dict | None = None
    calc: Any = None
    topology: TopologyConfig | None = None
    edge: EdgeConfig | None = None
    scan_topology: ScanTopologyConfig | None = None
    notes: str | None = None
    floquet_match_tol: float | None = None
    floquet_sigma: float | None = None
    spin_inplane_ratio: float | None = None
    spin_plot_band: int | None = None
    fermi_ev: float | None = None
    _root: str | None = None
    _config_dir: str | None = None

    # ------------------------------------------------------------- factory
    @classmethod
    def from_dict(cls, cfg):
        """Validate ``cfg`` and return the typed schema.

        Raises :class:`ValueError` for unknown keys/sub-keys, wrong types and
        out-of-range numbers.  The message names the offending key and lists
        the known alternatives, because that is what a config author needs.
        """
        if not isinstance(cfg, Mapping):
            raise ValueError(
                f"config must be an object/dict, got {type(cfg).__name__}")

        unknown = sorted(set(cfg) - _KNOWN_TOP_LEVEL_KEYS)
        if unknown:
            raise ValueError(
                f"unknown config key(s): {', '.join(unknown)}; known "
                f"top-level keys: "
                f"{', '.join(sorted(_KNOWN_TOP_LEVEL_KEYS))}")

        for block in _KNOWN_SUBKEYS:
            value = cfg.get(block)
            if isinstance(value, Mapping):
                _check_subkeys(block, value)

        return cls(
            name=_as_str(cfg.get("name"), "name"),
            kind=_parse_enum(ModelKind, cfg.get("kind"), "kind"),
            root=_as_str(cfg.get("root"), "root"),
            files=_section(FilesConfig, cfg, "files"),
            spin=_section(SpinConfig, cfg, "spin"),
            drive=_section(DriveConfig, cfg, "drive"),
            numerics=_section(NumericsConfig, cfg, "numerics"),
            num_electrons=_as_int(cfg.get("num_electrons"), "num_electrons",
                                  minimum=0),
            num_occupied=_as_int(cfg.get("num_occupied"), "num_occupied",
                                 minimum=1),
            num_wann=_as_int(cfg.get("num_wann"), "num_wann", minimum=1),
            nk_seg=_as_int(cfg.get("nk_seg"), "nk_seg", minimum=1),
            kpath=_as_kpath(cfg.get("kpath")),
            kplane=copy.deepcopy(cfg.get("kplane")),
            band_window=_as_band_window(cfg.get("band_window")),
            kmesh=_section(KmeshConfig, cfg, "kmesh"),
            kmesh_pst=_section(KmeshConfig, cfg, "kmesh_pst",
                               block="kmesh_pst"),
            kmesh_spin_floquet=_section(KmeshConfig, cfg,
                                        "kmesh_spin_floquet",
                                        block="kmesh_spin_floquet"),
            system=_section(SystemConfig, cfg, "system"),
            model=_section(ModelConfig, cfg, "model"),
            jobs=_as_int(cfg.get("jobs"), "jobs", minimum=1),
            soc=copy.deepcopy(cfg.get("soc")),
            pst=copy.deepcopy(cfg.get("pst")),
            rashba_fit=copy.deepcopy(cfg.get("rashba_fit")),
            scan=copy.deepcopy(cfg.get("scan")),
            converge=copy.deepcopy(cfg.get("converge")),
            spectrum=copy.deepcopy(cfg.get("spectrum")),
            calc=_as_calc(cfg.get("calc")),
            topology=_section(TopologyConfig, cfg, "topology"),
            edge=_section(EdgeConfig, cfg, "edge"),
            scan_topology=_section(ScanTopologyConfig, cfg, "scan_topology"),
            notes=_as_str(cfg.get("notes"), "notes"),
            floquet_match_tol=_as_float(cfg.get("floquet_match_tol"),
                                        "floquet_match_tol",
                                        strictly_positive=True),
            floquet_sigma=_as_float(cfg.get("floquet_sigma"),
                                    "floquet_sigma", strictly_positive=True),
            spin_inplane_ratio=_as_float(cfg.get("spin_inplane_ratio"),
                                         "spin_inplane_ratio", minimum=0),
            spin_plot_band=_as_int(cfg.get("spin_plot_band"),
                                   "spin_plot_band", minimum=0),
            _root=_as_str(cfg.get("_root"), "_root"),
            _config_dir=_as_str(cfg.get("_config_dir"), "_config_dir"),
            _present=frozenset(cfg),
        )

    @classmethod
    def validate(cls, cfg):
        """Alias of :meth:`from_dict`, spelled for the "validate" call site."""
        return cls.from_dict(cfg)

    # -------------------------------------------------------------- queries
    def band_info(self, num_wann=None):
        """Gap-edge bands of this config for a model with ``num_wann`` bands."""
        nw = self.num_wann if num_wann is None else num_wann
        if nw is None:
            raise ValueError(
                "BandInfo needs a band count: pass num_wann or set "
                "`num_wann` in the config")
        return BandInfo.from_config(
            {"num_electrons": self.num_electrons}, nw)

    def polarization(self):
        """Canonical ``Drive`` polarization string, or ``None``."""
        pol = None if self.drive is None else self.drive.polarization
        return None if pol is None else pol.value


# ------------------------------------------------------------------ helpers
def _section(section_cls, cfg, key, **kwargs):
    """Build one typed block, or ``None`` when the key is absent/null."""
    value = cfg.get(key)
    if value is None:
        return None
    return section_cls.from_dict(value, **kwargs)


def _as_calc(value):
    """``calc`` accepts one calculation name or a list of names."""
    if value is None:
        return None
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)):
        names = tuple(_as_str(v, "calc[i]") for v in value)
        if not names:
            raise ValueError("calc must name at least one calculation")
        return names
    raise ValueError(
        f"calc must be a string or a list of strings, got {value!r}")


def _as_kpath(value):
    """``[[label, [kx, ky, kz]], ...]`` -> tuple of (label, (kx, ky, kz))."""
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(
            f"kpath must be a list of [label, [kx, ky, kz]] entries, got "
            f"{value!r}")
    out = []
    for i, item in enumerate(value):
        if (isinstance(item, (str, bytes))
                or not isinstance(item, (list, tuple))):
            raise ValueError(
                f"kpath[{i}] must be [label, [kx, ky, kz]], got {item!r}")
        if len(item) != 2:
            raise ValueError(
                f"kpath[{i}] must be [label, [kx, ky, kz]], got {item!r}")
        label, kpt = item
        out.append((_as_str(label, f"kpath[{i}][0]"),
                    _as_vector(kpt, f"kpath[{i}][1]", length=3)))
    return tuple(out)


def _as_band_window(value):
    if value is None:
        return None
    window = _as_vector(value, "band_window", length=2)
    if window[0] > window[1]:
        raise ValueError(
            f"band_window must be [lo, hi] with lo <= hi, got {value!r}")
    return window
