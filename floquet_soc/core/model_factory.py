# -*- coding: utf-8 -*-
"""Model construction from a material config (moved out of ``cli``).

``load_config`` and ``build_model`` were the reason ``core.cache`` and
``workflows.parallel`` had to reach into the CLI (``from ..cli import ...``).
Keeping them in ``core`` breaks that dependency: the numerical core no longer
imports the command-line layer.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .config_schema import (  # noqa: F401  (re-exported for compatibility)
    _KNOWN_SUBKEYS,
    _KNOWN_TOP_LEVEL_KEYS,
    ConfigSchema,
)
from .wannier import WannierInputError, WannierModel, read_win

# ``_KNOWN_TOP_LEVEL_KEYS`` / ``_KNOWN_SUBKEYS`` used to be defined here as two
# string sets.  They now live in ``core.config_schema`` (the typed schema owns
# the allowlists) but are still re-exported from this module: external code and
# docs/input.md refer to ``model_factory._KNOWN_SUBKEYS``.


def validate_cfg(cfg: dict) -> None:
    """Fail fast on unknown top-level/sub keys and out-of-range numerics.

    Thin compatibility wrapper around :class:`core.config_schema.ConfigSchema`,
    which owns the rules (unknown keys, sub-key allowlists, enum membership,
    ``gamma >= 0``, ``m_sp >= 2``, ``n_step >= 1``, ``jobs >= 1``, types).
    Keeps the historical ``None`` return and :class:`ValueError` contract.
    """
    ConfigSchema.from_dict(cfg)


def resolve_config_paths(cfg: dict) -> None:
    """Resolve ``root`` / ``files.*`` / ``spin.*`` paths in-place.

    Shared by :func:`load_config` (JSON) and
    :func:`floquet_soc.core.input_file.load_input_file` (keyword file), so the
    two input front ends behave identically.  ``_config_dir`` (the directory
    of the input file) anchors relative ``root`` paths.
    """
    root = cfg.get("root")
    if root:
        # ${VAR} / ~ let the same config run on a different machine or OS
        root = os.path.expandvars(os.path.expanduser(str(root)))
    base = cfg.get("_config_dir", "")
    if root:
        base = root if os.path.isabs(root) else os.path.join(base, root)
    cfg["_root"] = os.path.normpath(base)
    for key in ("files",):
        for name, p in (cfg.get(key) or {}).items():
            if p is None or not isinstance(p, (str, os.PathLike)):
                # booleans/numbers are switches (e.g. wsvec_use_ws_distance),
                # not paths -- never feed them to os.path.isabs
                continue
            p = os.path.expandvars(os.path.expanduser(str(p)))
            if not os.path.isabs(p):
                p = os.path.normpath(os.path.join(base, p))
            cfg[key][name] = p
    spin = cfg.get("spin", {})
    for key in ("file", "chk", "eig", "u_mat", "u_dis_mat"):
        if spin.get(key):
            p = os.path.expandvars(os.path.expanduser(str(spin[key])))
            if not os.path.isabs(p):
                p = os.path.normpath(os.path.join(base, p))
            spin[key] = p


def kpath_from_cfg(cfg: dict, nk_seg: int | None = None):
    """Resolve ``cfg['kpath']`` into (kpts (N,3), labels) or (None, None)."""
    kp = cfg.get("kpath")
    if not kp:
        return None, None
    labels = [p[0] for p in kp]
    pts = np.array([p[1] for p in kp], float)
    nseg = cfg.get("nk_seg", 20) if nk_seg is None else nk_seg
    kpts = []
    for i in range(len(pts) - 1):
        seg = np.linspace(pts[i], pts[i + 1], nseg, endpoint=False)
        kpts.extend(seg.tolist())
    kpts.append(pts[-1].tolist())
    return np.array(kpts), labels


def numerics_from_cfg(cfg: dict, model=None) -> dict:
    """Solver numerics (``n_step`` / ``m_sp`` / optional ``pmax``)."""
    num = cfg.get("numerics", {}) or {}
    out = dict(n_step=int(num.get("n_step", 150)),
               m_sp=int(num.get("m_sp", 16)))
    if num.get("pmax") is not None:
        out["pmax"] = int(num["pmax"])
    return out


def lattice_from_cfg(cfg: dict):
    """Lattice rows without building the model (cheap read of the .win file)."""
    files = cfg.get("files") or {}
    win = files.get("win")
    if win and os.path.exists(win):
        try:
            return np.asarray(read_win(win)["lattice"], float)
        except Exception:                                 # noqa: BLE001
            pass
    return None


def load_config(path: str) -> dict:
    # utf-8-sig: Windows editors (Notepad, PowerShell 5.1, Excel) happily add a
    # BOM, which plain utf-8 rejects with a JSONDecodeError on column 1.
    with open(path, encoding="utf-8-sig") as f:
        cfg = json.load(f)
    cfg["_config_dir"] = os.path.dirname(os.path.abspath(path))
    resolve_config_paths(cfg)
    validate_cfg(cfg)
    return cfg


def build_model(cfg):
    kind = cfg.get("kind")
    if kind == "wannier90":
        files = cfg["files"]
        win_path = files.get("win")
        hr_path = files.get("hr")
        chk_path = files.get("chk")
        eig_path = files.get("eig")
        u_mat_path = files.get("u_mat")
        u_dis_path = files.get("u_dis_mat")
        has_win = bool(win_path and os.path.exists(win_path))
        has_hr = bool(hr_path and os.path.exists(hr_path))
        has_chk = bool(chk_path and os.path.exists(chk_path))
        has_eig = bool(eig_path and os.path.exists(eig_path))
        has_u = bool(u_mat_path and os.path.exists(u_mat_path))
        wsvec_override = files.get("wsvec_use_ws_distance")
        if has_win and has_hr:
            return WannierModel.from_files(
                win_path, hr_path, files.get("centres"),
                wsvec_path=files.get("wsvec"),
                wsvec_use_ws_distance=wsvec_override)
        if has_chk and has_hr:
            # win file not available: reconstruct metadata from the checkpoint
            return WannierModel.from_chk(
                chk_path, hr_path, files.get("centres"),
                wsvec_path=files.get("wsvec"),
                wsvec_use_ws_distance=wsvec_override)
        if has_chk and has_eig:
            # no hr.dat: rebuild H(R) from the checkpoint on its k-mesh
            return WannierModel.from_chk_eig(chk_path, eig_path,
                                             win_path if has_win else None)
        if has_u and has_eig:
            # write_u_matrices output instead of a checkpoint: same v(k)
            # assembly path as from_chk_eig (see core/u_mat.py); a win file is
            # required because _u.mat stores no k coordinates or lattice.
            return WannierModel.from_u_mat(
                u_mat_path, eig_path, win_path if has_win else None,
                u_dis_path if (u_dis_path and os.path.exists(u_dis_path))
                else None)
        raise WannierInputError(
            "Wannier model needs one of: win+hr, chk+hr, chk+eig, or "
            "u_mat(+u_dis)+eig (+win for the mesh geometry)")
    if kind == "analytic":
        from ..benchmarks.rashba import RashbaModel
        from ..benchmarks.rashba_dresselhaus import RashbaDresselhausModel
        m = cfg["model"]
        typ = m["type"]
        if typ == "rashba":
            return RashbaModel(hbar2_over_2m=m.get("hbar2_over_2m", 0.5),
                               alpha=m.get("alpha", 0.1))
        if typ == "rashba_dresselhaus":
            return RashbaDresselhausModel(
                hbar2_over_2m=m.get("hbar2_over_2m", 0.5),
                alpha=m.get("alpha", 0.1), beta=m.get("beta", 0.1))
        if typ == "kane_mele":
            from ..benchmarks.kane_mele import KaneMeleModel
            kwargs = {}
            for key, default in (("t", 0.10), ("lambda_so", 0.05),
                                 ("lambda_r", 0.0), ("a", 1.0)):
                if m.get(key) is not None:
                    kwargs[key] = float(m[key])
                else:
                    kwargs[key] = default
            return KaneMeleModel(**kwargs)
        if typ == "two_level":
            from ..benchmarks.two_level import RotatingTwoLevelModel
            return RotatingTwoLevelModel(
                g=m.get("g", 0.1), q0=m.get("q0", 1.0),
                sign=m.get("sign", 1))
        raise ValueError(f"unknown analytic model type {typ!r}")
    raise ValueError(f"unknown material kind {kind!r}")
