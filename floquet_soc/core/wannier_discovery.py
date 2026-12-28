# -*- coding: utf-8 -*-
"""Deterministic Wannier90 file discovery from ``seedname`` (v0.4.0).

Explicit ``win``/``hr``/... keywords always override auto-discovery.  When
several distinct Wannier models are present in the same directory, the tool
refuses to pick one silently: give ``seedname`` or explicit file names.
"""
from __future__ import annotations

import glob
import os

from .wannier import WannierInputError

WANNIER_SUFFIXES = {
    "win": ".win",
    "hr": "_hr.dat",
    "centres": "_centres.xyz",
    "wsvec": "_wsvec.dat",
    "chk": ".chk",
    "eig": ".eig",
    "spn": ".spn",
    "wout": ".wout",
    "amn": "_amn.dat",
    "mmn": "_mmn.dat",
}


class WannierDiscoveryError(WannierInputError):
    """Ambiguous or incomplete Wannier input discovery."""


def _find_files(root, seedname):
    """Return {logical_name: absolute path or None} for one seedname."""
    out = {}
    for key, suffix in WANNIER_SUFFIXES.items():
        p = os.path.normpath(os.path.join(root, seedname + suffix))
        out[key] = p if os.path.isfile(p) else None
    return out


def discover_seednames(root):
    """Candidate seednames in ``root`` (files with a matching *_hr.dat)."""
    hrs = glob.glob(os.path.join(root, "*_hr.dat"))
    wins = glob.glob(os.path.join(root, "*.win"))
    seeds = sorted({os.path.basename(p)[:-len("_hr.dat")] for p in hrs}
                   | {os.path.basename(p)[:-len(".win")] for p in wins})
    return seeds


def _win_requests_wsvec(win_path):
    if not win_path or not os.path.isfile(win_path):
        return False
    try:
        with open(win_path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.split("!")[0].strip().lower()
                if s.startswith("use_ws_distance"):
                    return "t" in s.split("=")[1].strip().lower()[:4]
    except OSError:
        pass
    return False


def resolve_wannier_files(cfg):
    """Fill ``cfg['files']`` via seedname / auto-discovery; return a report.

    The report lists every discovered file with its status, so ``floquet-soc
    check`` can display exactly what was found and what is missing.
    """
    root = cfg.get("_root") or cfg.get("root") or cfg.get("_config_dir") or "."
    root = os.path.abspath(os.path.expanduser(os.path.expandvars(str(root))))
    cfg["_root"] = root
    explicit = dict(cfg.get("files") or {})
    seed = cfg.get("seedname")
    if seed:
        auto = _find_files(root, str(seed))
    else:
        seeds = discover_seednames(root)
        if not seeds:
            auto = _find_files(root, "wannier90")
        elif len(seeds) == 1:
            auto = _find_files(root, seeds[0])
            seed = seeds[0]
        else:
            # Multiple models: only accept if explicit file names are given.
            has_explicit_model = bool(explicit.get("win") or explicit.get("hr"))
            if not has_explicit_model:
                raise WannierDiscoveryError(
                    f"multiple Wannier models found in {root}: "
                    f"{', '.join(seeds)}; set 'seedname = <name>' or give "
                    "explicit win/hr file names (refusing to guess)")
            seed = None
            auto = {k: None for k in WANNIER_SUFFIXES}

    files = dict(auto)
    for key, value in explicit.items():
        if value is None or not isinstance(value, (str, os.PathLike)):
            files[key] = value
            continue
        p = os.path.expandvars(os.path.expanduser(os.fspath(value)))
        if not os.path.isabs(p):
            p = os.path.normpath(os.path.join(root, p))
        files[key] = p
    cfg["files"] = files
    if not cfg.get("kind") and ((files.get("win") and os.path.isfile(
            files["win"])) or (files.get("chk") and os.path.isfile(
            files["chk"])) or (files.get("hr") and os.path.isfile(
            files["hr"]))):
        cfg["kind"] = "wannier90"
    if seed and not cfg.get("name"):
        cfg["name"] = str(seed)

    # Status table for user-facing check / run output.
    status = []
    for key, suffix in WANNIER_SUFFIXES.items():
        path = files.get(key)
        exists = bool(path and os.path.isfile(path))
        origin = "explicit" if key in explicit else "auto"
        status.append(dict(file=key, path=path, exists=exists, origin=origin,
                           expected=os.path.basename(str(seed or "wannier90"))
                           + suffix))

    warnings = []
    if not (files.get("win") and os.path.isfile(files["win"])) and not (
            files.get("chk") and os.path.isfile(files["chk"])):
        warnings.append(
            "no .win or .chk found: cannot determine lattice, num_wann or "
            "Wannier centre geometry")
    if _win_requests_wsvec(files.get("win")):
        if not (files.get("wsvec") and os.path.isfile(files["wsvec"])):
            msg = ("wannier90.win requests use_ws_distance = .true. but "
                   + (str(seed or "wannier90") + "_wsvec.dat")
                   + " is missing; Wannier-space interpolation will not use "
                   "the WS distance vectors")
            warnings.append(msg)
    if not (files.get("centres") and os.path.isfile(files["centres"])):
        msg = (
            "Wannier centres (_centres.xyz) missing: no atomic-position "
            "approximation is applied; Peierls phases use Bravais R vectors "
            "unless centres are supplied. "
            "peierls_geometry = BRAVAIS_ONLY; "
            "wannier_centres_status = MISSING; "
            "physical_validation = LIMITED (HR read-back PASS does not "
            "remove this geometry approximation)")
        rigorous = str(cfg.get("calc_mode", "")).lower() in ("rigorous", "strict")
        if rigorous:
            msg += (
                ". Full physical validation mode: this model may have "
                "multiple distinct Wannier centres; please supply the "
                "original wannier90_centres.xyz (or wannier90.wout / "
                "wannier90.chk from which the centres can be recovered) "
                "before topological interpretation")
        warnings.append(msg)
    return dict(root=root, seedname=seed, files=status, warnings=warnings)
