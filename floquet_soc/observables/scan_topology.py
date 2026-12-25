# -*- coding: utf-8 -*-
"""Chern-number phase diagrams vs one drive parameter (the papers' Figs 2e/4e).

Scans ``hw`` / ``gamma`` / ``kA`` / ``theta_deg`` of the periodic drive and
computes the occupied-band Chern number on a uniform 2D mesh at every value,
producing the ``(parameter, C)`` phase-diagram curve.
"""
from __future__ import annotations

import math

import numpy as np

from .topology import (TopologyError, chern_states, hamiltonian_fn,
                       occupied_index, eigenpairs, mesh2d)
from ..drives.peierls import Drive


def drive_variants(cfg, param, values):
    """Drive objects for every scan value (``param`` in the config block)."""
    drv = dict(cfg.get("drive") or {})
    if not drv:
        raise TopologyError("scan_topology needs a drive block")
    base = {k: v for k, v in drv.items() if k != param}
    out = []
    for value in values:
        one = dict(base)
        if param == "hw":
            one["hw"] = float(value)
        elif param == "gamma":
            one["gamma"] = float(value)
        elif param == "kA":
            one["amplitude"] = float(value)
        elif param == "theta_deg":
            one["ellipticity"] = math.tan(math.radians(float(value)))
        else:
            raise TopologyError(
                f"unknown scan parameter {param!r} (hw/gamma/kA/theta_deg)")
        a_ref = float(one.get("a_ref", 1.0))
        out.append(Drive.from_config(one, a_ref=a_ref))
    return out


def run_scan(cfg, model, values, solver="static", n_harm=3, pmax=None,
             n_occ=None, nk=(101, 101)):
    """Chern number of the occupied manifold for every drive in ``values``."""
    block = cfg.get("scan_topology") or {}
    n_occ = n_occ or block.get("occupied") or cfg.get("num_electrons")
    if not n_occ:
        raise TopologyError("scan_topology needs occupied or num_electrons")
    param = block.get("param")
    drives = drive_variants(cfg, param, values)
    cherns = []
    for drive in drives:
        hfn = hamiltonian_fn(model, drive, solver, n_harm=n_harm, pmax=pmax)
        cherns.append(chern_states(model, hfn, nk, int(n_occ),
                                   solver=solver, hw=drive.hw,
                                   n_harm=n_harm))
    return dict(param=param, values=np.asarray(values, float),
                chern=np.asarray(cherns, float))


def occupied_gap_warning(model, drive, solver, n_harm, n_occ):
    """Track the gap between the last occupied and first empty state.

    Returns ``(E_F-, E_F+)`` at Gamma: the occupied band top and empty band
    bottom, useful to judge whether the phase-diagram scan crosses a gap
    closing (Chern numbers are only meaningful in the insulating regions).
    """
    hfn = hamiltonian_fn(model, drive, solver, n_harm=n_harm)
    ev, _vec, _dim, w = eigenpairs(model, hfn, np.array([0.0, 0.0, 0.0]),
                                   solver=solver, hw=drive.hw, n_harm=n_harm)
    idx = occupied_index(ev, n_occ, w)
    top = ev[idx].max()
    bottom = ev[~np.isin(np.arange(len(ev)), idx)].min()
    return float(top), float(bottom)
