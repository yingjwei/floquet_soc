# -*- coding: utf-8 -*-
"""Layer projectors from Wannier centres.

Ports ``MatFuncts/getwanhr_layer.m`` (the ``_centres-layer.xyz`` layer tag):
diagonal projectors onto layers defined by clustering one Cartesian
coordinate of the Wannier centres.  Indices are 0-based.
"""
from __future__ import annotations

import numpy as np


def layer_projectors(centres, axis=2, labels=None, tol=1e-6):
    """Build diagonal layer projectors from Wannier centres.

    ``centres`` is ``(nw,3)`` Cartesian Wannier centres.  The coordinate
    ``axis`` (default z) is clustered into layers; ``labels`` can be given
    explicitly (e.g. the 4th column of ``wannier90_centres-layer.xyz``).

    Returns ``(nw,nw,nlayer)`` with ``sum_l P_l = I``.
    """
    c = np.asarray(centres, float)
    if c.ndim != 2:
        raise ValueError("centres must be a 2-D array")
    nw = c.shape[0]
    if labels is None:
        vals = c[:, int(axis)] if c.shape[1] > int(axis) else np.zeros(nw)
        uniq = []
        for v in vals:
            if not any(abs(v - u) <= tol for u in uniq):
                uniq.append(float(v))
        uniq = np.array(sorted(uniq))
        labels = np.array([int(np.argmin(np.abs(uniq - v))) for v in vals])
    labels = np.asarray(labels, int)
    nlayer = int(labels.max()) + 1
    out = np.zeros((nw, nw, nlayer), complex)
    for il in range(nlayer):
        idx = np.flatnonzero(labels == il)
        out[idx, idx, il] = 1.0
    return out
