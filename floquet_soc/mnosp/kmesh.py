# -*- coding: utf-8 -*-
"""k-mesh helpers (port of ``k_mesh_BZ.m`` and ``k_path_highsym.m``).

Fractional k coordinates throughout; ``blatt`` is the reciprocal-lattice
matrix (rows = b1,b2,b3) used only to convert a high-symmetry path into a
length coordinate for plotting.
"""
from __future__ import annotations

import numpy as np


def bz_mesh(nk1, nk2, nk3=1):
    """Uniform BZ mesh centred at Gamma, shape ``(nk1*nk2*nk3, 3)``.

    ``i3`` is the fastest index and ``i1`` the slowest (MATLAB ordering).
    """
    n1, n2, n3 = int(nk1), int(nk2), int(nk3)
    # Monkhorst-Pack: strictly centred at Gamma for even meshes as well.
    # MATLAB's ((0:n-1)-floor(n/2))/n is off-centre by half a step for even
    # n (e.g. n=4 -> -0.5..0.25); we follow the stated intent instead.
    kx = (np.arange(n1) + 0.5) / n1 - 0.5
    ky = (np.arange(n2) + 0.5) / n2 - 0.5
    kz = (np.arange(n3) + 0.5) / n3 - 0.5
    out = np.zeros((n1 * n2 * n3, 3), float)
    i = 0
    for i1 in range(n1):
        for i2 in range(n2):
            for i3 in range(n3):
                out[i] = (kx[i1], ky[i2], kz[i3])
                i += 1
    return out


def highsym_path(kptpath, ksep=50, blatt=None):
    """Interpolate a high-symmetry path and return ``(kpts, x, labels)``.

    ``kptpath`` is ``(nseg+1, 3)`` fractional high-symmetry points, ``ksep``
    points per segment.  ``x`` is the accumulated Cartesian path length,
    ``labels`` holds the ``x`` coordinate of each segment start (length
    ``nseg``), suitable for tick placement.
    """
    path = np.asarray(kptpath, float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2:
        raise ValueError("kptpath must be (nseg+1, 3)")
    if blatt is None:
        blatt = np.eye(3)
    blatt = np.asarray(blatt, float)
    nseg = len(path) - 1
    ksep = int(ksep)
    raw = np.zeros((nseg * ksep, 3), float)
    for s in range(nseg):
        for c in range(3):
            raw[s * ksep:(s + 1) * ksep, c] = np.linspace(
                path[s, c], path[s + 1, c], ksep)
    kpts, x, labels = [], [], []
    prev = None
    dist = 0.0
    for i, k in enumerate(raw):
        bk = k @ blatt
        if prev is not None:
            step = float(np.linalg.norm(bk - prev))
            if step < 1e-8 and i % ksep != 0:
                continue
            dist += step
        if i % ksep == 0:
            labels.append(dist)
        kpts.append(k)
        x.append(dist)
        prev = bk
    return np.asarray(kpts, float), np.asarray(x, float), np.asarray(labels, float)
