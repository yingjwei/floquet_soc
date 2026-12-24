# -*- coding: utf-8 -*-
"""Layer projection and Berry-phase (Wilson loop) polarization.

Ports ``MatFuncts/getwanhr_layer.m`` (the ``_centres-layer.xyz`` layer tag),
``Polarization_Wilson.m`` and ``Polarization_Wilson_layer.m``.

CAUTION (inherited from the MATLAB source): ``Polarization_Wilson_layer.m``
carries the author's own warning that the layer projection in a Wilson loop
"may not be correct ... don't trust it at all".  The routine is reproduced
faithfully; treat layer-resolved polarization as diagnostic only.  A safe
check is ``lproj = I`` (single layer), which must reproduce
:func:`polarization_wilson` exactly.

Indices are 0-based (``direction`` 0/1/2 for b1/b2/b3).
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


def _indices(p, l, direction, nk):
    n1, n2, n3 = nk
    if direction == 0:
        return l, p % n2, p // n2
    if direction == 1:
        return p // n3, l, p % n3
    return p // n2, p % n2, l


def _kindex(i1, i2, i3, nk):
    n1, n2, n3 = nk
    return (i1 % n1) * n2 * n3 + (i2 % n2) * n3 + (i3 % n3)


def polarization_wilson(wvf_k, nocc, nk, direction=0, projectors=None):
    """Berry-phase polarization along one reciprocal direction (mod 1).

    ``wvf_k`` has shape ``(Nk, nw, nw)`` with eigenvectors in columns;
    ``nk = (nk1,nk2,nk3)`` and ``Nk = prod(nk)``.  Returns a scalar when
    ``projectors`` is None, otherwise an array over the projected layers.
    """
    n1, n2, n3 = [int(v) for v in nk]
    nk_t = (n1, n2, n3)
    wvf = np.asarray(wvf_k, complex)
    nkdir = nk_t[direction]
    nperp = int(np.prod(nk_t) // nkdir)
    if projectors is None:
        projs = [None]
    else:
        p = np.asarray(projectors, complex)
        if p.ndim == 2:
            p = p[:, :, None]
        projs = [p[:, :, i] for i in range(p.shape[2])]
    out = np.zeros(len(projs), float)
    for ip, proj in enumerate(projs):
        phase_sum = 0.0
        for pp in range(nperp):
            W = np.eye(int(nocc), dtype=complex)
            for ll in range(nkdir):
                i1, i2, i3 = _indices(pp, ll, direction, nk_t)
                k = _kindex(i1, i2, i3, nk_t)
                j1, j2, j3 = i1, i2, i3
                if direction == 0:
                    j1 = i1 + 1
                elif direction == 1:
                    j2 = i2 + 1
                else:
                    j3 = i3 + 1
                kp = _kindex(j1, j2, j3, nk_t)
                U = wvf[k, :, :int(nocc)]
                Up = wvf[kp, :, :int(nocc)]
                M = U.conj().T @ (np.eye(U.shape[0], dtype=complex)
                                  if proj is None else proj) @ Up
                W = M @ W
            phase_sum += float(np.angle(np.linalg.det(W)))
        out[ip] = np.mod(-phase_sum / (2 * np.pi * nperp), 1.0)
    return float(out[0]) if projectors is None else out


def polarization_wilson_layer(wvf_k, lproj, nocc, nk, direction=0):
    """Layer-resolved Wilson-loop polarization (diagnostic only)."""
    return polarization_wilson(wvf_k, nocc, nk, direction=direction,
                               projectors=lproj)
