# -*- coding: utf-8 -*-
"""Fermi level and band gap utilities.

Ports ``MatFuncts/find_FermiLevel.m``, ``band_gap.m`` and
``band_gap_EF.m``.  The key improvement over the older workflow is that the
Fermi level is *derived from the valence electron count* instead of being
assumed to be 0 -- the exact mistake that misidentified the benchmark material's 0.38 eV gap
as a 14 meV semi-metal in an earlier session.
"""
from __future__ import annotations

import numpy as np

KB_EV_PER_K = 8.617333262e-5


def find_fermi_level(Enk, ne_per_cell, smearing=0.02, ntrial=200,
                     temperature=None):
    """Locate the Fermi level by bisection on the electron count.

    Parameters
    ----------
    Enk : (nk, nband) array
        Eigenenergies in eV (any absolute energy scale).
    ne_per_cell : int
        Number of occupied bands / valence electrons per cell.
    smearing : float
        Fermi-Dirac broadening in eV (``ksi`` in the MATLAB code).

    Returns
    -------
    (mu, gap) : (float, float)
        ``mu`` is the chemical potential; ``gap`` is the global indirect gap
        ``min(E[:, ne]) - max(E[:, ne-1])`` (negative for a metal).
    """
    E = np.asarray(Enk, float)
    if E.ndim != 2:
        raise ValueError("Enk must be (nk, nband)")
    nk, nb = E.shape
    ne = int(ne_per_cell)
    if not 0 < ne < nb:
        raise ValueError(f"ne_per_cell={ne} must lie in 1..{nb - 1}")
    if temperature is not None:
        smear = KB_EV_PER_K * float(temperature)
    else:
        smear = float(smearing)
    smear = max(smear, 1e-6)

    vbm = float(E[:, ne - 1].max())
    cbm = float(E[:, ne].min())
    gap = cbm - vbm

    low = float(E.min()) - 1.0
    high = float(E.max()) + 1.0
    for _ in range(int(ntrial)):
        mid = 0.5 * (low + high)
        occ = 1.0 / (1.0 + np.exp(np.clip((E - mid) / smear, -700, 700)))
        ntot = float(occ.sum()) / nk
        if ntot > ne:
            high = mid
        else:
            low = mid
        if high - low < 1e-8:
            break
    return 0.5 * (low + high), gap


def band_gap(Enk, ef):
    """Global and direct band gaps around ``ef`` (port of band_gap.m)."""
    E = np.asarray(Enk, float)
    valence = E[E <= ef]
    conduction = E[E > ef]
    if valence.size == 0 or conduction.size == 0:
        return dict(gap=0.0, type="metal", vbm=float(ef), cbm=float(ef),
                    direct_gap=0.0)
    vbm = float(valence.max())
    cbm = float(conduction.min())
    indirect_gap = cbm - vbm
    direct_gaps = []
    for row in E:
        v = row[row <= ef]
        c = row[row > ef]
        direct_gaps.append(c.min() - v.max() if v.size and c.size else np.inf)
    direct_gap = float(np.min(direct_gaps))
    if indirect_gap <= 0:
        return dict(gap=0.0, type="metal", vbm=vbm, cbm=cbm,
                    direct_gap=direct_gap)
    kind = "direct" if abs(direct_gap - indirect_gap) < 1e-10 else "indirect"
    return dict(gap=float(indirect_gap), type=kind, vbm=vbm, cbm=cbm,
                direct_gap=direct_gap)


def band_gap_with_ef(Enk, ne_tot, temperature=300.0, tol=1e-8):
    """Fermi level + gap from electron count at finite T (band_gap_EF.m)."""
    E = np.asarray(Enk, float)
    nk, nb = E.shape
    ne = int(ne_tot)
    if ne >= nb:
        raise ValueError("total occupation exceeds available bands")
    beta = 1.0 / (KB_EV_PER_K * float(temperature))
    flat = E.ravel()
    low, high = float(flat.min()) - 0.5, float(flat.max()) + 0.5
    for _ in range(500):
        mid = 0.5 * (low + high)
        ne_mid = float(np.sum(1.0 / (1.0 + np.exp(
            np.clip((flat - mid) * beta, -700, 700))))) / nk
        if ne_mid < ne:
            low = mid
        else:
            high = mid
        if high - low < tol:
            break
    ef = 0.5 * (low + high)
    sorted_E = np.sort(E, axis=1)
    vbm = float(sorted_E[:, ne - 1].max())
    cbm = float(sorted_E[:, ne].min())
    gap = cbm - vbm
    if gap < 10 * KB_EV_PER_K * float(temperature):
        gap = 0.0
    return dict(gap=float(gap), fermi_level=ef, vbm=vbm, cbm=cbm)
