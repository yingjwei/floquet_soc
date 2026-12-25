# -*- coding: utf-8 -*-
"""Shared helpers for the migrated legacy gap-scan scripts (the benchmark model/the 156-orbital benchmark).

Single place that maps the legacy phase amplitude ``eta`` (phase
``2*pi*eta*R_x``) and legacy helicity label ``s`` onto a :class:`Drive`
and builds the van Vleck effective Hamiltonian with the package solver.
"""
from __future__ import annotations

import numpy as np

from ..drives.peierls import Drive, gamma_from_phase_eta
from ..mnosp.van_vleck import cached_van_vleck_hamiltonian


def drive_for_legacy_eta(model, cfg, eta, legacy_s, hw=None):
    """Drive matching ``exp(i*2*pi*eta[R_x cos x + s (b/a) R_y sin x])``.

    The package convention is ``A(t) = A0[cos(x) e1 + cos(x + sign*pi/2) e2]``;
    matching the legacy sine term requires ``sign = -legacy_s``.  ``gamma`` is
    ``2*pi*eta`` (never ``eta``); ``E_peak`` comes from ``Drive.e_peak``.
    """
    hw = float(cfg["drive"]["hw"] if hw is None else hw)
    return Drive(hw=hw, gamma=gamma_from_phase_eta(eta), a_ref=model.a_ref,
                 polarization="circular", sign=-int(legacy_s))


def effective_hamiltonian(model, cfg, eta, legacy_s, hw=None, nq=1,
                          analytic=True):
    """Return ``(drive, H_eff(k))`` for the given legacy ``eta``/``s``."""
    drive = drive_for_legacy_eta(model, cfg, eta, legacy_s, hw=hw)
    hk = cached_van_vleck_hamiltonian(
        model, drive, nq=nq, n_step=int(cfg["numerics"]["n_step"]),
        analytic=analytic)
    return drive, hk


def fermi_gap(ev, ef):
    """Direct gap straddling ``ef`` (returns ``(gap, lower_band_index)``)."""
    ev = np.asarray(ev, float)
    i = int(np.searchsorted(ev, float(ef)))
    if i <= 0 or i >= len(ev):
        return float("nan"), i
    return float(ev[i] - ev[i - 1]), i - 1


def min_gap_near_energy(ev, etarget, w=0.25):
    """Smallest adjacent gap among levels in ``[etarget-w, etarget+w]``."""
    ev = np.asarray(ev, float)
    idx = np.where((ev > etarget - w) & (ev < etarget + w))[0]
    if len(idx) < 2:
        return float("nan"), None
    g = np.diff(ev[idx])
    j = int(np.argmin(g))
    return float(g[j]), (int(idx[j]), int(idx[j + 1]))
