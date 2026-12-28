# -*- coding: utf-8 -*-
"""High-frequency effective Hamiltonian.

Van Vleck / Schrieffer-Wolff expansion in the photon energy:

    H_eff(ω) = H_0 + (1/ħω) Σ_{p>0} [H_p, H_{-p}]/p + O(1/ω²)

with the Fourier convention ``H(t) = Σ_p H_p e^{+i p ω t}`` and
``H_p = (1/T)∫ H(t) e^{-i p ω t} dt``.  The formula is only valid when ħω is
large compared with the bandwidth and the drive amplitude (no multiphoton
resonances); :func:`floquet_soc.solvers.vv.high_frequency_check` grades the
correction against the smallest level spacing and the default policy
(``check_validity="warn"``) emits a :class:`HighFrequencyWarning` instead of
aborting.  Pass ``check_validity="raise"`` for the historical hard check.

``vv_order`` selects the truncation of the 1/ω expansion: 0 = ``H_0`` only,
1 = first 1/ω correction.  Higher orders are not implemented and are
rejected.  The legacy keyword ``order`` (1 = ``H_0``, 2 = first correction)
keeps its original meaning.
"""
from __future__ import annotations

import numpy as np

from .sambe import van_vleck_components
from .vv import (HighFrequencyNotValid, HighFrequencyWarning,  # noqa: F401
                 handle_high_frequency, high_frequency_check,
                 resolve_vv_order, vv_correction, vv_from_components)


def effective_hamiltonian(model, drive, k, order=None, n_harm=3, n_step=400,
                          check_validity="warn", pmax=None, vv_order=None):
    """Return the effective Hamiltonian matrix ``H_eff(k)``.

    Parameters
    ----------
    order : int, optional
        Legacy order (1 = ``H_0``, 2 = first 1/ω correction).  Frozen
        meaning; do not pass together with ``vv_order``.
    vv_order : {0, 1}, optional
        New interface: number of commutator orders in the 1/ω expansion.
    n_harm : int
        Photon-space truncation ``m_sp`` of the Sambe/exact solver.  It is
        **not** used when ``pmax`` is explicitly given: the first-order van
        Vleck Fourier truncation is controlled solely by ``pmax``.
    n_step : int
        Time-evolution discrete samples (analytic models only for H_p; the
        Wannier Peierls phase is evaluated exactly from Bessel functions).
    pmax : int, optional
        Explicit Peierls Fourier/Bessel truncation.  All first-order van
        Vleck paths (bands, field gaps, HR export, read-back, convergence
        checks and diagnostics) use exactly this ``pmax``, independent of
        ``n_harm`` / ``m_sp`` / ``n_step``.  When omitted, ``n_harm`` is used
        as the legacy default truncation.
    check_validity : False | True | "warn" | "raise"
        False disables the check; True/"warn" issues a graded warning;
        "raise" raises :class:`HighFrequencyNotValid` above the historical
        threshold.
    """
    resolved = resolve_vv_order(order=order, vv_order=vv_order)
    p_eff = int(pmax) if pmax is not None else max(1, int(n_harm))
    Hp = van_vleck_components(model, drive, k, pmax=p_eff, n_step=n_step)
    H0 = np.array(Hp[0], dtype=complex, copy=True)
    if resolved == 0:
        return H0
    p_max = max((p for p in Hp if isinstance(p, (int, np.integer)) and p > 0),
                default=0)
    corr = vv_correction(Hp, drive.hw, n_harm=p_max)
    H_eff = H0 + corr
    handle_high_frequency(H0, corr, check_validity=check_validity,
                          context="effective_hamiltonian", hw=drive.hw)
    return H_eff


def effective_bands(model, drive, k, order=None, **kw):
    return np.linalg.eigvalsh(effective_hamiltonian(model, drive, k,
                                                    order=order, **kw))


def effective_split_error(model, drive, k, exact_eps, **kw):
    """Compare exact quasienergies with H_eff eigenvalues (same branch).

    Returns dict with max|exact - eff| assuming both sets lie in the first
    Floquet zone (true for the benchmark parameters used here).
    """
    e = np.sort(np.asarray(exact_eps, float))
    h = np.sort(effective_bands(model, drive, k, **kw))
    n = min(len(e), len(h))
    return dict(max_abs=float(np.max(np.abs(e[:n] - h[:n]))),
                exact=e, effective=h)
