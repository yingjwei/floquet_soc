# -*- coding: utf-8 -*-
"""van Vleck / Magnus effective Hamiltonian (port of ``Magnus_Hk.m`` and
``Hk_TimeAve_v2.m``).

Why this solver exists
----------------------
The Sambe (extended-photon-space) route needs two fragile ingredients:
identifying the m=0 photon replica of each Floquet state, and using a Kubo
energy that matches the velocity operator.  This module instead builds the
high-frequency effective Hamiltonian **directly in the original Wannier
basis**, so there is no photon replica identification and the velocity
operator is a well-defined finite difference of the same matrix.

    H_eff(k) = H_0(k) + sum_{q=1..nq} [H_q, H_-q] / (q hbar omega) + O(1/w^2)

with the Fourier components

    H_q(k) = sum_R H(R) exp(2 pi i k.R) (1/T) ∫ exp(i A(t).d_R) e^{-i q w t} dt.

Fourier convention: ``H_q`` is the ``e^{-iq omega t}`` coefficient of
``H(t) = sum_q H_q e^{+iq omega t}`` (see
:func:`floquet_soc.mnosp.bessel.floquet_phase_components`, which projects
with ``exp(-i q omega t)``).  In this convention the first-order van Vleck
formula is ``[H_q, H_-q]/(q hbar omega)``, identical to
:mod:`floquet_soc.solvers.effective` and to the independent analytic
reference ``floquet_reference.py``.  The MATLAB ``Magnus_Hk.m`` writes
``[H_-q, H_q]/(q w)`` because its H_q uses the conjugate time phase
(``e^{+iq omega t}``); using MATLAB's ordering together with the Python
projection turns the correction inside out (flips circular-polarisation
handedness), so the orientation is NOT interchangeable here.

Validity: 1/omega expansion requires hbar*omega well above the bandwidth and
away from multiphoton resonances.  :func:`high_frequency_check` reports the
size of the correction relative to the smallest level spacing.
"""
from __future__ import annotations

import numpy as np

from ..core.wannier import assert_hermitian
from ..drives.peierls import _hr_arrays
from .bessel import floquet_phase_components

TWO_PI = 2.0 * np.pi


def floquet_fourier_components(model, drive, k, nq=1, n_step=400,
                               analytic=False):
    """Fourier components ``H_q(k)`` for ``q = -nq..nq``.

    Returns a dict ``q -> (nw,nw)`` complex matrix.  Uses the Peierls phase
    from :func:`floquet_phase_components`, so it is consistent with
    ``peierls.peierls_Hk`` (and therefore with the validated MAT_C engine).
    """
    Rlist, HR, ndegen, d = _hr_arrays(model)
    k = np.asarray(k, float).reshape(3)
    phase = np.exp(1j * TWO_PI * (np.asarray(Rlist, float) @ k))
    pref = phase if ndegen is None else phase / np.asarray(ndegen, float)
    comps = floquet_phase_components(model, drive, nq=nq, n_step=n_step,
                                     analytic=analytic)
    return {q: np.einsum("r,rnm,rnm->nm", pref, ph, HR)
            for q, ph in comps.items()}


def van_vleck_hk(model, drive, k, nq=1, n_step=400, analytic=False,
                 check_validity=False):
    """Return ``H_eff(k)`` as a Hermitian ``(nw,nw)`` matrix.

    ``nq`` is the number of photon harmonics in the 1/omega correction (the
    MATLAB ``nq``).  This is the callable used by
    ``topology.hamiltonian_fn(..., solver="van_vleck")``.
    """
    hp = floquet_fourier_components(model, drive, k, nq=nq, n_step=n_step,
                                    analytic=analytic)
    H = np.array(hp[0], complex, copy=True)
    corr = np.zeros_like(H)
    for q in range(1, int(nq) + 1):
        if q in hp and -q in hp:
            # van Vleck first order in H(t) = sum_q H_q e^{+iq omega t}:
            # [H_q, H_-q]/(q hw); matches solvers.effective and the
            # independent reference (floquet_reference.py).
            corr += (hp[q] @ hp[-q] - hp[-q] @ hp[q]) / (q * drive.hw)
    H = H + corr
    if check_validity:
        H0 = 0.5 * (hp[0] + hp[0].conj().T)
        info = high_frequency_check(H0, corr)
        if not info["valid"]:
            from ..solvers.effective import HighFrequencyNotValid
            raise HighFrequencyNotValid(info["message"])
    # No silent Hermiticity averaging: H_q^dag = H_-q makes H_eff Hermitian
    # by construction; a residual above rounding means an upstream defect.
    assert_hermitian(H, rtol=1e-9, what="van Vleck H_eff")
    return H

def cached_van_vleck_hamiltonian(model, drive, nq=1, n_step=400,
                                 analytic=False):
    """Build ``H_eff(k)`` with the Peierls phase integral precomputed once.

    ``floquet_phase_components`` depends only on ``(model, drive)``, not on
    ``k``; the previous per-k call repeated the whole time quadrature for
    every mesh point (hours for a parameter scan).  Here the phase tensors
    ``phi_q(R)`` are evaluated once and reused, so each k only costs a
    ``(nrpts,nw,nw)`` einsum plus the commutators.

    The returned callable is numerically identical to :func:`van_vleck_hk`.
    """
    Rlist, HR, ndegen, _d = _hr_arrays(model)
    Rf = np.asarray(Rlist, float)
    ph = floquet_phase_components(model, drive, nq=nq, n_step=n_step,
                                  analytic=analytic)
    qs = list(range(-int(nq), int(nq) + 1))
    den = None if ndegen is None else np.asarray(ndegen, float)

    def hk(k):
        k = np.asarray(k, float).reshape(3)
        pref = np.exp(1j * TWO_PI * (Rf @ k))
        if den is not None:
            pref = pref / den
        hp = {q: np.einsum("r,rnm,rnm->nm", pref, ph[q], HR) for q in qs}
        H = np.array(hp[0], complex, copy=True)
        for q in range(1, int(nq) + 1):
            if q in hp and -q in hp:
                H += (hp[q] @ hp[-q] - hp[-q] @ hp[q]) / (q * drive.hw)
        assert_hermitian(H, rtol=1e-9, what="van Vleck H_eff (cached)")
        return H

    return hk


def van_vleck_hamiltonian(model, drive, k, nq=1, n_step=400, dk=1e-5,
                          analytic=False):
    """``(H_eff, dH_eff/dk, d2H_eff/dk2)`` for the response formulas.

    ``H_eff`` is analytic (Bessel/quadrature); the k-derivatives use central
    finite differences of ``H_eff`` with step ``dk`` (fractional units).
    This is the Python counterpart of ``Hk_TimeAve_v2.m``'s three outputs.
    """
    k = np.asarray(k, float).reshape(3)

    def f(kk):
        return van_vleck_hk(model, drive, kk, nq=nq, n_step=n_step,
                            analytic=analytic)

    H0 = f(k)
    nw = H0.shape[0]
    dH = np.zeros((3, nw, nw), complex)
    d2H = np.zeros((3, 3, nw, nw), complex)
    e = [np.eye(3)[i] * dk for i in range(3)]
    plus = [f(k + e[i]) for i in range(3)]
    minus = [f(k - e[i]) for i in range(3)]
    for i in range(3):
        dH[i] = (plus[i] - minus[i]) / (2 * dk)
        d2H[i, i] = (plus[i] - 2 * H0 + minus[i]) / (dk ** 2)
    for i in range(3):
        for j in range(i + 1, 3):
            val = (f(k + e[i] + e[j]) - f(k + e[i] - e[j])
                   - f(k - e[i] + e[j]) + f(k - e[i] - e[j])) / (4 * dk ** 2)
            d2H[i, j] = val
            d2H[j, i] = val
    return H0, dH, d2H


def high_frequency_check(H0, corr):
    """Report whether the 1/omega correction is small vs level spacings."""
    eig = np.linalg.eigvalsh(0.5 * (H0 + H0.conj().T))
    spacings = np.diff(np.sort(eig))
    positive = spacings[spacings > 1e-9]
    scale = float(positive.min()) if positive.size else float(np.max(np.abs(eig)))
    size = float(np.max(np.abs(corr)))
    valid = size <= 0.5 * max(scale, 1e-12)
    return dict(valid=valid, correction=size, spacing_scale=scale,
                ratio=size / max(scale, 1e-12),
                message=(f"1/omega correction {size:.3g} eV vs level "
                         f"spacing {scale:.3g} eV"))
