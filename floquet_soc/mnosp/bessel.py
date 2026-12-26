# -*- coding: utf-8 -*-
"""Port of ``MatFuncts/generalized_bessel.m`` and ``FloPhase_ave.m``.

The MATLAB function is::

    [phi, rho] = cart2pol(x, y);
    J_n = exp(-1i*n*phi) .* besselj(n, rho);

i.e. ``phi = arctan2(y, x)`` and ``rho = hypot(x, y)``.  The MATLAB header
claims ``J_n(0, a) = i^n j_n(a)``; the code actually gives ``(-i)^n j_n(a)``
(the header line is a typo, since ``cart2pol(0,a)`` returns ``phi = pi/2``).
We follow the code and document the discrepancy in the module docstring of :mod:`floquet_soc.mnosp`.

More importantly, the repository's ``Hk_TimeAve_v2.m`` calls
``FloPhase_ave`` with a 10-argument signature while the shipped
``FloPhase_ave.m`` takes 7 -- the two versions are out of sync.  To avoid
inheriting that ambiguity, :func:`floquet_phase_average` evaluates the
Peierls phase by an explicit time average of ``H(k,t)`` (the convention
already used by :mod:`floquet_soc.drives.peierls`), with the analytic Bessel
form retained as a cross-check.
"""
from __future__ import annotations

import numpy as np
from scipy.special import jv

from ..drives.peierls import _hr_arrays


def generalized_bessel(n, x, y):
    """Generalized Bessel ``J_n(x,y) = exp(-i n phi) * j_n(rho)``.

    ``n`` is an integer (scalar); ``x``/``y`` are scalars or arrays of the
    same shape.  Returns a complex scalar or array.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same shape, got "
                         f"{x.shape} and {y.shape}")
    phi = np.arctan2(y, x)
    rho = np.hypot(x, y)
    out = np.exp(-1j * int(n) * phi) * jv(int(n), rho)
    return complex(out) if out.ndim == 0 else out


def floquet_phase_components(model, drive, nq=1, n_step=400,
                             analytic=False) -> dict[int, np.ndarray]:
    """All Peierls phase Fourier components ``q = -nq..nq`` in one pass.

    Each entry has shape ``(nrpts, nw, nw)`` and equals

        phi_q(R) = (1/T) ∫_0^T exp(i A(t).d_R) exp(-i q omega t) dt.

    ``d_R`` is the Wannier displacement tensor ``R_cart + tau_j - tau_i``,
    so the phase includes the Wannier-centre (Berry-connection) part that a
    plain ``exp(2 pi i k.R)`` Bloch phase omits.

    The time loop is streamed (one ``(nrpts,nw,nw)`` array at a time) rather
    than building an ``(n_step,nrpts,nw,nw)`` tensor: for a 26-Wannier
    system the latter would need >1 GB.

    With ``analytic=True`` the integral is evaluated with
    :func:`generalized_bessel`; this is a convention cross-check only.
    """
    Rlist, HR, ndegen, d = _hr_arrays(model)
    nq = max(int(nq), 0)
    qs = list(range(-nq, nq + 1))
    shape = d.shape[:3]
    if analytic:
        P = drive.A0 * (drive.e1 + drive.ratio * np.cos(drive.phi) * drive.e2)
        Q = -drive.A0 * drive.ratio * np.sin(drive.phi) * drive.e2
        dd = np.einsum("rnmc,c->rnm", d, P)
        bb = np.einsum("rnmc,c->rnm", d, Q)
        g = np.hypot(dd, bb)
        theta = np.arctan2(bb, dd)
        return {q: (1j ** q) * jv(q, g) * np.exp(-1j * q * theta)
                for q in qs}

    n = max(int(n_step), 4 * (2 * nq + 1))
    j = np.arange(n, dtype=float)
    A = np.asarray(drive.A(2 * np.pi * j / (drive.omega * n)))   # (n,3)
    weights = {q: np.exp(-2j * np.pi * q * j / n) for q in qs}
    out = {q: np.zeros(shape, complex) for q in qs}
    for it in range(n):
        ph = np.exp(1j * np.einsum("rnmc,c->rnm", d, A[it]))
        for q in qs:
            out[q] += weights[q][it] * ph
    for q in qs:
        out[q] /= n
    return out


def floquet_phase_average(model, drive, q=0, n_step=400,
                          analytic=False) -> np.ndarray:
    """Single Fourier component ``q`` of the Peierls phase average."""
    comps = floquet_phase_components(model, drive, abs(int(q)), n_step,
                                     analytic=analytic)
    return comps[int(q)]
