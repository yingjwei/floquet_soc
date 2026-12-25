# -*- coding: utf-8 -*-
"""Shared high-frequency (van Vleck / Magnus) kernel.

Conventions (single source of truth)
------------------------------------
``H(k, t) = sum_p H_p(k) exp(+i p hbar omega t)`` with the Fourier components
projected by ``exp(-i p hbar omega t)``::

    H_p(k) = (1/T) int_0^T H(k, t) exp(-i p hbar omega t) dt.

In this convention the first-order van Vleck effective Hamiltonian is::

    H_eff = H_0 + sum_{p>0} [H_p, H_{-p}] / (p hbar omega) + O(1/omega^2).

Order parameter
---------------
``vv_order`` is the *number of commutator orders* in the 1/omega expansion:

* ``vv_order=0`` : ``H_eff = H_0`` (time average only);
* ``vv_order=1`` : ``H_eff = H_0 + first 1/omega correction``.

The legacy keyword ``order`` of :func:`floquet_soc.solvers.effective.
effective_hamiltonian` used *1-based* numbering (``order=1`` meant ``H_0``,
``order=2`` the first correction).  Its meaning is frozen forever
(``order=1 -> vv_order=0``, ``order=2 -> vv_order=1``); passing both keywords
is an error.  Second and higher commutator orders are not implemented and are
rejected explicitly rather than silently truncated.

The module also hosts the graded high-frequency validity check shared by
:mod:`floquet_soc.solvers.effective` and :mod:`floquet_soc.mnosp.van_vleck`.
"""
from __future__ import annotations

import warnings

import numpy as np


class HighFrequencyNotValid(RuntimeError):
    """Raised only in strict mode when the 1/omega expansion is unreliable."""


class HighFrequencyWarning(UserWarning):
    """The 1/omega expansion is used outside its nominal validity regime."""


def resolve_vv_order(order=None, vv_order=None) -> int:
    """Translate the legacy ``order`` keyword or the new ``vv_order`` (0/1)."""
    if order is not None and vv_order is not None:
        raise ValueError(
            "pass either vv_order (0/1) or the legacy order (1/2), not both")
    if vv_order is not None:
        value = int(vv_order)
        if value not in (0, 1):
            raise ValueError(
                f"vv_order={vv_order!r} is not supported; only vv_order=0 "
                f"(H_0) and vv_order=1 (first 1/omega correction) are "
                f"implemented")
        return value
    if order is None:
        return 1
    value = int(order)
    if value not in (1, 2):
        raise ValueError(
            f"effective_hamiltonian: order={order!r} is not supported; "
            f"legacy order=1 -> H_0, order=2 -> first 1/omega correction "
            f"(or use vv_order=0/1).  Higher orders are not implemented.")
    return value - 1


def vv_correction(hp, hw, n_harm=None):
    """First-order 1/omega commutator sum ``sum_{p>0} [H_p, H_-p]/(p hw)``."""
    hw = float(hw)
    if not np.isfinite(hw) or hw <= 0:
        raise ValueError(f"photon energy hbar*omega must be positive, got {hw}")
    if 0 not in hp:
        raise ValueError("Fourier components must contain H_0")
    if n_harm is None:
        n_harm = max((abs(int(p)) for p in hp if int(p) != 0), default=0)
    corr = np.zeros_like(np.asarray(hp[0]), dtype=complex)
    for p in range(1, int(n_harm) + 1):
        if p in hp and -p in hp:
            corr += (hp[p] @ hp[-p] - hp[-p] @ hp[p]) / (p * hw)
    return corr


def vv_from_components(hp, hw, vv_order=1, n_harm=None):
    """Build ``H_eff`` from Fourier components ``hp`` (``p -> H_p``).

    ``vv_order=0`` returns ``H_0``; ``vv_order=1`` adds the first-order
    commutator sum over ``p = 1..n_harm`` (all available ``|p| <= n_harm``
    when ``n_harm`` is None).  The result is *not* Hermitised: ``H_p^dag =
    H_-p`` makes it Hermitian by construction and a residual signals an
    upstream defect.
    """
    if vv_order not in (0, 1):
        raise ValueError(f"vv_order must be 0 or 1, got {vv_order!r}")
    if 0 not in hp:
        raise ValueError("Fourier components must contain H_0")
    H = np.array(hp[0], dtype=complex, copy=True)
    if vv_order == 0:
        return H
    return H + vv_correction(hp, hw, n_harm=n_harm)


def high_frequency_check(H0, corr, warn_ratio=0.1, valid_ratio=0.5,
                         strong_ratio=2.0):
    """Graded validity report for the first-order 1/omega expansion.

    The correction magnitude ``max|corr|`` is compared with the smallest
    positive level spacing of ``H0`` (the multiphoton-resonance scale):

    * ``ratio <= warn_ratio``         -> level ``"ok"``, status ``"PASS"``
    * ``warn_ratio < ratio <= valid`` -> level ``"weak"``, status ``"WARN"``
    * ``valid < ratio <= strong``     -> level ``"marginal"``, status ``"WARN"``
    * ``ratio > strong``              -> level ``"invalid"``, status ``"FAIL"``

    ``valid`` keeps the historical boolean meaning (``ratio <= 0.5``); the
    keywords ``level`` / ``status`` give the three-level grading used by the
    callers (the default behaviour is a warning, never a silent hard stop).
    """
    eig = np.linalg.eigvalsh(0.5 * (H0 + H0.conj().T))
    spacings = np.diff(np.sort(eig))
    positive = spacings[spacings > 1e-9]
    scale = float(positive.min()) if positive.size else float(
        max(np.max(np.abs(eig)), 1e-12))
    size = float(np.max(np.abs(corr)))
    ratio = size / max(scale, 1e-12)
    if ratio <= warn_ratio:
        level, status = "ok", "PASS"
    elif ratio <= valid_ratio:
        level, status = "weak", "WARN"
    elif ratio <= strong_ratio:
        level, status = "marginal", "WARN"
    else:
        level, status = "invalid", "FAIL"
    valid = ratio <= valid_ratio
    message = (f"1/omega correction {size:.3g} eV vs level spacing "
               f"{scale:.3g} eV (ratio {ratio:.2f}, {level})")
    if not valid:
        message += ("; the high-frequency expansion is not reliable here "
                    "(use the Sambe or time-evolution solver)")
    return dict(valid=bool(valid), level=level, status=status,
                correction=size, spacing_scale=scale, ratio=float(ratio),
                warn_ratio=float(warn_ratio), valid_ratio=float(valid_ratio),
                strong_ratio=float(strong_ratio), message=message)


def parse_check_mode(check_validity) -> str:
    """Normalise ``check_validity`` to ``"off" | "warn" | "raise"``."""
    if check_validity is None or check_validity is False:
        return "off"
    if check_validity is True or check_validity == "warn":
        return "warn"
    if check_validity in ("raise", "strict", "error"):
        return "raise"
    if check_validity in ("off", "none", "ignore"):
        return "off"
    raise ValueError(
        f"unknown check_validity={check_validity!r} "
        f"(use False/'off', True/'warn', or 'raise')")


def handle_high_frequency(H0, corr, check_validity="warn", context="H_eff"):
    """Apply the graded high-frequency policy; returns the check dict or None.

    ``True``/``"warn"`` emits :class:`HighFrequencyWarning` when the graded
    check is not ``"ok"``.  ``"raise"``/``"strict"`` raises
    :class:`HighFrequencyNotValid` when the correction exceeds the historical
    ``0.5 * spacing`` threshold.  The old behaviour of raising on every
    marginal point is therefore opt-in.
    """
    mode = parse_check_mode(check_validity)
    if mode == "off":
        return None
    info = high_frequency_check(H0, corr)
    if mode == "raise":
        if not info["valid"]:
            raise HighFrequencyNotValid(f"{context}: {info['message']}")
        return info
    if info["status"] != "PASS":
        warnings.warn(f"{context}: {info['message']}",
                      HighFrequencyWarning, stacklevel=3)
    return info
