# -*- coding: utf-8 -*-
"""Analytic rotating-field two-level model (public validation case A).

Minimal-coupling Hamiltonian::

    H(k) = (g / q0) * (k_x sigma_x - s k_y sigma_y)

driven by a circular vector potential ``A(t) = A0 (cos(omega t),
-s_drive sin(omega t), 0)`` with ``q0 = |A0| = gamma / a_ref``.  Because
``H(k + A(t))`` is linear in the momentum, the driven Hamiltonian is the
textbook rotating-field two-level problem::

    H(t) = g [cos(omega t) sigma_x + s * s_drive * sin(omega t) sigma_y]

The exact quasienergies are ``eps_pm = +- [sqrt((hbar omega / 2)^2 + g^2)
- hbar omega / 2]``.  The first-order van Vleck Hamiltonian is
``H_eff = H_0 -/+ (g^2 / hbar omega) sigma_z``, whose sign flips with the
drive handedness.

The model has no reciprocal-space periodicity (it is a continuum k.p
linearisation), so it is exercised through the solver interfaces rather than
through a Wannier90 ``_hr.dat`` file.  It has no ``HR`` attribute, so the
generic solvers take their analytic minimal-coupling branch.
"""
from __future__ import annotations

import numpy as np

from ..core.spin_operator import SPIN_HALF, SIGMA
from ..observables.spin_texture import spin_texture


class RotatingTwoLevelModel:
    """Two-level continuum model with a linear-in-k coupling."""

    kind = "analytic"
    name = "RotatingTwoLevel"

    def __init__(self, g: float = 0.1, q0: float = 1.0, sign: int = 1):
        self.g = float(g)
        self.q0 = float(q0)
        if self.q0 <= 0:
            raise ValueError("q0 must be positive")
        self.sign = 1 if int(sign) >= 0 else -1
        self.nw = 2
        # The model is independent of k in its spectrum; the metadata below
        # only keeps the analytic model compatible with the generic helpers.
        self.lattice = np.diag([1.0, 1.0, 1.0])
        self.a_ref = 1.0
        self.tau = np.zeros((self.nw, 3))

    def Hk(self, k) -> np.ndarray:
        k = np.asarray(k, float).reshape(3)
        return (self.g / self.q0) * (
            k[0] * SIGMA[0] - self.sign * k[1] * SIGMA[1])

    def Hk_batch(self, kpts) -> np.ndarray:
        kpts = np.atleast_2d(np.asarray(kpts, float))
        return np.array([self.Hk(k) for k in kpts])

    def static_bands(self, kpts) -> np.ndarray:
        return np.linalg.eigvalsh(self.Hk_batch(kpts))

    def spin_ops(self):
        return SPIN_HALF

    def spin_at(self, k):
        return spin_texture(self.Hk(k), SPIN_HALF)

    def splitting(self, k) -> float:
        ev = np.linalg.eigvalsh(self.Hk(k))
        return float(ev[1] - ev[0])
