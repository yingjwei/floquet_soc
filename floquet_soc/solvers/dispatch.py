# -*- coding: utf-8 -*-
"""Solver dispatch: one ``H(k)`` callable for every Floquet solver level.

The light-matter Hamiltonian can be evaluated at five levels:

* ``static``     -- plain Wannier ``H(k)`` (no drive);
* ``effective``  -- high-frequency van Vleck ``H_eff(k)`` (:mod:`floquet_soc.solvers.effective`);
* ``sambe``      -- extended-space Sambe Floquet Hamiltonian (:mod:`floquet_soc.solvers.sambe`);
* ``van_vleck``  -- time-averaged / Magnus Hamiltonian in the Wannier basis
  (:mod:`floquet_soc.mnosp.van_vleck`);
* ``self_energy``-- recursive Floquet self-energy, non-perturbative in 1/omega
  (:mod:`floquet_soc.mnosp.self_energy`).

``hamiltonian_fn`` returns a callable ``H(k)`` so downstream observables can
be evaluated on any of these levels without duplicating the dispatch logic.
"""
from __future__ import annotations

import numpy as np

__all__ = ["SolverDispatchError", "hamiltonian_fn"]


class SolverDispatchError(ValueError):
    """The requested solver name is not one of the supported levels."""


def hamiltonian_fn(model, drive, solver: str, n_harm=3, pmax=None,
                   n_step=400, **kwargs):
    """Return a callable ``H(k)`` for the requested solver level.

    Extra ``kwargs`` are solver-specific; ``self_energy`` accepts ``eta``
    (resolvent broadening), ``nsc`` (max self-consistency cycles) and
    ``damping`` (linear mixing).
    """
    solver = (solver or "static").lower()
    if solver == "static":
        return lambda k: model.Hk(np.asarray(k, float))
    if solver == "effective":
        from .effective import effective_hamiltonian
        vv_order = int(kwargs.get("vv_order", 1))
        check_validity = kwargs.get("check_validity", "warn")

        def heff(k):
            return effective_hamiltonian(model, drive, np.asarray(k, float),
                                         vv_order=vv_order, n_harm=n_harm,
                                         n_step=n_step, pmax=pmax,
                                         check_validity=check_validity)
        return heff
    if solver == "sambe":
        from .sambe import fourier_components, sambe_matrix

        def hsambe(k):
            hp = fourier_components(model, drive, np.asarray(k, float),
                                    n_harm=n_harm, n_step=n_step, pmax=pmax)
            return sambe_matrix(hp, drive.hw, n_harm)
        return hsambe
    if solver == "van_vleck":
        from ..mnosp.van_vleck import cached_van_vleck_hamiltonian
        # The Peierls phase integral is k-independent; precompute it once
        # instead of repeating the time quadrature at every mesh point.
        return cached_van_vleck_hamiltonian(model, drive, nq=max(1, n_harm),
                                            n_step=n_step,
                                            vv_order=int(kwargs.get("vv_order",
                                                                    1)))
    if solver == "self_energy":
        from ..mnosp.self_energy import cached_recursive_self_energy
        eta = kwargs.get("eta", 0.05)
        nsc = kwargs.get("nsc", 300)
        damping = kwargs.get("damping", 1.0)
        return cached_recursive_self_energy(model, drive, eta=eta, nsc=nsc,
                                            n_step=n_step, damping=damping)
    raise SolverDispatchError(
        f"unknown solver {solver!r} "
        f"(static/effective/sambe/van_vleck/self_energy)")
