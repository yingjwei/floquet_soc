# -*- coding: utf-8 -*-
"""Recursive Floquet self-energy solver (port of ``Floquet_Recursive_SelfEnergy.m``).

Why this solver
---------------
The van Vleck / Magnus route (``mnosp/van_vleck.py``) divides by ``q*hw``,
so it is only valid when ``hw`` exceeds the bandwidth and all multiphoton
resonances.  On the benchmark material that window does not exist: the correction needed to
close the 0.38 eV gap is already 3--53x the smallest level spacing.

Zhou's ``Floquet_Recursive_SelfEnergy.m`` takes a different route.  It keeps
only the m=0,+-1 photon sectors but couples them **self-consistently**:

    Sigma1  = H_-1 (E - H0 - Sigma0)^-1 H_+1
    Sigma_1 = H_+1 (E - H0 - Sigma0)^-1 H_-1
    Sigma0  = H_+1 (E - H0 - hw - Sigma1)^-1 H_-1
            + H_-1 (E - H0 + hw - Sigma_1)^-1 H_+1
    H_eff   = H0 + Sigma0,   E <- eig(H_eff)  (iterate to convergence)

Because the denominators are iterated rather than expanded in 1/hw, this
remains meaningful at ``hw`` comparable to the band gap.  The price is a
first-order truncation in the photon coupling and a small imaginary
broadening ``eta`` in the resolvents.

Difference from the MATLAB original
-----------------------------------
The original returns only eigenvalues (``E_new = eig(H)``) and discards the
eigenvectors, so it cannot produce a Berry curvature.  Here we return the
converged Hermitian ``H_eff(k)``; the caller diagonalises it and gets
eigenvectors from the *same* matrix, which keeps the Kubo denominators and
the velocity operator self-consistent.

The energy ``E`` in the resolvents is frozen at the converged eigenvalues
(``diag(E_old)`` in the MATLAB code).  This is the standard Coulomb-hole /
self-consistent Floquet approximation.  We also expose ``e_reference`` so a
caller can instead pin all resolvents to a single energy (e.g. the Fermi
level); ``nsc``/``thres`` match the reference defaults.
"""
from __future__ import annotations

import numpy as np

from ..drives.peierls import _hr_arrays
from .bessel import floquet_phase_components


def _build_hk(Rlist, HR, ndegen, k, ph=None):
    """Bloch prefactor ``sum_R exp(ikR)/ndegen`` (``ph`` applied per R)."""
    k = np.asarray(k, float).reshape(3)
    pref = np.exp(2j * np.pi * (np.asarray(Rlist, float) @ k))
    if ndegen is not None:
        pref = pref / np.asarray(ndegen, float)
    if ph is None:
        return np.einsum("r,rnm->nm", pref, HR)
    return np.einsum("r,rnm,rnm->nm", pref, ph, HR)


def recursive_self_energy_hamiltonian(model, drive, k, eta=0.01, nsc=500,
                                      thres=1e-6, n_step=400,
                                      e_reference=None, damping=1.0,
                                      return_info=False):
    """Converged ``H_eff(k)`` from the recursive Floquet self-energy.

    Parameters mirror ``Floquet_Recursive_SelfEnergy.m``:
    ``eta`` (``ksi``) = 0.01, ``nsc`` = 500, ``thres`` = 1e-6.

    ``e_reference`` : None or float
        If None, the resolvent energy is updated self-consistently from the
        eigenvalues (MATLAB behaviour).  If a float, all resolvents use that
        fixed energy (e.g. E_F) -- useful when the self-consistent iteration
        oscillates between bands.
    ``damping`` : float in (0, 1]
        Linear mixing of Sigma0 between iterations; 1.0 is the MATLAB
        update.  Values <1 stabilise hard drives at the cost of more steps.

    Returns ``H_eff`` (nw,nw) complex Hermitian.  With ``return_info=True``
    returns ``(H_eff, info)`` where info has ``converged``, ``n_iter``,
    ``dE``, ``gap`` and ``sigma_norm``.
    """
    Rlist, HR, ndegen, _d = _hr_arrays(model)
    comps = floquet_phase_components(model, drive, nq=1, n_step=n_step)
    h0 = _build_hk(Rlist, HR, ndegen, k, comps[0])
    hp = _build_hk(Rlist, HR, ndegen, k, comps[1])
    hm = _build_hk(Rlist, HR, ndegen, k, comps[-1])
    # The two-centre Peierls phase is unitary, so H_+1 = H_-1^dag up to the
    # Bloch prefactor; symmetrise once to remove quadrature noise.
    h0 = 0.5 * (h0 + h0.conj().T)

    nw = h0.shape[0]
    eye = np.eye(nw, dtype=complex)
    hw = float(drive.hw)
    E_old = np.sort(np.linalg.eigvalsh(h0))
    sigma0 = np.zeros((nw, nw), complex)
    converged = False
    dE = np.inf
    info = {}
    for isc in range(1, int(nsc) + 1):
        if e_reference is None:
            energy = np.diag(E_old)
        else:
            energy = eye * float(e_reference)
        denom0 = energy + 1j * eta * eye - h0 - sigma0
        inv0 = np.linalg.inv(denom0)
        sigma1 = hm @ inv0 @ hp
        sigma_m1 = hp @ inv0 @ hm
        denom_p = energy + 1j * eta * eye - hw * eye - h0 - sigma1
        denom_m = energy + 1j * eta * eye + hw * eye - h0 - sigma_m1
        new_sigma = (hp @ np.linalg.inv(denom_p) @ hm
                     + hm @ np.linalg.inv(denom_m) @ hp)
        sigma0 = damping * new_sigma + (1.0 - damping) * sigma0
        heff = h0 + sigma0
        E_new = np.sort(np.linalg.eigvalsh(0.5 * (heff + heff.conj().T)))
        dE = float(np.linalg.norm(E_new - E_old))
        E_old = E_new
        if dE < thres:
            converged = True
            break

    heff = 0.5 * (heff + heff.conj().T)
    ev = np.linalg.eigvalsh(heff)
    if return_info:
        info = dict(converged=converged, n_iter=int(isc), dE=dE,
                    gap=float(ev[12] - ev[11]) if nw > 12 else float(ev[nw // 2] - ev[nw // 2 - 1]),
                    sigma_norm=float(np.max(np.abs(sigma0))),
                    eta=float(eta), hw=hw)
        return heff, info
    return heff


def cached_recursive_self_energy(model, drive, eta=0.01, nsc=500,
                                 thres=1e-6, n_step=400, e_reference=None,
                                 damping=1.0, return_info=False):
    """Return a fast ``H_eff(k)`` callable (Peierls phase cached over k).

    ``floquet_phase_components`` depends only on (model, drive), not on k;
    hoisting it out of the k-mesh loop removes the dominant cost of a scan.
    The returned callable is numerically identical to
    :func:`recursive_self_energy_hamiltonian`.
    """
    Rlist, HR, ndegen, _d = _hr_arrays(model)
    Rf = np.asarray(Rlist, float)
    comps = floquet_phase_components(model, drive, nq=1, n_step=n_step)
    den = None if ndegen is None else np.asarray(ndegen, float)
    nw = np.asarray(HR).shape[1]
    eye = np.eye(nw, dtype=complex)
    hw = float(drive.hw)
    ph0, php, phm = comps[0], comps[1], comps[-1]

    def hk(k, _info=False):
        k = np.asarray(k, float).reshape(3)
        pref = np.exp(2j * np.pi * (Rf @ k))
        if den is not None:
            pref = pref / den
        h0 = np.einsum("r,rnm,rnm->nm", pref, ph0, HR)
        hp = np.einsum("r,rnm,rnm->nm", pref, php, HR)
        hm = np.einsum("r,rnm,rnm->nm", pref, phm, HR)
        h0 = 0.5 * (h0 + h0.conj().T)
        E_old = np.sort(np.linalg.eigvalsh(h0))
        sigma0 = np.zeros((nw, nw), complex)
        converged = False
        dE = np.inf
        heff = h0.copy()
        for isc in range(1, int(nsc) + 1):
            energy = np.diag(E_old) if e_reference is None else eye * float(e_reference)
            inv0 = np.linalg.inv(energy + 1j * eta * eye - h0 - sigma0)
            sigma1 = hm @ inv0 @ hp
            sigma_m1 = hp @ inv0 @ hm
            new_sigma = (hp @ np.linalg.inv(energy + 1j * eta * eye - hw * eye - h0 - sigma1) @ hm
                         + hm @ np.linalg.inv(energy + 1j * eta * eye + hw * eye - h0 - sigma_m1) @ hp)
            sigma0 = damping * new_sigma + (1.0 - damping) * sigma0
            heff = h0 + sigma0
            E_new = np.sort(np.linalg.eigvalsh(0.5 * (heff + heff.conj().T)))
            dE = float(np.linalg.norm(E_new - E_old))
            E_old = E_new
            if dE < thres:
                converged = True
                break
        heff = 0.5 * (heff + heff.conj().T)
        if _info or _info_flag:
            ev = np.linalg.eigvalsh(heff)
            return heff, dict(converged=converged, n_iter=int(isc), dE=dE,
                              gap=float(ev[12] - ev[11]) if nw > 12 else float(ev[nw // 2] - ev[nw // 2 - 1]),
                              sigma_norm=float(np.max(np.abs(sigma0))),
                              eta=float(eta), hw=hw)
        return heff

    _info_flag = bool(return_info)
    return hk


def bare_gap(model, k, fill=12):
    """Static gap at the occupied/empty boundary (diagnostic helper)."""
    ev = np.linalg.eigvalsh(model.Hk(np.asarray(k, float)))
    return float(ev[fill] - ev[fill - 1])
