# -*- coding: utf-8 -*-
"""Eigenbasis (gauge-correct) recursive Floquet self-energy.

The shipped MATLAB ``Floquet_Recursive_SelfEnergy.m`` writes

    Sigma1 = H_-1 / (diag(E_old) + i ksi - H0 - Sigma0) * H1

with ``E_old = eig(H0)`` but ``H0`` still in the Wannier basis.  A diagonal
matrix of eigenvalues does not commute with a matrix in a different basis,
so the resolvent mixes representations.  This is benign only when H0 is
already diagonal (high-symmetry k).  Here we rotate H_{+-1} into the H0
eigenbasis first, where ``diag(E_old)`` and H0 are both diagonal:

    H0'   = diag(E0)
    H_q'  = U^dag H_q U
    Sigma iterated in the SAME basis, then rotated back.

This is the mathematically consistent version of the same physical approximation.
"""
from __future__ import annotations

import numpy as np

from ..drives.peierls import _hr_arrays
from .bessel import floquet_phase_components


def _assemble(Rlist, HR, ndegen, k, ph, hermitize=False):
    k = np.asarray(k, float).reshape(3)
    pref = np.exp(2j * np.pi * (np.asarray(Rlist, float) @ k))
    if ndegen is not None:
        pref = pref / np.asarray(ndegen, float)
    out = np.einsum("r,rnm,rnm->nm", pref, ph, HR)
    return 0.5 * (out + out.conj().T) if hermitize else out


def recursive_self_energy_basis(model, drive, k, eta=0.01, nsc=500,
                                thres=1e-6, n_step=400, damping=1.0,
                                return_info=False):
    """Converged ``H_eff(k)`` in the Wannier basis, eigenbasis iteration."""
    Rlist, HR, ndegen, _d = _hr_arrays(model)
    comps = floquet_phase_components(model, drive, nq=1, n_step=n_step)
    h0 = _assemble(Rlist, HR, ndegen, k, comps[0], hermitize=True)
    hp = _assemble(Rlist, HR, ndegen, k, comps[1])
    hm = _assemble(Rlist, HR, ndegen, k, comps[-1])

    E0, U = np.linalg.eigh(h0)
    hp_b = U.conj().T @ hp @ U
    hm_b = U.conj().T @ hm @ U
    nw = len(E0)
    eye = np.eye(nw, dtype=complex)
    hw = float(drive.hw)
    E_old = np.sort(E0.copy())
    sigma0 = np.zeros((nw, nw), complex)
    converged = False
    dE = np.inf
    heff_b = np.diag(E0).astype(complex)
    for isc in range(1, int(nsc) + 1):
        energy = np.diag(E_old)
        inv0 = np.linalg.inv(energy + 1j * eta * eye - np.diag(E0) - sigma0)
        sigma1 = hm_b @ inv0 @ hp_b
        sigma_m1 = hp_b @ inv0 @ hm_b
        new_sigma = (
            hp_b @ np.linalg.inv(energy + 1j * eta * eye - hw * eye - np.diag(E0) - sigma1) @ hm_b
            + hm_b @ np.linalg.inv(energy + 1j * eta * eye + hw * eye - np.diag(E0) - sigma_m1) @ hp_b
        )
        sigma0 = damping * new_sigma + (1.0 - damping) * sigma0
        heff_b = np.diag(E0) + sigma0
        E_new = np.sort(np.linalg.eigvalsh(0.5 * (heff_b + heff_b.conj().T)))
        dE = float(np.linalg.norm(E_new - E_old))
        E_old = E_new
        if dE < thres:
            converged = True
            break
    heff_b = 0.5 * (heff_b + heff_b.conj().T)
    heff = U @ heff_b @ U.conj().T
    heff = 0.5 * (heff + heff.conj().T)
    if return_info:
        ev = np.linalg.eigvalsh(heff)
        return heff, dict(converged=converged, n_iter=int(isc), dE=dE,
                          gap=float(ev[12] - ev[11]) if nw > 12 else float(ev[nw // 2] - ev[nw // 2 - 1]),
                          sigma_norm=float(np.max(np.abs(sigma0))),
                          eta=float(eta), hw=hw)
    return heff


def cached_self_energy_basis(model, drive, eta=0.01, nsc=500,
                             thres=1e-6, n_step=400, damping=1.0,
                             return_info=False):
    """k-cached callable returning ``H_eff(k)`` (eigenbasis iteration)."""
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
        h0 = 0.5 * (h0 + h0.conj().T)
        hp = np.einsum("r,rnm,rnm->nm", pref, php, HR)
        hm = np.einsum("r,rnm,rnm->nm", pref, phm, HR)
        E0, U = np.linalg.eigh(h0)
        hp_b = U.conj().T @ hp @ U
        hm_b = U.conj().T @ hm @ U
        E_old = np.sort(E0.copy())
        sigma0 = np.zeros((nw, nw), complex)
        converged = False
        dE = np.inf
        heff_b = np.diag(E0).astype(complex)
        H0d = np.diag(E0)
        for isc in range(1, int(nsc) + 1):
            energy = np.diag(E_old)
            inv0 = np.linalg.inv(energy + 1j * eta * eye - H0d - sigma0)
            sigma1 = hm_b @ inv0 @ hp_b
            sigma_m1 = hp_b @ inv0 @ hm_b
            new_sigma = (
                hp_b @ np.linalg.inv(energy + 1j * eta * eye - hw * eye - H0d - sigma1) @ hm_b
                + hm_b @ np.linalg.inv(energy + 1j * eta * eye + hw * eye - H0d - sigma_m1) @ hp_b
            )
            sigma0 = damping * new_sigma + (1.0 - damping) * sigma0
            heff_b = H0d + sigma0
            E_new = np.sort(np.linalg.eigvalsh(0.5 * (heff_b + heff_b.conj().T)))
            dE = float(np.linalg.norm(E_new - E_old))
            E_old = E_new
            if dE < thres:
                converged = True
                break
        heff = 0.5 * (heff_b + heff_b.conj().T)
        heff = U @ heff @ U.conj().T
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
