# -*- coding: utf-8 -*-
"""Recursive Floquet self-energy with FIXED energy reference (stable branch).

Diagnosis that motivated this variant
-------------------------------------
``Floquet_Recursive_SelfEnergy.m`` (and our port) updates the resolvent
energy from the sorted eigenvalues every cycle: ``E <- eig(H0 + Sigma)``.
On the benchmark material the 26-band spectrum has near-degeneracies; sorting re-orders nearly
equal eigenvalues between cycles, so the self-energy jumps between branches.
We measured a 0.17 eV eigenvalue discontinuity for a k step of 0.01 -- a
clear numerical artefact that destroys any Berry-curvature integral.

Fix: keep the resolvent energy pinned to the *unperturbed* eigenvalues E0,
which are a smooth function of k (except at genuine static degeneracies).
The self-energy is then a smooth, single-valued function of k:

    Sigma = H_+1 (E0 - hw - H0 - H_-1 (E0 - H0 - Sigma)^-1 H_+1)^-1 H_-1
          + H_-1 (E0 + hw - H0 - H_+1 (E0 - H0 - Sigma)^-1 H_-1)^-1 H_+1

Only Sigma is iterated; E0 is fixed.  Physically this is the "quasiparticle
energy = bare energy" static approximation, valid when the light-induced
shift is small compared with level spacings away from the resonance.
"""
from __future__ import annotations

import numpy as np

from ..drives.peierls import _hr_arrays
from .bessel import floquet_phase_components


def cached_self_energy_fixed(model, drive, eta=0.05, nsc=100,
                             thres=1e-7, n_step=400, damping=0.5,
                             return_info=False):
    """k-cached ``H_eff(k)`` with resolvent energy fixed at bare E0."""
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
        H0d = np.diag(E0)
        energy = H0d                       # FIXED: no eigen-energy feedback
        hp_b = U.conj().T @ hp @ U
        hm_b = U.conj().T @ hm @ U
        sigma0 = np.zeros((nw, nw), complex)
        converged = False
        dS = np.inf
        for isc in range(1, int(nsc) + 1):
            inv0 = np.linalg.inv(energy + 1j * eta * eye - H0d - sigma0)
            s1 = hm_b @ inv0 @ hp_b
            sm1 = hp_b @ inv0 @ hm_b
            new_sigma = (
                hp_b @ np.linalg.inv(energy + 1j * eta * eye - hw * eye - H0d - s1) @ hm_b
                + hm_b @ np.linalg.inv(energy + 1j * eta * eye + hw * eye - H0d - sm1) @ hp_b
            )
            new_sigma = 0.5 * (new_sigma + new_sigma.conj().T)
            dS = float(np.max(np.abs(new_sigma - sigma0)))
            sigma0 = damping * new_sigma + (1.0 - damping) * sigma0
            if dS < thres:
                converged = True
                break
        heff_b = H0d + sigma0
        heff = U @ heff_b @ U.conj().T
        heff = 0.5 * (heff + heff.conj().T)
        if _info or _info_flag:
            ev = np.linalg.eigvalsh(heff)
            return heff, dict(converged=converged, n_iter=int(isc), dS=dS,
                              gap=float(ev[12] - ev[11]) if nw > 12
                              else float(ev[nw // 2] - ev[nw // 2 - 1]),
                              sigma_norm=float(np.max(np.abs(sigma0))),
                              eta=float(eta), hw=hw)
        return heff

    _info_flag = bool(return_info)
    return hk
