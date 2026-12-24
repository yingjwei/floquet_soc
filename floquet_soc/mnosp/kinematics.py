# -*- coding: utf-8 -*-
"""Band kinematics: the ``buildHk`` / ``calc_vmn`` / ``calc_rmn_omn`` family.

Ports the core of ``Wan2Optics.m`` (local function ``buildHk``), plus
``calc_vmn.m``, ``calc_rmn_omn.m``, ``calc_wmn.m``, ``calc_rdk.m``,
``calc_Imn.m``, ``delta_funct.m``, ``PV_inverse.m``, ``comm.m`` and
``voigt.m``.

Gauge convention
----------------
``WannierModel.Hk`` uses the Wannier90 Bloch phase ``exp(2 pi i k.R)``.
The MATLAB ``buildHk`` instead uses ``exp(i (R.alatt - (tau_i - tau_j)).bk)``;
the two differ by the k-dependent unitary ``diag(exp(-i bk.tau))``.  Energies
agree, but velocity/Berry-connection matrix elements do not.  We keep the
Wannier90 convention as the default so that ``build_hk`` reproduces
``model.Hk`` exactly (and the analytic derivatives are exact finite-difference
derivatives of it), and expose ``include_centres=True`` for the MATLAB-style
Hamiltonian whose k-derivative carries the Wannier-centre position operator.

All indices in this module are **0-based** (MATLAB uses 1-based).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..drives.peierls import _hr_arrays

TWO_PI = 2.0 * np.pi


# ------------------------------------------------------------------ small ops
def comm(a, b, sign=-1):
    """``a*b + sign*b*a``; sign=-1 is the commutator ``[a,b]``."""
    return np.asarray(a) @ np.asarray(b) + sign * np.asarray(b) @ np.asarray(a)


def delta_funct(x, eps0):
    """Lorentzian broadening ``eps/(x^2+eps^2)/pi`` (delta_funct.m).

    ``eps0`` may be a scalar or an array broadcastable against ``x`` (needed
    by the spectrum, which uses a per-band broadening).
    """
    x = np.asarray(x, float)
    eps = np.asarray(eps0, float)
    return eps / (x ** 2 + eps ** 2) / np.pi


def pv_inverse(x, eps0):
    """Principal value ``x/(x^2+eps^2)`` of 1/x (PV_inverse.m)."""
    x = np.asarray(x, float)
    eps = np.asarray(eps0, float)
    return x / (x ** 2 + eps ** 2)


def voigt(a, b):
    """Map a symmetric index pair (0..2) to Voigt index 1..6."""
    i, j = int(a) + 1, int(b) + 1
    return i if i == j else 9 - i - j


def inv_voigt(v):
    """Inverse Voigt map: Voigt index 1..6 -> (i,j) 0-based."""
    table = {1: (0, 0), 2: (1, 1), 3: (2, 2),
             4: (1, 2), 5: (0, 2), 6: (0, 1)}
    return table[int(v)]


# ------------------------------------------------------------- H(k) & derivatives
def _arrays(model):
    Rlist, HR, ndegen, d = _hr_arrays(model)
    Rlist = np.asarray(Rlist, float)
    HR = np.asarray(HR, complex)
    return Rlist, HR, ndegen, d


def build_hk(model, k, include_centres=False):
    """Return ``(H, dH, d2H)`` at fractional k.

    ``dH[i]`` is ``dH/dk_i`` in eV per fractional k, ``d2H[i,j]`` is the
    symmetric second derivative.  Both are **analytic** (no finite
    difference), which is what the response formulas need.

    Returns
    -------
    H : (nw,nw) complex
    dH : (3,nw,nw) complex
    d2H : (3,3,nw,nw) complex, symmetric in the first two axes
    """
    Rlist, HR, ndegen, d = _arrays(model)
    k = np.asarray(k, float).reshape(3)
    if include_centres:
        # MATLAB gauge: phase = exp(i (R.alatt + tau_j - tau_i).(k.blatt)).
        # blatt = 2 pi * inv(alatt).T ; k is fractional.
        lattice = np.asarray(model.lattice, float)
        blatt = TWO_PI * np.linalg.inv(lattice).T
        bk = k @ blatt
        phaseA = np.exp(1j * np.einsum("rnmc,c->rnm", d, bk))
        pref = phaseA if ndegen is None else phaseA / ndegen[:, None, None]
        disp = d                                     # (nr,nw,nw,3), Cartesian
        H = np.einsum("rnm,rnm->nm", pref, HR)
        dH = np.einsum("rnm,rnmc,rnm->cnm", pref, disp, HR) * 1j
        d2H = (-np.einsum("rnm,rnmc,rnmd,rnm->cdnm", pref, disp, disp, HR))
        return H, dH, d2H

    phase = np.exp(1j * TWO_PI * (Rlist @ k))
    pref = phase if ndegen is None else phase / np.asarray(ndegen, float)
    H = np.einsum("r,rij->ij", pref, HR)
    dH = np.array([np.einsum("r,rij->ij", pref * (1j * TWO_PI * Rlist[:, i]),
                             HR) for i in range(3)])
    d2H = np.zeros((3, 3) + HR.shape[1:], complex)
    for i in range(3):
        for j in range(i, 3):
            coef = -(TWO_PI ** 2) * Rlist[:, i] * Rlist[:, j]
            val = np.einsum("r,rij->ij", pref * coef, HR)
            d2H[i, j] = val
            d2H[j, i] = val
    return H, dH, d2H


def calc_vmn(wavefunct, dH):
    """Velocity matrix elements (nw,nw,3) -- calc_vmn.m."""
    w = np.asarray(wavefunct, complex)
    return np.stack([w.conj().T @ np.asarray(dH[i], complex) @ w
                     for i in range(3)], axis=-1)


def calc_rmn_omn(v, energy, eta):
    """Berry-connection matrix ``r`` and energy difference ``o``.

    ``o[i,j] = E_i - E_j`` (MATLAB: ``energy*ones - ones*energy'``) and
    ``r[i,j,c] = -i v[i,j,c] o[i,j] / (o^2 + eta^2)``; the diagonal is set
    to zero exactly (MATLAB's ``if i ~= j`` guard).
    """
    e = np.asarray(energy, float)
    o = np.subtract.outer(e, e)
    denom = o ** 2 + float(eta) ** 2
    r = -1j * np.asarray(v, complex) * (o / denom)[..., None]
    idx = np.arange(len(e))
    r[idx, idx, :] = 0.0
    return r, o


def calc_wmn(wavefunct, d2H):
    """Second-derivative matrix elements (nw,nw,3,3) -- calc_wmn.m."""
    w = np.asarray(wavefunct, complex)
    out = np.zeros((w.shape[0], w.shape[0], 3, 3), complex)
    for i in range(3):
        for j in range(i, 3):
            a, b = inv_voigt(voigt(i, j))
            val = w.conj().T @ np.asarray(d2H[a, b], complex) @ w
            out[:, :, i, j] = val
            out[:, :, j, i] = val
    return out


def calc_rdk(v, o, w, p, eta, a, b, sd=None):
    """Covariant k-derivative of the position matrix -- calc_rdk.m.

    ``r_nm^{a;(b,sd)}`` using the sum-rule form; all indices 0-based.
    """
    nw = v.shape[0]
    p = np.asarray(p, complex)
    if sd is None:
        sd = np.eye(nw, dtype=complex)
    sd = np.asarray(sd, complex)
    va = np.asarray(v[:, :, a], complex)
    vb = np.asarray(v[:, :, b], complex)
    # MATLAB: (vb*sd + sd*vb)/2 * p  -- matrix product, NOT elementwise.
    vb = 0.5 * (vb @ sd + sd @ vb) @ p
    wab = np.asarray(w[:, :, a, b], complex)
    wab = 0.5 * (wab @ sd + sd @ wab) @ p
    da = np.diag(np.real(va))
    Da = np.subtract.outer(da, da)
    reg = o / (o ** 2 + float(eta) ** 2)
    return 1j * ((vb * Da) * reg
                 + (va @ (vb * reg) - (vb * reg) @ va)
                 - wab) * reg


def calc_Imn(r, v, o, w, p, eta, a, b, c, sd=None):
    """``r_mn^b * r_nm^{c;(a,sd)}`` -- calc_Imn.m (shift current)."""
    rb = np.asarray(r[:, :, b], complex)
    rc = calc_rdk(v, o, w, p, eta, c, a, sd)
    return rb.T * rc


# ------------------------------------------------------------------- bundle
@dataclass
class BandKinematics:
    """Everything the second-order response formulas need at one k point."""

    energy: np.ndarray          # (nw,)
    wavefunct: np.ndarray       # (nw,nw), columns = eigenvectors
    hamiltonian: np.ndarray     # (nw,nw)
    v: np.ndarray               # (nw,nw,3)
    w: np.ndarray               # (nw,nw,3,3)
    r: np.ndarray               # (nw,nw,3)
    o: np.ndarray               # (nw,nw), E_i - E_j
    f: np.ndarray               # (nw,nw), occupation difference f_i - f_j
    occupation: np.ndarray      # (nw,)
    position: np.ndarray        # (nw,nw,3), Wannier-centre position matrices
    eta: float

    @property
    def nw(self):
        return len(self.energy)


def band_kinematics(model, k, eta=0.02, ef=0.0, include_centres=False,
                    temperature=None, hk_builder=None):
    """Diagonalize H(k) and assemble the response matrix elements.

    ``temperature`` (Kelvin) replaces ``eta`` as the Fermi-Dirac smearing
    when given; otherwise the broadening ``eta`` doubles as the smearing, as
    in ``Wan2Optics.m``.

    ``hk_builder(k) -> (H, dH, d2H)`` overrides :func:`build_hk`; pass
    ``van_vleck.van_vleck_hamiltonian`` to compute the optical response of
    the light-dressed (Floquet effective) bands instead of the static ones.
    """
    if hk_builder is None:
        H, dH, d2H = build_hk(model, k, include_centres=include_centres)
    else:
        H, dH, d2H = hk_builder(k)
    H = 0.5 * (H + H.conj().T)
    energy, wavefunct = np.linalg.eigh(H)
    v = calc_vmn(wavefunct, dH)
    w = calc_wmn(wavefunct, d2H)
    r, o = calc_rmn_omn(v, energy, eta)
    smear = eta if temperature is None else 8.617333262e-5 * float(temperature)
    smear = max(float(smear), 1e-6)
    occ = 1.0 / (1.0 + np.exp(np.clip((energy - float(ef)) / smear, -700, 700)))
    f = np.subtract.outer(occ, occ)
    nw = len(energy)
    position = np.zeros((nw, nw, 3), complex)
    tau = getattr(model, "tau", None)
    if tau is not None:
        tau = np.asarray(tau, float)
        for c in range(3):
            if c < tau.shape[1]:
                z = tau[:, c] - tau[:, c].mean()
                position[:, :, c] = wavefunct.conj().T @ np.diag(z) @ wavefunct
    return BandKinematics(energy=energy, wavefunct=wavefunct,
                          hamiltonian=H, v=v, w=w, r=r, o=o, f=f,
                          occupation=occ, position=position, eta=float(eta))
