# -*- coding: utf-8 -*-
"""Second-order optical responses (the "read-out" half of the papers).

Ports ``MatFuncts/ShiftCurrent.m``, ``InjectCurrent.m``,
``calc_nle_shift.m``, ``calc_nle_inj.m``, ``SHG_tensor.m`` and
``bpv_vgauge_voltage.m`` from Jian Zhou's mNOSP_NLOSimulPack.

All functions take a :class:`~floquet_soc.mnosp.kinematics.BandKinematics`
object (the per-k matrix elements) plus:

* ``hv``     -- photon energies (eV), 1-D array;
* ``direct`` -- (ndir, 3) or (ndir, 4) integer index array, **0-based**
  ``(a, b, c[, d])``: ``a`` = current/torque direction, ``b``/``c`` = the two
  light polarizations, optional ``d`` = spin/orbital direction.  ``b == c``
  is linear polarization (LPL), ``b != c`` is circular (CPL);
* ``eta``    -- broadening (eV), taken from ``kin.eta``;
* ``projectors`` -- optional (nw,nw,nlayer) layer/spin projectors (``p``).

Return shapes are ``(ndir, nhv, nwl)``; ``nwl=1`` when no projectors are
given (the unprojected response).  Units follow the MATLAB code (arbitrary
prefactor; multiply by ``pi*e^3/hbar`` etc. for SI, cf. ``MatFuncts/main.m``).
"""
from __future__ import annotations

import numpy as np

from .kinematics import calc_Imn, calc_rdk, delta_funct, pv_inverse
from .spin_torque import spin_operator_matrices


def _direct(direct):
    d = np.atleast_2d(np.asarray(direct, int))
    if d.shape[1] not in (3, 4):
        raise ValueError("direct must have 3 (a,b,c) or 4 (a,b,c,d) columns")
    return d


def _projectors(kin, projectors):
    nw = kin.nw
    if projectors is None:
        return [np.eye(nw, dtype=complex)], 1
    p = np.asarray(projectors, complex)
    if p.ndim == 2:
        p = p[:, :, None]
    if p.shape[:2] != (nw, nw):
        raise ValueError("projectors must have shape (nw,nw,nlayer)")
    return [p[:, :, i] for i in range(p.shape[2])], p.shape[2]


def _band_operator(kin, ops, index, identity_if_missing=False):
    """Transform a Wannier-basis operator into the band basis.

    The MATLAB ``calc_orb`` needs an orbital-sequence table; when it is not
    supplied we fall back to the identity (charge channel) rather than
    silently reusing a spin Pauli matrix.
    """
    nw = kin.nw
    if ops is None:
        if identity_if_missing:
            return np.eye(nw, dtype=complex)
        ops = spin_operator_matrices(nw)
    arr = np.asarray(ops, complex)
    op = arr if arr.ndim == 2 else arr[index % len(arr)]
    return kin.wavefunct.conj().T @ op @ kin.wavefunct


def _outer_diff(diag):
    return np.subtract.outer(diag, diag)


# ---------------------------------------------------------------- shift current
def shift_current(kin, hv, direct, projectors=None, spin_ops=None,
                  orbital_ops=None, eta=None):
    """Normal (LPL) and magnetic (CPL) shift current (ShiftCurrent.m).

    Returns ``(ndir, nhv, nwl)`` complex array (the spin-projected charge
    response; pass ``orbital_ops`` to obtain the orbital channel instead).
    """
    d = _direct(direct)
    hv = np.atleast_1d(np.asarray(hv, float))
    eta = kin.eta if eta is None else float(eta)
    projs, nwl = _projectors(kin, projectors)
    out = np.zeros((len(d), len(hv), nwl), complex)
    o, v, w, r, f = kin.o, kin.v, kin.w, kin.r, kin.f
    for idir, row in enumerate(d):
        a, b, c = int(row[0]), int(row[1]), int(row[2])
        sd = _band_operator(kin, spin_ops, int(row[3]) - 1 if len(row) > 3 else 2)
        od = _band_operator(kin, orbital_ops,
                            int(row[3]) - 1 if len(row) > 3 else 0,
                            identity_if_missing=True)
        for iwl, p in enumerate(projs):
            Iabc = calc_Imn(r, v, o, w, p, eta, a, b, c, sd)
            Iacb = calc_Imn(r, v, o, w, p, eta, a, c, b, sd)
            Oabc = calc_Imn(r, v, o, w, p, eta, a, b, c, od)
            Oacb = calc_Imn(r, v, o, w, p, eta, a, c, b, od)
            if b == c:
                facs = np.imag(Iabc + Iacb)
                faco = np.imag(Oabc + Oacb)
            else:
                facs = np.real(Iabc - Iacb)
                faco = np.real(Oabc - Oacb)
            for ih, omega in enumerate(hv):
                if b == c:
                    fac2 = delta_funct(o - omega, eta) + delta_funct(o + omega, eta)
                else:
                    fac2 = delta_funct(o - omega, eta) - delta_funct(o + omega, eta)
                out[idir, ih, iwl] = (np.trace((f * fac2) @ facs) / 4.0
                                      + 1j * np.trace((f * fac2) @ faco) / 4.0)
    return out


# ------------------------------------------------------------ injection current
def injection_current(kin, hv, direct, projectors=None, spin_ops=None,
                      orbital_ops=None, eta=None):
    """Injection current (InjectCurrent.m) -> ``dict(charge, spin)``."""
    d = _direct(direct)
    hv = np.atleast_1d(np.asarray(hv, float))
    eta = kin.eta if eta is None else float(eta)
    projs, nwl = _projectors(kin, projectors)
    shape = (len(d), len(hv), nwl)
    charge = np.zeros(shape, complex)
    spin = np.zeros(shape, complex)
    o, v, r, f = kin.o, kin.v, kin.r, kin.f
    for idir, row in enumerate(d):
        a, b, c = int(row[0]), int(row[1]), int(row[2])
        va = np.asarray(v[:, :, a], complex)
        ra = np.asarray(r[:, :, a], complex)
        sd = _band_operator(kin, spin_ops, int(row[3]) - 1 if len(row) > 3 else 2)
        od = _band_operator(kin, orbital_ops,
                            int(row[3]) - 1 if len(row) > 3 else 0,
                            identity_if_missing=True)
        jod = 0.5 * (od @ va + va @ od) \
            + 0.5j * (ra @ (o * od) + (o * od) @ ra)
        jsd = 0.5 * (sd @ va + va @ sd) \
            + 0.5j * (ra @ (o * sd) + (o * sd) @ ra)
        rb, rc = r[:, :, b], r[:, :, c]
        if b == c:
            bc = np.real(rb * rc.T + rc * rb.T)
        else:
            bc = np.imag(rb * rc.T - rc * rb.T)
        for iwl, p in enumerate(projs):
            jodp = jod @ p
            jsdp = jsd @ p
            facjo = f * np.real(_outer_diff(np.diag(jodp)))
            facjs = f * np.real(_outer_diff(np.diag(jsdp)))
            for ih, omega in enumerate(hv):
                fac2 = bc * delta_funct(o - omega, eta)
                charge[idir, ih, iwl] = -np.trace(fac2 @ facjo) / 2.0
                spin[idir, ih, iwl] = -np.trace(fac2 @ facjs) / 2.0
    return dict(charge=charge, spin=spin)


# --------------------------------------------------------------- SHG tensor
def shg_tensor(kin, hv, direct, eta=None):
    """i-type (T-even) and c-type (T-odd) SHG tensors (SHG_tensor.m)."""
    d = _direct(direct)
    hv = np.atleast_1d(np.asarray(hv, float))
    eta = kin.eta if eta is None else float(eta)
    o, v, w, r, f = kin.o, kin.v, kin.w, kin.r, kin.f
    nw = kin.nw
    p = np.eye(nw, dtype=complex)
    shg_i = np.zeros((len(hv), len(d)), complex)
    shg_c = np.zeros((len(hv), len(d)), complex)
    for idir, row in enumerate(d):
        a, b, c = int(row[0]), int(row[1]), int(row[2])
        ra, rb, rc = r[:, :, a], r[:, :, b], r[:, :, c]
        va_diff = np.subtract.outer(np.diag(np.real(v[:, :, a])),
                                    np.diag(np.real(v[:, :, a])))
        vb_diff = np.subtract.outer(np.diag(np.real(v[:, :, b])),
                                    np.diag(np.real(v[:, :, b])))
        vc_diff = np.subtract.outer(np.diag(np.real(v[:, :, c])),
                                    np.diag(np.real(v[:, :, c])))
        rakb = calc_rdk(v, o, w, p, eta, a, b)
        rakc = calc_rdk(v, o, w, p, eta, a, c)
        rbka = calc_rdk(v, o, w, p, eta, b, a)
        rbkc = calc_rdk(v, o, w, p, eta, b, c)
        rcka = calc_rdk(v, o, w, p, eta, c, a)
        rckb = calc_rdk(v, o, w, p, eta, c, b)
        # Pure interband part: the MATLAB triple loop over (m,n,l) is a
        # plain scalar sum, so it vectorises exactly into an (l,n,m) tensor.
        # For nw=26 this is ~17k elements instead of 17k Python iterations
        # per photon energy, i.e. ~100x faster on a real Wannier model.
        P = pv_inverse(o[:, :, None] - o.T[:, None, :], eta)   # (l,n,m)
        Q_base = (ra[None, :, :] * (rb.T[:, None, :] * rc[:, :, None]
                  + rc.T[:, None, :] * rb[:, :, None]) * P)
        mix1 = ra.T * (rbkc + rckb)
        mix2 = rakc.T * rb + rakb.T * rc
        mix3 = ra.T * (rb * vc_diff + rc * vb_diff)
        mix4 = rbka.T * rc + rcka.T * rb
        mix5 = va_diff * (rb.T * rc + rc.T * rb)
        pvo = pv_inverse(o, eta)
        pvo2 = pv_inverse(o ** 2, eta)
        for ih, hv0 in enumerate(hv):
            omega = hv0 + 1j * eta
            A_nm = 2 * f / (o.T - 2 * omega)          # (n,m)
            B_ln = f / (o - omega)                     # (l,n)
            C_lm = f.T / (o.T - omega)                 # (l,m)
            bracket = (A_nm[None, :, :] + B_ln[:, :, None]
                       + C_lm[:, None, :])
            shg_i[ih, idir] += np.sum(np.real(Q_base) * bracket)
            shg_c[ih, idir] += 1j * np.sum(np.imag(Q_base) * bracket)
            shg_i[ih, idir] -= 2 * np.trace(f * (
                np.imag(mix1) / (o - 2 * omega) * pvo
                - np.imag(mix2) / (o - omega) * pvo
                - np.imag(mix3) * pvo2 * (1 / (o - omega) - 4 / (o - 2 * omega))
                + np.imag(mix4) / (o - omega) / 2 * pvo))
            shg_c[ih, idir] += 1j * 2 * np.trace(f * (
                np.real(mix1) / (o - 2 * omega) * pvo
                + np.real(mix2) / (o - omega) * pvo
                + np.real(mix3) * pvo2 * (1 / (o - omega) - 4 / (o - 2 * omega))
                - np.real(mix4) / (o - omega) / 2 * pvo
                + np.real(mix5) / (o - omega) / 4 * pvo2))
    return dict(i=shg_i, c=shg_c)


# ------------------------------------------------------------- BPV voltage gauge
def bpv_voltage(kin, hv, direct, spin_ops=None, orbital_ops=None, eta=None):
    """Non-periodic (velocity-gauge) BPV response (bpv_vgauge_voltage.m)."""
    d = _direct(direct)
    hv = np.atleast_1d(np.asarray(hv, float))
    eta = kin.eta if eta is None else float(eta)
    o, v, f = kin.o, kin.v, kin.f
    charge = np.zeros((len(d), len(hv)), complex)
    spin = np.zeros((len(d), len(hv)), complex)
    for idir, row in enumerate(d):
        a, b, c = int(row[0]), int(row[1]), int(row[2])
        va = -kin.position[:, :, a % 3]
        od = _band_operator(kin, orbital_ops,
                            int(row[3]) - 1 if len(row) > 3 else 0,
                            identity_if_missing=True)
        sd = _band_operator(kin, spin_ops,
                            int(row[3]) - 1 if len(row) > 3 else 2)
        jod = 0.5 * (od @ va + va @ od)
        jsd = 0.5 * (sd @ va + va @ sd)
        facC = v[:, :, c]
        facBo = jod / (o + 1j * eta)
        facBs = jsd / (o + 1j * eta)
        BCCBo = facBo @ facC - facC @ facBo
        BCCBs = facBs @ facC - facC @ facBs
        for ih, omega in enumerate(hv):
            facA = f * v[:, :, b] / (-o - omega + 1j * eta)
            charge[idir, ih] = np.trace(facA @ BCCBo)
            spin[idir, ih] = np.trace(facA @ BCCBs)
        if b == c:
            charge[idir] = np.real(charge[idir])
            spin[idir] = np.real(spin[idir])
        else:
            charge[idir] = 1j * np.imag(charge[idir])
            spin[idir] = 1j * np.imag(spin[idir])
    return dict(charge=charge, spin=spin)
