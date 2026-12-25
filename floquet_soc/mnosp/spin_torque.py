# -*- coding: utf-8 -*-
"""Optically induced spin torque (port of ``OptSpintork_inj.m``,
``OptSpintork_shift.m``, ``calc_torque_sp.m`` and ``calc_sp.m``).

The spin operator is built in the Wannier (orbital x spin) basis with
``s = sigma/2``.  For a non-spinor Wannier basis (odd ``num_wann``) the
routines return zero operators rather than silently guessing a spin structure
-- the full ``wannier90.spn`` matrix is required there.

All direction indices are 0-based.
"""
from __future__ import annotations

import numpy as np

from .kinematics import delta_funct

PAULI = [np.array([[0, 1], [1, 0]], complex),
         np.array([[0, -1j], [1j, 0]], complex),
         np.array([[1, 0], [0, -1]], complex)]


def spin_operator_matrices(nw, order="orbital_spin"):
    """Three spin matrices ``s_a = sigma_a / 2`` in the Wannier basis.

    ``order="orbital_spin"`` -> ``kron(I_norb, sigma_a/2)`` (Wannier90
    spinor convention, orbital index slowest); ``"spin_orbital"`` -> the
    reversed Kronecker order.  Returns zeros when ``nw`` is odd.
    """
    nw = int(nw)
    if nw % 2:
        return [np.zeros((nw, nw), complex) for _ in range(3)]
    norb = nw // 2
    A = np.eye(norb, dtype=complex)
    if order == "spin_orbital":
        return [np.kron(PAULI[a] / 2.0, A) for a in range(3)]
    return [np.kron(A, PAULI[a] / 2.0) for a in range(3)]


def calc_sp(wavefunct, direct=None, spin_ops=None):
    """Spin matrix in the band basis (calc_sp.m)."""
    w = np.asarray(wavefunct, complex)
    nw = w.shape[0]
    ops = spin_operator_matrices(nw) if spin_ops is None else spin_ops
    ops = np.asarray(ops, complex)
    if ops.ndim == 2:
        ops = ops[None, :, :]
    if direct is None:
        return np.stack([w.conj().T @ ops[a] @ w for a in range(ops.shape[0])])
    idx = int(direct) % ops.shape[0]
    return w.conj().T @ ops[idx] @ w


def calc_torque_sp(H, wavefunct, direct=None, spin_ops=None):
    """``T = [s, H] / (i hbar)`` in the band basis (calc_torque_sp.m)."""
    w = np.asarray(wavefunct, complex)
    nw = w.shape[0]
    ops = spin_operator_matrices(nw) if spin_ops is None else spin_ops
    ops = np.asarray(ops, complex)
    if ops.ndim == 2:
        ops = ops[None, :, :]
    H = np.asarray(H, complex)
    T = [w.conj().T @ (ops[a] @ H - H @ ops[a]) / 1j @ w
         for a in range(ops.shape[0])]
    if direct is None:
        return np.stack(T)
    return T[int(direct) % len(T)]


def _projectors(kin, projectors):
    nw = kin.nw
    if projectors is None:
        return [np.eye(nw, dtype=complex)]
    p = np.asarray(projectors, complex)
    if p.ndim == 2:
        p = p[:, :, None]
    return [p[:, :, i] for i in range(p.shape[2])]


def _direct(direct):
    d = np.atleast_2d(np.asarray(direct, int))
    if d.shape[1] < 3:
        raise ValueError("direct must have at least 3 columns (a,b,c)")
    return d


def _pair_factor(r, b, c, kind):
    rb, rc = r[:, :, b], r[:, :, c]
    if b == c:
        if kind == "inj":
            return np.real(rb * rc.T + rc * rb.T)
        return None
    if kind == "inj":
        return -np.imag(rb * rc.T - rc * rb.T)
    return None


def optical_spin_torque_inj(kin, hv, direct, projectors=None,
                            spin_ops=None, eta=None):
    """Injection-like optical spin torque (OptSpintork_inj.m)."""
    d = _direct(direct)
    hv = np.atleast_1d(np.asarray(hv, float))
    eta = kin.eta if eta is None else float(eta)
    projs = _projectors(kin, projectors)
    out = np.zeros((len(d), len(hv), len(projs)), complex)
    o, r, f = kin.o, kin.r, kin.f
    for idir, row in enumerate(d):
        a, b, c = int(row[0]), int(row[1]), int(row[2])
        torque = calc_torque_sp(kin.hamiltonian, kin.wavefunct, a, spin_ops)
        rb, rc = r[:, :, b], r[:, :, c]
        bc = (np.real(rb * rc.T + rc * rb.T) if b == c
              else -np.imag(rb * rc.T - rc * rb.T))
        for iwl, p in enumerate(projs):
            tp = 0.5 * (torque @ p + p @ torque)
            fac = f * np.real(np.subtract.outer(np.diag(tp), np.diag(tp)))
            for ih, omega in enumerate(hv):
                fac2 = bc * delta_funct(o - omega, eta)
                out[idir, ih, iwl] = -np.pi * np.trace(fac @ fac2) / 2.0
    return out


def optical_spin_torque_shift(kin, hv, direct, projectors=None,
                              spin_ops=None, eta=None):
    """Shift-like optical spin torque (OptSpintork_shift.m)."""
    d = _direct(direct)
    hv = np.atleast_1d(np.asarray(hv, float))
    eta = kin.eta if eta is None else float(eta)
    projs = _projectors(kin, projectors)
    out = np.zeros((len(d), len(hv), len(projs)), complex)
    o, r, f = kin.o, kin.r, kin.f
    for idir, row in enumerate(d):
        a, b, c = int(row[0]), int(row[1]), int(row[2])
        sa = calc_sp(kin.wavefunct, a, spin_ops)
        for iwl, p in enumerate(projs):
            rt_bc = _calc_rs(r, p, b, c, sa)
            rt_cb = _calc_rs(r, p, c, b, sa)
            facs1 = (-np.imag(rt_bc - rt_cb.T) if b == c
                     else np.real(rt_bc + rt_cb.T))
            for ih, omega in enumerate(hv):
                fac2 = delta_funct(o - omega, eta)
                out[idir, ih, iwl] = np.pi * np.trace((f * fac2) @ facs1) / 4.0
    return out


def _calc_rs(r, p, b, c, sa):
    """``r_mn^b * (i [r^c, s^a])_nm`` (local helpers in OptSpintork_shift.m)."""
    sa_p = 0.5 * (sa @ p + p @ sa)
    rc = r[:, :, c]
    dsdk = 1j * (rc @ sa_p - sa_p @ rc)
    return r[:, :, b].T * dsdk
