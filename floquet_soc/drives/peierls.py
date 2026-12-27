# -*- coding: utf-8 -*-
"""Periodic driving interfaces.

This module implements the general vector-potential interface and a Peierls
substitution driver; the Floquet solvers that consume ``H(k,t)`` live in
``floquet_soc.solvers``.

Vector potential (length gauge, spatial uniform)::

    A(t) = A1 cos(omega t) e1 + A2 cos(omega t + phi) e2

with amplitude related to the dimensionless drive strength by
``gamma = e A0 a_ref / hbar`` (a_ref = |a1|, the first lattice constant).
The electric field is ``E(t) = -dA/dt``.

Units and field-strength bookkeeping (single source of truth)
-------------------------------------------------------------
* ``W = hbar*omega`` in eV (``Drive.hw``); hbar = e = 1 internally.
* ``q0 = e A0 / hbar`` in 1/Angstrom (``Drive.q0``).  ``A0`` is the
  **single-axis** peak of the vector potential; for circular/elliptical
  polarization the second axis has amplitude ``ratio*A0`` (no extra sqrt(2)
  normalisation is applied for circular light).
* ``gamma = q0 * a_ref`` dimensionless (``Drive.gamma``).
* Peak electric field ``E_peak = hbar*omega*q0/e``; in V/nm
  ``E_peak[V/nm] = 10 * W[eV] * q0[1/Angstrom]`` (``Drive.e_peak``).
* An alternative phase parametrisation writes the Peierls phase as
  ``2*pi*eta*R_x`` with ``R_x`` an integer lattice vector along ``a1``.  With
  the convention ``exp(i q(t).d)`` and ``a_ref = |a1|`` that phase is
  ``q0*|a1|*cos(x)`` with ``q0*a_ref = 2*pi*eta``, i.e. the corresponding
  physical drive is ``gamma = 2*pi*eta`` (see :func:`gamma_from_phase_eta`),
  NOT ``gamma = eta`` (a factor of 2*pi).
"""
from __future__ import annotations

from collections import OrderedDict
import warnings

import numpy as np
from scipy.special import jv

EV = 1.0          # energies and hbar*omega are in eV
HBAR = 1.0        # hbar = 1 in eV units (omega is an angular frequency in eV)


def gamma_from_phase_eta(eta: float) -> float:
    """Dimensionless drive ``gamma`` matching the phase ``2*pi*eta*R_x``.

    A phase ``alpha = 2*pi*eta*R[:, 0]`` inside ``exp(i alpha cos x)`` equals
    ``exp(i q0 d_x cos x)`` with ``q0 = 2*pi*eta/a`` and ``a_ref = a``, i.e.
    ``gamma = 2*pi*eta``.  Use this conversion when mapping an ``eta``
    parameter to :class:`Drive`.
    """
    return float(2.0 * np.pi * eta)


class DriveConfigError(RuntimeError):
    pass


class TruncationWarning(UserWarning):
    """Raised when the Bessel series for the Peierls phase is cut too short."""


def _finite(value, name: str) -> float:
    """Float conversion with a DriveConfigError on NaN/inf/bad types."""
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise DriveConfigError(f"{name} must be a real number, got "
                               f"{value!r}") from exc
    if not np.isfinite(out):
        raise DriveConfigError(f"{name} must be finite, got {value!r}")
    return out


# De-duplication: a k-scan calls this once per k point, and the warning text
# embeds the offending value; warn only when a new (larger) g_max is reached.
_warned_gmax = 0.0


class Drive:
    """Configurable monochromatic drive.

    Parameters
    ----------
    hw : float
        Photon energy hbar*omega in eV.
    gamma : float
        Dimensionless drive amplitude gamma = e A0 a_ref / hbar.
    a_ref : float
        Reference length (Angstrom), normally |a1| of the lattice.
    polarization : {"linear", "circular", "elliptical"}
    e1, e2 : array-like
        Unit vectors spanning the polarization plane (Cartesian, i.e. as the
        Cartesian displacement vectors d_ij).  Defaults: x and y.
    phi : float
        Phase difference between the two components (radians).
    ellipticity : float
        A2/A1 ratio (0 = linear, 1 = circular with phi=+-pi/2).
    sign : +1 or -1
        Handedness for circular drive (Phi = sign*pi/2).
    """

    def __init__(self, hw: float, gamma: float, a_ref: float = 1.0,
                 polarization: str = "circular", e1=(1.0, 0.0, 0.0),
                 e2=(0.0, 1.0, 0.0), phi: float = 0.5 * np.pi,
                 ellipticity: float | None = None, sign: int = +1,
                 amplitude: float | None = None):
        hw = _finite(hw, "drive.hw")
        if hw <= 0:
            raise DriveConfigError("photon energy hbar*omega must be positive")
        gamma = _finite(gamma, "drive.gamma")
        if gamma < 0:
            raise DriveConfigError(
                f"drive.gamma must be non-negative, got {gamma}")
        a_ref = _finite(a_ref, "drive.a_ref")
        if a_ref <= 0:
            raise DriveConfigError(
                f"drive.a_ref must be positive, got {a_ref}")
        self.hw = hw
        self.omega = self.hw / HBAR
        self.a_ref = a_ref
        # Single source of truth: gamma = e A0 a_ref / hbar (e = hbar = 1).
        # q0 = |A0| and e_peak = 10 hw q0 are derived properties, never
        # independent inputs.  Passing both gamma and amplitude is allowed
        # only when they agree; otherwise the config is ambiguous and rejected
        # instead of silently letting q0 and gamma disagree.
        if amplitude is not None:
            amp = _finite(amplitude, "drive.amplitude")
            if amp < 0:
                raise DriveConfigError(
                    f"drive.amplitude (= e A0/hbar) must be non-negative, "
                    f"got {amp}")
            implied_gamma = amp * self.a_ref
            if gamma != 0.0 and not np.isclose(gamma, implied_gamma,
                                               rtol=1e-9, atol=1e-12):
                raise DriveConfigError(
                    f"drive.gamma={gamma} and drive.amplitude={amp} "
                    f"(q0) are inconsistent: gamma = amplitude*a_ref = "
                    f"{implied_gamma}; give only one of them")
            self.A0 = amp
            self.gamma = implied_gamma
        else:
            self.A0 = gamma / self.a_ref
            self.gamma = gamma
        e1 = np.asarray(e1, float).reshape(-1)
        e2 = np.asarray(e2, float).reshape(-1)
        if e1.shape != (3,) or e2.shape != (3,):
            raise DriveConfigError("drive.e1 and drive.e2 must be 3-vectors")
        if not (np.all(np.isfinite(e1)) and np.all(np.isfinite(e2))):
            raise DriveConfigError("drive.e1/e2 must be finite")
        if np.linalg.norm(e1) < 1e-12:
            raise DriveConfigError("drive.e1 must be nonzero")
        self.e1 = e1 / np.linalg.norm(e1)
        e2p = e2 - np.dot(e2, self.e1) * self.e1
        if np.linalg.norm(e2p) < 1e-12:
            raise DriveConfigError("e1 and e2 are parallel")
        self.e2 = e2p / np.linalg.norm(e2p)
        if not isinstance(polarization, str):
            raise DriveConfigError(
                f"polarization must be a string, got {polarization!r}")
        pol = polarization.lower()
        try:
            sign = int(sign)
        except (TypeError, ValueError) as exc:
            raise DriveConfigError(
                f"drive.sign must be +1 or -1, got {sign!r}") from exc
        if pol == "linear":
            ratio, phi = 0.0, 0.0
        elif pol == "circular":
            if sign not in (-1, 1):
                raise DriveConfigError(
                    f"circular drive sign must be +1 or -1, got {sign!r}")
            ratio, phi = 1.0, sign * 0.5 * np.pi
        elif pol == "elliptical":
            if ellipticity is None:
                ratio = 1.0
            else:
                ratio = _finite(ellipticity, "drive.ellipticity")
                if ratio < 0:
                    raise DriveConfigError(
                        f"ellipticity must be non-negative, got {ratio}")
            phi = _finite(phi, "drive.phi")
        else:
            raise DriveConfigError(
                f"unknown polarization {polarization!r} (linear/circular/"
                f"elliptical)")
        self.polarization = pol
        self.ratio = float(ratio)
        self.phi = float(phi)
        self.sign = sign

    @property
    def period(self) -> float:
        return 2 * np.pi / self.omega

    @property
    def q0(self) -> float:
        """Field momentum amplitude ``e*A0/hbar`` in 1/Angstrom (single axis)."""
        return abs(self.A0)

    @property
    def e_peak(self) -> float:
        """Peak electric field ``E0 = hbar*omega*q0/e`` in V/nm.

        ``E_peak[V/nm] = 10 * hw[eV] * q0[1/Angstrom]``.  This is the single
        axis peak; circular light has the same peak on both axes (no sqrt 2).
        """
        return 10.0 * self.hw * self.q0

    def A(self, t):
        t = np.asarray(t, float)
        c1 = np.cos(self.omega * t)
        c2 = np.cos(self.omega * t + self.phi)
        shape = t.shape + (3,)
        return (self.A0 * (self.ratio * c2[..., None] * self.e2[None, :]
                           + c1[..., None] * self.e1[None, :])).reshape(shape)

    def E_field(self, t):
        """E(t) = -dA/dt (eV/Angstrom if A in 1/Angstrom)."""
        A = self.A(t)
        return -np.gradient(A, t, axis=0) if np.ndim(t) else np.zeros(3)

    def as_dict(self):
        return dict(hw=self.hw, omega=self.omega, gamma=self.gamma,
                    A0=self.A0, q0=self.q0, e_peak=self.e_peak,
                    a_ref=self.a_ref, polarization=self.polarization,
                    ratio=self.ratio, phi=self.phi, sign=self.sign,
                    e1=self.e1.tolist(), e2=self.e2.tolist(),
                    period=self.period)

    @classmethod
    def from_config(cls, drv: dict, a_ref: float = 1.0):
        return cls(hw=drv["hw"], gamma=drv.get("gamma", 0.0), a_ref=a_ref,
                   polarization=drv.get("polarization", "circular"),
                   e1=drv.get("e1", (1, 0, 0)),
                   e2=drv.get("e2", (0, 1, 0)),
                   phi=drv.get("phi", 0.5 * np.pi),
                   ellipticity=drv.get("ellipticity"),
                   sign=drv.get("sign", +1),
                   amplitude=drv.get("amplitude"))


def resolve_a_ref(drv, model=None):
    """Reference length for ``gamma = q0 * a_ref``.

    An explicit user ``drive.a_ref`` always takes priority; otherwise the
    lattice reference length ``model.a_ref`` (``|a1|``) is used.  Both the
    single-point and the parameter-scan code paths call this helper so the
    same ``(gamma, a_ref)`` pair always yields the same ``kA = gamma/a_ref``.
    """
    if isinstance(drv, dict):
        user_ref = drv.get("a_ref")
        if user_ref is not None:
            return float(user_ref)
    lattice_ref = getattr(model, "a_ref", None)
    if lattice_ref is not None:
        return float(lattice_ref)
    return 1.0


def drive_from_cfg(cfg, model=None):
    """Build a :class:`Drive` from ``cfg['drive']``.

    ``a_ref`` comes from the user's ``drive.a_ref`` when given, otherwise
    from the lattice reference length; see :func:`resolve_a_ref`.  Kept in
    the drive layer (not ``cli``) so ``workflows`` / ``benchmarks`` do not
    have to import the command-line module.
    """
    drv = dict(cfg.get("drive") or {})
    if not drv:
        raise ValueError("config has no 'drive' block")
    return Drive.from_config(drv, a_ref=resolve_a_ref(drv, model))


# ------------------------------------------------------------------ Peierls
def _hr_arrays(model):
    """Real-space arrays consistent with the interpolation convention.

    With Wannier90 use_ws_distance (and write_ndegen_applied absent) the
    model exposes the expanded R list / weights in ``Rlist_full`` /
    ``HR_full``; the Peierls phase then uses the same shortest Bravais
    vectors as H(k).  Otherwise the folded convention is used.
    """
    if getattr(model, "HR_full", None) is not None:
        return (np.asarray(model.Rlist_full, int),
                np.asarray(model.HR_full, complex), None,
                model.displacement_tensor())
    return (np.asarray(model.Rlist, int), np.asarray(model.HR, complex),
            np.asarray(model.ndegen, int), model.displacement_tensor())


def peierls_Hk(model, k_frac, A_vec) -> np.ndarray:
    """H(k,t) = sum_R H(R)/ndegen * exp(i[k.R + A.d(R)]) (Wannier model).

    ``A_vec`` is the vector potential in 1/Angstrom (Peierls phase A.d_ij).
    For A=0 this reduces exactly to model.Hk(k).  With Wannier90
    use_ws_distance the expanded R list of ``wannier90_wsvec.dat`` is used
    (same as ``model.Hk``), so the drive sees the same hopping vectors.
    """
    k = np.asarray(k_frac, float).reshape(3)
    A = np.asarray(A_vec, float).reshape(3)
    Rlist, HR, ndegen, d = _hr_arrays(model)
    phase_R = np.exp(2j * np.pi * (Rlist @ k))
    phase_A = np.exp(1j * np.einsum("rnmc,c->rnm", d, A))
    pref = phase_R if ndegen is None else phase_R / ndegen
    return np.einsum("r,rnm,rnm->nm", pref, phase_A, HR)


# ------------------------------------------------------------------ dispatch
def hkt(model, drive, k, t):
    """Time-dependent Hamiltonian H(k,t) for the generic Floquet solvers.

    * Wannier model: Peierls two-centre substitution (exact same H(k,t) as the
      validated the reference spinor model engine);
    * analytic continuum models: minimal coupling H0(k + A(t)) in the same
      length gauge (k and A both in 1/Angstrom).  For lattice models always
      use the Wannier branch.
    """
    A = np.asarray(drive.A(np.array([float(t)]))).reshape(3)
    if hasattr(model, "HR"):
        return peierls_Hk(model, k, A)
    return model.Hk(np.asarray(k, float).reshape(3) + A)


# ------------------------------------------------------------------ Bessel form
def _bessel_tail_weight(g, pmax):
    """Discarded Bessel weight ``sum_{|p|>pmax} J_p(g)^2`` by Parseval.

    ``sum_{p=-N}^{N} J_p(g)^2 = J_0(g)^2 + 2 sum_{n=1}^{N} J_n(g)^2`` and the
    full sum over all integers equals 1, so the tail is
    ``max(0, 1 - J_0^2 - 2 sum_{n=1}^{pmax} J_n^2)``.  Vectorised over g.
    """
    g = np.asarray(g, float)
    used = jv(0, g) ** 2
    for n in range(1, int(pmax) + 1):
        used = used + 2.0 * jv(n, g) ** 2
    return np.maximum(0.0, 1.0 - used)


_HR_COMPONENT_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_HR_COMPONENT_CACHE_MAX = 2


def _model_state_token(model):
    """Cheap cache-invalidation token for the model's real-space arrays.

    ``WannierModel`` increments ``_cache_version`` whenever an array is
    replaced and keeps its arrays read-only, so this is O(1) per k point
    (never a full SHA-256 over HR).  Duck-typed models without a version
    fall back to object/shape/data-pointer identities, which still catch
    attribute replacement.
    """
    version = getattr(model, "_cache_version", None)
    if version is not None:
        return ("v", int(version))
    parts = []
    for name in ("HR", "HR_full", "Rlist", "Rlist_full", "ndegen",
                 "tau", "lattice"):
        arr = getattr(model, name, None)
        if arr is None:
            parts.append(None)
        else:
            a = np.asarray(arr)
            parts.append((id(a), a.shape, a.dtype.str, int(a.ctypes.data)))
    return tuple(parts)


def _hr_component_key(model, drive, pmax):
    return (id(model), _model_state_token(model),
            round(float(drive.hw), 12),
            round(float(drive.gamma), 12), round(float(drive.A0), 12),
            round(float(drive.ratio), 10), round(float(drive.phi), 10),
            int(drive.sign),
            tuple(np.round(np.asarray(drive.e1, float), 12).tolist()),
            tuple(np.round(np.asarray(drive.e2, float), 12).tolist()),
            int(pmax))


def _same_drive(a, b):
    return a == b


def peierls_hr_components(model, drive, pmax=5):
    """Cached wrapper around :func:`_peierls_hr_components_raw`.

    ``H_p(R)`` depends only on (model, drive, pmax), not on k.  The photon
    Fourier components are expensive for large Wannier models (Bessel ladder
    over every hopping), so the last two result sets are kept in memory and
    reused by every k point of a scan, by the time-evolution solver and by
    the exact cross-checks.  Callers must treat the returned arrays as
    read-only.  The key carries the model state version, so an array
    replacement invalidates the cache without re-hashing the whole model at
    every k point.  Use :func:`clear_hr_component_cache` to free memory.
    """
    pmax = int(pmax)
    key = _hr_component_key(model, drive, pmax)
    dkey = drive.as_dict()
    hit = _HR_COMPONENT_CACHE.get(key)
    if hit is not None and hit[0] is model and _same_drive(hit[1], dkey):
        _HR_COMPONENT_CACHE.move_to_end(key)
        out = dict(hit[2])
        out["cached"] = True
        return out
    res = _peierls_hr_components_raw(model, drive, pmax=pmax)
    _HR_COMPONENT_CACHE[key] = (model, dkey, res)
    _HR_COMPONENT_CACHE.move_to_end(key)
    while len(_HR_COMPONENT_CACHE) > _HR_COMPONENT_CACHE_MAX:
        _HR_COMPONENT_CACHE.popitem(last=False)
    out = dict(res)
    out["cached"] = False
    return out


def clear_hr_component_cache():
    """Drop cached real-space photon components (frees their memory)."""
    _HR_COMPONENT_CACHE.clear()


def _peierls_hr_components_raw(model, drive, pmax=5):
    """Photon-resolved **real-space** Hamiltonian ``H_p(R)``.

    With ``A(t) = cos(wt) P + sin(wt) Q`` and ``A(t).d = g cos(wt - theta)``,

        exp(i A(t).d) = sum_p i^p J_p(g) exp(-i p theta) exp(i p w t)

    so each hopping ``H(R)`` acquires a photon ladder

        H_p(R) = H(R) i^p J_p(g_R) exp(-i p theta_R),

    and the k-space components are ``H_p(k) = sum_R H_p(R) e^{ikR}/ndegen``.
    This is the object a downstream code needs: writing ``H_p(R)`` in
    Wannier90 ``_hr.dat`` format gives an exact light-dressed real-space
    Hamiltonian (photon layers) without any in-memory Floquet diagonalization.

    Returns dict with ``Rlist``, ``ndegen`` (None for the already-expanded
    wsvec representation), ``Hp_R`` {p: (nrpts,nw,nw)}, ``gmax`` and
    ``truncation_residual``.
    """
    pmax = int(pmax)
    if pmax < 0:
        raise DriveConfigError(f"pmax must be non-negative, got {pmax}")
    Rlist, HR, ndegen, d = _hr_arrays(model)
    A0, ratio, phi = drive.A0, drive.ratio, drive.phi
    P = A0 * (drive.e1 + ratio * np.cos(phi) * drive.e2)
    Q = -A0 * ratio * np.sin(phi) * drive.e2
    dd = np.einsum("rnmc,c->rnm", d, P)
    bb = np.einsum("rnmc,c->rnm", d, Q)
    g = np.hypot(dd, bb)
    theta = np.arctan2(bb, dd)
    # Truncation guard: exp(i A.d) = sum_p i^p J_p(g) e^{i p omega t}, cut at
    # |p|=pmax.  A Hermiticity check is blind to this (H(t) stays Hermitian),
    # so measure the discarded Bessel weight with Parseval's identity:
    #   sum_{p=-inf}^{inf} J_p(g)^2 = 1
    #   => discarded weight = 1 - J_0(g)^2 - 2 sum_{p=1..pmax} J_p(g)^2.
    # The RMS amplitude error of the phase is sqrt(discarded weight).  This
    # replaces an arbitrary fixed 8-order probe by the exact tail norm.
    gmax = float(np.max(np.abs(g))) if g.size else 0.0
    tail_rms = 0.0
    tail_rms_actual = 0.0
    tail_weight = 0.0
    tail_weight_actual = 0.0
    if gmax > 1e-12:
        tail_weight = _bessel_tail_weight(np.array([gmax]), pmax)[0]
        tail_rms = float(np.sqrt(tail_weight))
        # Tail on the *actual* bonds (only entries with nonzero H(R)):
        # |J_p(g)| is not monotonic in g, so probing gmax alone can miss a
        # larger tail at an intermediate bond length.
        hr_mag = np.abs(np.asarray(HR))
        g_act = np.abs(g)[hr_mag > 1e-12]
        if g_act.size:
            gu = np.unique(np.round(g_act, 12))
            weights = _bessel_tail_weight(gu, pmax)
            tail_weight_actual = float(np.max(weights))
            tail_rms_actual = float(np.sqrt(max(tail_weight_actual, 0.0)))
        global _warned_gmax
        if max(tail_rms, tail_rms_actual) > 1e-3 and abs(gmax - _warned_gmax) > 1e-9:
            _warned_gmax = gmax
            warnings.warn(
                f"Peierls Bessel truncation at pmax={pmax} discards an RMS "
                f"phase weight of {max(tail_rms, tail_rms_actual):.3e} "
                f"(g_max={gmax:.3f}, Parseval tail): the driven H(k,t) is "
                f"unreliable. Raise the photon order (m_sp / pmax) or lower "
                f"the drive strength.",
                TruncationWarning)
    Hp_R = {}
    ep = {}
    cur = np.ones(g.shape, dtype=complex)
    ep[0] = cur
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.exp(-1j * theta)
        for p in range(1, pmax + 1):
            cur = cur * e
            ep[p] = cur
        if pmax >= 0:
            # One vectorised scipy call for the whole order ladder.  A
            # forward recurrence J_{n+1} = 2n/g J_n - J_{n-1} is NOT stable
            # for n > g (J_n is the minimal solution), so it is never used.
            shape = (pmax + 1,) + (1,) * g.ndim
            orders = np.arange(pmax + 1, dtype=float).reshape(shape)
            J = jv(orders, g[None, ...])          # (pmax+1, *g.shape)
        for p in range(-pmax, pmax + 1):
            n = abs(p)
            Jp = J[n] if p >= 0 else ((-1.0) ** n) * J[n]
            phase = (1j ** p) * (ep[n] if p >= 0 else np.conj(ep[n]))
            Hp_R[p] = np.asarray(HR) * (phase * Jp)
    return dict(Rlist=np.asarray(Rlist, int), ndegen=ndegen, Hp_R=Hp_R,
                gmax=gmax, truncation_residual=float(tail_rms),
                truncation_residual_actual=float(tail_rms_actual),
                truncation_tail_weight=float(tail_weight),
                truncation_tail_weight_actual=float(tail_weight_actual),
                pmax=pmax)


def peierls_fourier_components(model, drive, k, pmax=5):
    """Fourier components H_p(k) of the Peierls H(k,t).

    A(t) = cos(omega t) P + sin(omega t) Q  with
        P = A0 (e1 + ratio cos(phi) e2),   Q = -A0 ratio sin(phi) e2,
    so A(t).d = g cos(omega t - theta) with g=hypot(P.d, Q.d),
    theta=atan2(Q.d, P.d), and

        exp(i A(t).d) = sum_p i^p J_p(g) exp(-i p theta) exp(i p omega t).

    Returns dict p -> H_p (nw,nw), p = -pmax..pmax.
    """
    hr = peierls_hr_components(model, drive, pmax=pmax)
    phase_R = np.exp(2j * np.pi * (hr["Rlist"] @ np.asarray(k, float)))
    if hr["ndegen"] is not None:
        phase_R = phase_R / hr["ndegen"]
    return {p: np.einsum("r,rij->ij", phase_R, H)
            for p, H in hr["Hp_R"].items()}


def peierls_sample(model, drive, k, t, Hp=None, pmax=3):
    """Fast H(k,t) from Bessel Fourier components."""
    if Hp is None:
        Hp = peierls_fourier_components(model, drive, k, pmax=pmax)
    H = np.zeros((model.nw, model.nw), dtype=complex)
    for p, H_p in Hp.items():
        H += H_p * np.exp(1j * p * drive.omega * t)
    return H
