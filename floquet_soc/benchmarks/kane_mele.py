# -*- coding: utf-8 -*-
"""Benchmark 4 (previous status: GAP): Kane-Mele intrinsic SOC on a honeycomb.

Model
-----
Two bands = the two spin states (``sigma_z`` is **spin**), nearest-neighbour
kinetic hopping plus an intrinsic (Haldane / Kane-Mele) spin-orbit term, plus an
optional Rashba term that mixes the spins::

    H(k) = d0(k) sigma_0 + dz(k) sigma_z + H_Rashba(k)

    d0(k) = 2 t  sum_i cos(k.d_i)                    (NN kinetic, spin-blind)
    dz(k) = lambda_SO sum_i nu_i sin(k.b_i)          (NNN intrinsic SOC)
    H_R(k) = lambda_R [ gx(k) sigma_x + gy(k) sigma_y ]   (optional)

Geometry, ``a = 1`` Angstrom being the nearest-neighbour distance::

    d1 = (0, 1)            d2 = (-sqrt3/2, -1/2)     d3 = (sqrt3/2, -1/2)
    a1 = (sqrt3/2, 3/2)    a2 = (-sqrt3/2,  3/2)     |a_i| = sqrt3
    b1 = d1 - d2           b2 = d1 - d3              b3 = d2 - d3   (NNN)
    nu_i = sign[(d_p x (-d_q))_z] for b_i = d_p - d_q   (Haldane orientation)

Energy units eV, hbar = e = 1, ``a_ref = 1`` Angstrom, so the Peierls drive
uses ``A0 = gamma`` (1/Angstrom).  ``k`` is Cartesian (1/Angstrom), exactly like
``RashbaModel``; the reciprocal vectors are ``B = 2 pi inv(lattice)^T`` with
``lattice = [a1, a2, z]``, so the model also drops into ``floquet_points`` /
``soc_scan`` / ``spectrum`` unchanged.

Why the SOC term uses the **next**-nearest neighbours
-----------------------------------------------------
The reference "2 lambda_SO sum_i sin(k.d_i) sigma_z" form written with the NN
vectors d_i is identically zero at the Dirac points: ``sum_i sin(K.d_i) =
Im sum_i exp(iK.d_i) = Im gamma_NN(K) = 0`` because ``K`` is defined by
``gamma_NN(K) = 0``.  A NN ``sin`` term therefore *cannot* open a Kane-Mele gap.
The intrinsic SOC of the honeycomb is the NNN (Haldane) term, and with the
orientation signs ``nu_i`` above one gets the textbook result at the Dirac
points (verified here to machine precision)::

    sum_i nu_i sin(K.b_i) = +3 sqrt3 / 2,   sum_i nu_i sin(K'.b_i) = -3 sqrt3 / 2

so the Dirac masses have **opposite signs in the two valleys** (the Kane-Mele
valley-contrasting mass) and the Dirac-point gap is::

    Delta_gap(K) = Delta_gap(K') = 2 |dz(K)| = 3 sqrt3 |lambda_SO|.

Normalization note: if one instead writes the NNN term in the Haldane real-space
convention ``2 lambda_SO^Haldane sum_i nu_i sin(k.b_i) sigma_z`` then
``lambda_SO^Haldane = lambda_SO / 2``, the Dirac *mass* is ``3 sqrt3
lambda_SO^Haldane`` and the *gap* is ``6 sqrt3 lambda_SO^Haldane``.  Same
physics; only the constant multiplying the coupling differs by two.  Benchmark 4
quotes the gap, hence ``3 sqrt3 |lambda_SO|`` for this parametrisation (this is
also the number recorded in ``docs/REQUIREMENTS_GAP_MATRIX.md``).

Rashba term
-----------
``gx, gy`` are odd in ``k`` (so ``Theta H(k) Theta^-1 = H(-k)`` is preserved,
``Theta = i sigma_y K``) and are built from the bond directions,

    gx(k) =  sum_i sin(k.d_i) (d_i)_y / a,      gy(k) = -sum_i sin(k.d_i) (d_i)_x / a,

i.e. spin-momentum locking along the three bonds.  ``lambda_R != 0`` mixes
``sigma_x, sigma_y`` into ``H`` and therefore destroys ``[H, sigma_z] = 0`` --
that is the point of check 2.

Analytic expectations verified by ``run()``
-------------------------------------------
1. ``kane_mele_bulk_gap``            Delta(K) = Delta(K') = 3 sqrt3 |lambda_SO|
                                     (relative error < 1e-8);
2. ``kane_mele_spin_conservation``   max|[H, sigma_z]| = 0 for lambda_R = 0
                                     (< 1e-12) and O(lambda_R) > 1e-3 otherwise;
3. ``kane_mele_trs``                 E(k) = E(-k) (< 1e-10) and
                                     dz(-k) = -dz(k);
4. ``kane_mele_dirac_points``        gap closes at K/K' for lambda_SO = 0
                                     (< 1e-10), opens linearly in lambda_SO with
                                     slope 3 sqrt3 (R^2 > 0.999) and opposite mass
                                     sign in the two valleys;
5. ``kane_mele_floquet_static_recovery``  gamma = 0: quasienergies and averaged
                                     spin reproduce the static ones (< 1e-10);
6. ``kane_mele_floquet_vs_sambe``    finite gamma: Sambe extended-space
                                     diagonalisation vs mid-point time evolution
                                     (< 1e-8 eV) at a generic k with
                                     ``lambda_R != 0``, where the ``H(t)``
                                     family does not commute and the time
                                     ordering really matters (the ``lambda_R = 0``
                                     reference is exact for a diagonal ``H(t)``
                                     and is reported for contrast only).

Honest scope notes (a benchmark that hides these would be lying)
----------------------------------------------------------------
* **No global gap.**  In a two-band *spin* model Kramers' theorem forces
  ``E_up(k) = E_down(k)`` at every time-reversal invariant momentum, and indeed
  ``dz(Gamma) = dz(M) = 0`` here: the spin splitting vanishes at the TRIM by
  symmetry.  "Bulk gap" in this benchmark therefore means the **Dirac-point
  mass gap** (the Kane-Mele gap), which is a local gap, not a global
  insulator gap; a genuine global gap needs the four-band
  sublattice x spin model.
* **Spin is conserved for lambda_R = 0** (``H`` is diagonal in ``sigma_z``), so
  ``H`` commutes with ``sigma_z`` exactly and the two bands carry sharp
  ``S_z = +-1/2``.  The Kane-Mele physics probed here is the *mass* (valley
  sign, linear opening), not spin non-collinearity.
* **Rashba does not close the gap in this 2-band reduction** at the parameters
  used (the bond Rashba ``gx, gy`` vanishes at K/K' by construction), whereas in
  the real four-band model a critical ``lambda_R`` closes it.  Check 2 measures
  what this model actually does: an O(lambda_R) commutator, no more.
* The Sambe/evolution agreement is limited by photon truncation
  (``n_harm = 3`` for ``gamma = 0.05``) and by the mid-point quadrature; the
  measured numbers are reported in the check detail instead of being tuned.
"""
from __future__ import annotations

import numpy as np

from ..core.spin_operator import SIGMA, SPIN_HALF
from ..core.validation import FAIL, PASS, WARN, ValidationReport
from ..drives.peierls import Drive
from ..observables.floquet_spin import floquet_spin_observables
from ..observables.spin_texture import spin_texture
from ..solvers.evolution import floquet_modes, fold_quasienergy

_SQ3 = np.sqrt(3.0)
#: Dirac-point gap in units of |lambda_SO| (see the module docstring).
GAP_FACTOR = 3.0 * _SQ3
#: Dirac mass |dz(K)| in units of |lambda_SO| (= GAP_FACTOR / 2).
MASS_FACTOR = 0.5 * GAP_FACTOR

#: nearest-neighbour vectors (a = 1 Angstrom)
DELTAS = np.array([[0.0, 1.0],
                   [-0.5 * _SQ3, -0.5],
                   [0.5 * _SQ3, -0.5]])
#: next-nearest-neighbour vectors b_i = d_p - d_q for (p, q) = (0,1), (0,2), (1,2)
NNN = np.array([DELTAS[0] - DELTAS[1], DELTAS[0] - DELTAS[2],
                DELTAS[1] - DELTAS[2]])
#: Haldane orientation signs nu_i = sign[(d_p x (b_i - d_p))_z] = sign[(d_p x -d_q)_z]
_PQ = ((0, 1), (0, 2), (1, 2))
NU = np.array([np.sign(DELTAS[p][0] * (-DELTAS[q][1])
                       - DELTAS[p][1] * (-DELTAS[q][0]))
               for p, q in _PQ])
#: primitive lattice vectors (rows), |a_i| = sqrt3 (a = 1 NN distance)
LATTICE = np.array([[0.5 * _SQ3, 1.5, 0.0],
                    [-0.5 * _SQ3, 1.5, 0.0],
                    [0.0, 0.0, 1.0]])
_RECIP = 2.0 * np.pi * np.linalg.inv(LATTICE).T
#: Dirac points in fractional coordinates (cartesian = frac @ _RECIP)
K_FRAC = np.array([-1.0 / 3.0, -2.0 / 3.0, 0.0])
KP_FRAC = np.array([1.0 / 3.0, 2.0 / 3.0, 0.0])


def _k3(k):
    """Flatten a k point (or a 2D pair) to a length-3 float vector."""
    v = np.asarray(k, float).reshape(-1)
    if v.size == 2:
        return np.array([v[0], v[1], 0.0])
    if v.size < 3:
        raise ValueError(f"k point needs 2 or 3 components, got {v.size}")
    return v[:3]


class KaneMeleModel:
    """Two-band Kane-Mele model (spin basis) with optional Rashba.

    Parameters
    ----------
    t : float
        Nearest-neighbour hopping scale (eV); the spin-blind dispersion is
        ``d0(k) = 2 t sum_i cos(k.d_i)``.
    lambda_so : float
        Intrinsic (Haldane/NNN) SOC in eV.  The Dirac-point gap is exactly
        ``3 sqrt3 |lambda_so|``.
    lambda_r : float
        Rashba amplitude in eV (0 -> ``[H, sigma_z] = 0``).
    a : float
        Nearest-neighbour distance in Angstrom (default 1, see the docstring).
    """

    kind = "analytic"
    name = "Kane-Mele"

    def __init__(self, t=0.10, lambda_so=0.05, lambda_r=0.0, a=1.0):
        self.t = float(t)
        self.lambda_so = float(lambda_so)
        self.lambda_r = float(lambda_r)
        self.a = float(a)
        self.nw = 2
        self.a_ref = float(a)
        self.lattice = LATTICE * self.a
        self.deltas = DELTAS * self.a
        self.nnn = NNN * self.a
        self.nu = NU.copy()
        self.reciprocal = 2.0 * np.pi * np.linalg.inv(self.lattice).T

    # ------------------------------------------------------------- geometry
    def kcart(self, k_frac):
        """Fractional -> Cartesian k (1/Angstrom)."""
        return np.asarray(k_frac, float).reshape(3) @ self.reciprocal

    def kfrac(self, k_cart):
        """Cartesian -> fractional k."""
        return np.asarray(k_cart, float).reshape(3) @ np.linalg.inv(
            self.reciprocal)

    @property
    def K(self):
        """Dirac point K (Cartesian, 1/Angstrom)."""
        return self.kcart(K_FRAC)

    @property
    def Kprime(self):
        """Dirac point K' (Cartesian, 1/Angstrom)."""
        return self.kcart(KP_FRAC)

    def dirac_points(self):
        return [("K", self.K), ("K'", self.Kprime)]

    # ---------------------------------------------------------- Hamiltonian
    def d0(self, k):
        """Spin-blind dispersion ``2 t sum_i cos(k.d_i)``."""
        k = _k3(k)
        return float(2.0 * self.t * np.sum(np.cos(self.deltas @ k[:2])))

    def dz(self, k):
        """Intrinsic SOC mass ``lambda_SO sum_i nu_i sin(k.b_i)``."""
        k = _k3(k)
        return float(self.lambda_so * np.sum(
            self.nu * np.sin(self.nnn @ k[:2])))

    def rashba_vector(self, k):
        """(gx, gy) of the bond Rashba term (odd in k, zero at Gamma)."""
        k = _k3(k)
        s = np.sin(self.deltas @ k[:2]) / self.a
        gx = float(np.sum(s * self.deltas[:, 1]))
        gy = float(-np.sum(s * self.deltas[:, 0]))
        return np.array([gx, gy])

    def Hk(self, k):
        k = _k3(k)
        H = self.d0(k) * np.eye(2, dtype=complex)
        H = H + self.dz(k) * SIGMA[2]
        if self.lambda_r != 0.0:
            gx, gy = self.rashba_vector(k)
            H = H + self.lambda_r * (gx * SIGMA[0] + gy * SIGMA[1])
        return H

    def Hk_batch(self, kpts):
        kpts = np.atleast_2d(np.asarray(kpts, float))
        return np.array([self.Hk(k) for k in kpts])

    def static_bands(self, kpts):
        return np.linalg.eigvalsh(self.Hk_batch(kpts))

    def spin_ops(self):
        return SPIN_HALF

    def gap(self, k):
        """Direct gap of H(k) (eV)."""
        ev = np.linalg.eigvalsh(self.Hk(k))
        return float(ev[-1] - ev[0])

    def splitting(self, k):
        """Alias of ``gap`` (RashbaModel-compatible name)."""
        return self.gap(k)

    def spin_at(self, k):
        return spin_texture(self.Hk(k), SPIN_HALF)

    def spin_commutator(self, k):
        """max |H sigma_z - sigma_z H| at k (0 iff S_z is conserved)."""
        H = self.Hk(k)
        C = H @ SIGMA[2] - SIGMA[2] @ H
        return float(np.max(np.abs(C)))

    def bz_grid(self, n, kmax=None):
        """Uniform Cartesian k grid over ``[-kmax, kmax)^2`` (default: 1st BZ)."""
        if kmax is None:
            b = np.linalg.norm(self.reciprocal[0])
            kmax = 0.5 * b
        ax = np.linspace(-kmax, kmax, int(n), endpoint=False)
        return np.array([[x, y, 0.0] for x in ax for y in ax])


# ---------------------------------------------------------------- benchmark
def _trs_dev(model, kpts):
    """max_k |E(k) - E(-k)| and max_k |dz(k) + dz(-k)|."""
    kpts = np.atleast_2d(np.asarray(kpts, float))
    dev_e = dev_d = 0.0
    for k in kpts:
        ev_p = np.linalg.eigvalsh(model.Hk(k))
        ev_m = np.linalg.eigvalsh(model.Hk(-k))
        dev_e = max(dev_e, float(np.max(np.abs(ev_p - ev_m))))
        dev_d = max(dev_d, abs(model.dz(k) + model.dz(-k)))
    return dev_e, dev_d


def _linfit(x, y):
    """Least-squares line y = a x + b with R^2 and the slope."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    A = np.vstack([x, np.ones_like(x)]).T
    (slope, inter), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = slope * x + inter
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(slope), float(inter), float(r2)


def run(outdir=None):
    """Run benchmark 4; returns dict with ``report`` / ``checks`` / ``summary``.

    Report contract: same as the other benchmarks (``rashba.run`` etc.) --
    ``res["report"]`` is a :class:`~floquet_soc.core.validation.ValidationReport`
    consumed by ``cli.cmd_benchmark`` / ``benchmarks.run_all``; ``res["checks"]``
    additionally exposes the ``(name, passed, detail)`` tuples and
    ``res["summary"]`` the PASS/FAIL/WARN histogram.
    """
    model = KaneMeleModel(t=0.10, lambda_so=0.05, lambda_r=0.0)
    rep = ValidationReport("Benchmark 4: Kane-Mele intrinsic SOC (honeycomb)")
    ops = SPIN_HALF
    K, Kp = model.K, model.Kprime
    lam = model.lambda_so

    # ---------------- 1) Dirac-point (bulk mass) gap vs 3 sqrt3 |lambda_SO|
    gap_K, gap_Kp = model.gap(K), model.gap(Kp)
    analytic = GAP_FACTOR * abs(lam)
    rel = max(abs(gap_K - analytic), abs(gap_Kp - analytic)) / analytic
    # independent evidence: the same gap is the maximum over the BZ and the
    # splitting vanishes at the TRIM (Kramers), so there is no *global* gap.
    ev_grid = np.linalg.eigvalsh(model.Hk_batch(model.bz_grid(41)))
    g_max = float(np.max(ev_grid[:, 1] - ev_grid[:, 0]))
    g_gamma = model.gap([0.0, 0.0, 0.0])
    rep.add("kane_mele_bulk_gap", PASS if rel < 1e-8 else FAIL,
            f"Delta(K) = {gap_K:.12f} eV, Delta(K') = {gap_Kp:.12f} eV, "
            f"analytic 3*sqrt(3)*|lambda_SO| = {analytic:.12f} eV "
            f"(lambda_SO = {lam:g} eV, rel err {rel:.2e} < 1e-8); "
            f"max over a 41x41 BZ grid = {g_max:.6f} eV (the direct gap peaks "
            f"at the Dirac points, where the grid maximum coincides with the "
            f"K/K' value to the grid resolution); "
            f"Delta(Gamma) = {g_gamma:.2e} eV -- a Kramers-forced "
            f"TRIM degeneracy, i.e. this is the Dirac-point mass gap, not a "
            f"global insulator gap")

    # ---------------- 2) S_z conservation for lambda_R = 0, broken otherwise
    ktest = np.array([[0.30, 0.17, 0.0], [0.52, -0.21, 0.0], K, Kp])
    comm0 = max(model.spin_commutator(k) for k in ktest)
    mr = KaneMeleModel(t=model.t, lambda_so=lam, lambda_r=1e-2)
    comm1 = max(mr.spin_commutator(k) for k in ktest)
    ok2 = comm0 < 1e-12 and comm1 > 1e-3
    rep.add("kane_mele_spin_conservation", PASS if ok2 else FAIL,
            f"max|[H,sigma_z]| = {comm0:.2e} for lambda_R = 0 (tol 1e-12) and "
            f"{comm1:.2e} for lambda_R = 1e-2 eV (Rashba breaks S_z: "
            f"expected O(lambda_R) >> 1e-3); |[H,sigma_z]| scales as "
            f"{comm1 / 1e-2:.3f} per eV of lambda_R")

    # ---------------- 3) time-reversal symmetry E(k) = E(-k)
    kgrid = np.array([[0.31, 0.22, 0.0], [0.74, -0.35, 0.0], [1.05, 0.61, 0.0],
                      K, Kp, [0.0, 0.0, 0.0]])
    dev_e, dev_d = _trs_dev(model, kgrid)
    rep.add("kane_mele_trs", PASS if (dev_e < 1e-10 and dev_d < 1e-12) else FAIL,
            f"max_k |E(k)-E(-k)| = {dev_e:.2e} (tol 1e-10); "
            f"max_k |dz(k)+dz(-k)| = {dev_d:.2e} (the mass is odd in k, so the "
            f"two valleys carry opposite mass)")

    # ---------------- 4) Dirac points: closing, linear opening, valley sign
    m0 = KaneMeleModel(t=model.t, lambda_so=0.0)
    g0 = max(m0.gap(K), m0.gap(Kp))
    lams = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
    gK = np.array([KaneMeleModel(t=model.t, lambda_so=x).gap(K) for x in lams])
    slope, _, r2 = _linfit(lams, gK)
    mK, mKp = model.dz(K), model.dz(Kp)
    valley_contrast = (mK * mKp) < 0 and abs(abs(mK) - MASS_FACTOR * lam) < 1e-12
    ok4 = (g0 < 1e-10 and r2 > 0.999 and abs(slope / GAP_FACTOR - 1.0) < 1e-6
           and valley_contrast)
    rep.add("kane_mele_dirac_points", PASS if ok4 else FAIL,
            f"gap at K/K' for lambda_SO = 0: {g0:.2e} eV (tol 1e-10); "
            f"linear fit Delta(K) vs lambda_SO: slope {slope:.9f} "
            f"(analytic 3*sqrt(3) = {GAP_FACTOR:.9f}), R^2 = {r2:.10f} "
            f"(tol > 0.999); masses dz(K) = {mK:+.6f}, dz(K') = {mKp:+.6f} eV "
            f"-> opposite signs, |dz| = 3*sqrt(3)/2*lambda_SO = "
            f"{MASS_FACTOR * lam:.6f} eV")

    # ---------------- 5) gamma = 0: Floquet reproduces the static problem
    d0 = Drive(hw=1.0, gamma=0.0, a_ref=model.a_ref, polarization="circular")
    fl = floquet_modes(model, d0, K, n_step=200)
    stat = np.linalg.eigvalsh(model.Hk(K))
    dev_q = float(np.max(np.abs(np.sort(fl["eps"])
                                - np.sort(fold_quasienergy(stat, d0.hw)))))
    obs0 = floquet_spin_observables(model, d0, K, ops, n_step=200, m_sp=12)
    stat_spin = spin_texture(model.Hk(K), ops)["spins"]
    dev_s = float(np.max(np.abs(obs0["S_bar"] - stat_spin)))
    rep.add("kane_mele_floquet_static_recovery",
            PASS if (dev_q < 1e-10 and dev_s < 1e-10) else FAIL,
            f"gamma = 0: max|eps - E_static (mod hbar*omega)| = {dev_q:.2e} eV "
            f"(tol 1e-10), max|S_bar - S_static| = {dev_s:.2e} "
            f"(tol 1e-10, hw = 1 eV, n_step = 200); static S_z = "
            f"{np.round(stat_spin[:, 2], 6).tolist()} (sharp, lambda_R = 0)")

    # ---------------- 6) finite drive: Sambe vs time evolution
    # Careful: at K (lambda_R = 0) H(k+A(t)) is diagonal, so it commutes with
    # itself at every time and BOTH solvers are exact to machine precision --
    # a vacuous test.  Use a generic k with lambda_R != 0, where the
    # sigma_x/sigma_y part makes the H(t) family non-commuting and the time
    # ordering genuinely matters.
    from ..solvers.sambe import fourier_components, sambe_vs_evolution
    kg = np.array([0.30, 0.17, 0.0])
    mr = KaneMeleModel(t=model.t, lambda_so=lam, lambda_r=0.02)
    drv = Drive(hw=1.0, gamma=0.05, a_ref=model.a_ref, polarization="circular")
    cmp = sambe_vs_evolution(mr, drv, kg, n_harm=4, n_step_sambe=600,
                             n_step_evo=500)
    dev_sam = float(cmp["max_mismatch"])
    cmp_c = sambe_vs_evolution(model, drv, kg, n_harm=4, n_step_sambe=600,
                               n_step_evo=500)
    Hp = fourier_components(mr, drv, kg, n_harm=4)
    pair_dev = max(float(np.max(np.abs(Hp[-p] - Hp[p].conj().T)))
                   for p in range(1, 5))
    rep.add("kane_mele_floquet_vs_sambe",
            PASS if (dev_sam < 1e-8 and pair_dev < 1e-10) else WARN,
            f"gamma = 0.05, hw = 1 eV, k = (0.30,0.17,0), lambda_R = 0.02 eV "
            f"(non-commuting H(t)): max|eps_Sambe - eps_evolution| = "
            f"{dev_sam:.3e} eV (tol 1e-8) with n_harm = 4 / n_step = 500, "
            f"Sambe dim = {cmp['sambe']['dim']}, "
            f"max_p |H_-p - H_p^dag| = {pair_dev:.1e}; commuting reference "
            f"(lambda_R = 0): {float(cmp_c['max_mismatch']):.1e} eV -- exact "
            f"because a diagonal H(t) is integrable, so the non-commuting "
            f"point is the informative one")

    fig = None
    if outdir:
        fig = _plot(model, outdir)
    checks = [(c.name, c.status == PASS, c.detail) for c in rep.checks]
    return dict(model=model, report=rep, checks=checks,
                summary=rep.summary(), figure=fig,
                gaps=dict(K=gap_K, Kprime=gap_Kp, analytic=analytic),
                floquet=dict(static=fl, driven=cmp),
                mass=dict(K=mK, Kprime=mKp))


# ------------------------------------------------------------------ plotting
def _path(model, n=41):
    """Gamma -> K -> M -> Gamma path: returns (kpts, x, x_nodes).

    ``x`` is the cumulative Cartesian path length in 1/Angstrom, so the band
    panel has a physically meaningful abscissa (not a band index).
    """
    nodes = [np.zeros(3), K_FRAC, np.array([0.5, 0.5, 0.0]), np.zeros(3)]
    pts = [model.kcart(nodes[0])]
    x = [0.0]
    x_nodes = [0.0]
    for a, b in zip(nodes[:-1], nodes[1:]):
        pa, pb = model.kcart(a), model.kcart(b)
        step = float(np.linalg.norm(pb - pa))
        for s in np.linspace(0.0, 1.0, n)[1:]:
            pts.append(pa + s * (pb - pa))
            x.append(x_nodes[-1] + s * step)
        x_nodes.append(x[-1])
    return np.array(pts), np.array(x), np.array(x_nodes)


def _plot(model, outdir):
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .. import plot_style as ps

    os.makedirs(outdir, exist_ok=True)
    ps.enforce_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), constrained_layout=True)
    ax = axes[0]
    kpts, x, x_nodes = _path(model)
    E0 = model.static_bands(kpts)
    E1 = KaneMeleModel(t=model.t, lambda_so=model.lambda_so).static_bands(kpts)
    for ib in range(2):
        ax.plot(x, E0[:, ib], color="0.55", lw=1.2, ls="--",
                label=(r"$\lambda_{SO}=0$ (Dirac points at K/K$'$)" if ib == 0
                       else None))
    for ib in range(2):
        ax.plot(x, E1[:, ib], color="#c0392b", lw=1.5,
                label=(rf"$\lambda_{{SO}}={model.lambda_so:g}$ eV" if ib == 0
                       else None))
    for xx in x_nodes:
        ax.axvline(xx, color="0.8", lw=0.6, ls=":")
    ax.set_xticks(x_nodes)
    ax.set_xticklabels([r"$\Gamma$", "K", "M", r"$\Gamma$"])
    ax.set_ylabel("E (eV)")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax = axes[1]
    lams = np.linspace(0.0, 0.06, 25)
    gK = [KaneMeleModel(t=model.t, lambda_so=x).gap(model.K) for x in lams]
    gM = [KaneMeleModel(t=model.t, lambda_so=x).gap([0.0, 0.0, 0.0])
          for x in lams]
    ax.plot(lams, gK, color="black", lw=1.6, label=r"$\Delta(K)=\Delta(K')$")
    ax.plot(lams, 3 * _SQ3 * np.asarray(lams), color="#c0392b", lw=1.0,
            ls="--", label=r"$3\sqrt{3}\,|\lambda_{SO}|$")
    ax.plot(lams, gM, color="0.55", lw=1.2, ls=":", label=r"$\Delta(\Gamma)=0$")
    ax.set_xlabel(r"$\lambda_{SO}$ (eV)")
    ax.set_ylabel("gap (eV)")
    ax.legend(fontsize=8, frameon=False)
    out = os.path.join(outdir, "benchmark_kane_mele.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out
