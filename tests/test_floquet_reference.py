# -*- coding: utf-8 -*-
"""Matrix-by-matrix cross-check of the production Floquet solvers against the
independent analytic reference ``tests/reference/floquet_reference.py``.

The reference script uses only NumPy/SciPy and no project code; it defines

* the bond Fourier series  exp(i(u cos x + v sin x))
      = sum_p i^p J_p(hypot(u,v)) exp(-i p atan2(v,u)) exp(i p x),
* the rotating two-level model  H_s(t) = g (cos x sigma_x + s sin x sigma_y)
  = g [[0, exp(-i s x)], [exp(i s x), 0]],
  with W = hbar*omega, and its exact results: H_p, first-order van Vleck
  H_eff, the Sambe matrix F with eigenvalues +-delta, time-evolution
  quasienergies and the lower-state spin polarization.

The production solvers are fed the *same* H(t) (an analytic continuum model
H(k) = g(k_x sigma_x + k_y sigma_y) with minimal coupling k -> k + A(t),
so H(t) = H_s(t) exactly for the two drive handednesses).  The production
Sambe block, evolution product U, and van Vleck matrix are then compared to
the dumped reference arrays element by element; the reference functions are
never substituted for production code.

An additional synthetic Wannier model (one bond, real-space Peierls phase)
checks the Wannier-side implementations against the reference FFT pipeline
applied to the same explicit H(t).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from floquet_soc.core.wannier import WannierModel
from floquet_soc.drives.peierls import (Drive, drive_from_cfg,
                                        gamma_from_phase_eta, hkt,
                                        peierls_Hk,
                                        peierls_fourier_components)
from floquet_soc.mnosp.bessel import generalized_bessel
from floquet_soc.mnosp.van_vleck import (cached_van_vleck_hamiltonian,
                                         floquet_fourier_components,
                                         van_vleck_hk)
from floquet_soc.solvers.effective import effective_hamiltonian
from floquet_soc.solvers.evolution import floquet_modes, hkt_components
from floquet_soc.solvers.sambe import sambe_matrix, sambe_modes

REPO = Path(__file__).resolve().parents[1]
REFERENCE = REPO / "tests" / "reference" / "floquet_reference.py"
K0 = np.zeros(3, float)


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    """Run the independent reference script and return its dumped arrays."""
    out = tmp_path_factory.mktemp("floquet_reference") / "reference.npz"
    proc = subprocess.run([sys.executable, str(REFERENCE), "--dump", str(out)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    with np.load(out) as z:
        data = {k: np.array(z[k]) for k in z.files}
    return data


class _RotatingModel:
    """Analytic continuum model H(k) = g (k_x sigma_x + k_y sigma_y).

    With minimal coupling k -> k + A(t) and a circular drive along x/y this
    gives exactly the reference H_s(t) (no Wannier HR attribute -> the
    production solvers take the analytic branch).
    """

    kind = "analytic"
    nw = 2

    def __init__(self, g):
        self.g = float(g)

    def Hk(self, k):
        k = np.asarray(k, float).reshape(3)
        z = self.g * (k[0] - 1j * k[1])
        return np.array([[0.0, z], [z.conjugate(), 0.0]], complex)


def _rotating_setup(s):
    """(model, drive) producing H_s(t) = g[[0,e^{-isx}],[e^{isx},0]]."""
    g, W = 0.1, 2.0
    # sign=-1 -> A = A0(cos x, +sin x); sign=+1 -> A = A0(cos x, -sin x)
    drive = Drive(hw=W, gamma=1.0, a_ref=1.0, polarization="circular",
                  sign=(-1 if s == 1 else +1))
    return _RotatingModel(g), drive


class TestFieldStrengthConvention:
    def test_legacy_eta_means_gamma_2pi_eta(self):
        """Phase 2*pi*eta*R_x corresponds to gamma = 2*pi*eta, not eta.

        BenchModel: a = 12.99727708 Angstrom, hw = 1.5 eV, eta = 0.2.
        """
        a = 12.99727708
        eta = 0.2
        gamma = gamma_from_phase_eta(eta)
        assert gamma == pytest.approx(2 * np.pi * eta, rel=0, abs=1e-15)
        d = Drive(hw=1.5, gamma=gamma, a_ref=a)
        assert d.q0 == pytest.approx(gamma / a, rel=1e-14)
        assert d.e_peak == pytest.approx(10 * 1.5 * gamma / a, rel=1e-12)
        assert d.e_peak == pytest.approx(1.4502696068966745, rel=1e-9)
        # Reading eta as gamma is the 2*pi-confused value; must differ.
        wrong = Drive(hw=1.5, gamma=eta, a_ref=a)
        assert wrong.e_peak == pytest.approx(0.2308175763, rel=1e-6)
        assert abs(d.e_peak - wrong.e_peak) > 1.0

    def test_drive_from_cfg_uses_same_gamma(self):
        cfg = dict(drive=dict(hw=1.5, gamma=gamma_from_phase_eta(0.2),
                              a_ref=12.99727708,
                              polarization="circular", sign=-1))
        d = drive_from_cfg(cfg, model=None)
        assert d.hw == pytest.approx(1.5)
        assert d.gamma == pytest.approx(2 * np.pi * 0.2, abs=1e-15)
        assert d.e_peak == pytest.approx(1.4502696069, rel=1e-8)


class TestBondBesselReference:
    def test_generalized_bessel_matches_reference_bond_array(self, ref):
        p = ref["p"]
        bond = ref["bond"]
        u, v = 0.73, -0.41
        # generalized_bessel (MATLAB convention) returns exp(-i n phi) j_n,
        # so the Fourier coefficient of exp(i(u cos x + v sin x)) is
        # i^p * generalized_bessel(p, u, v).
        got = np.array([(1j ** int(q)) * generalized_bessel(int(q), u, v)
                        for q in p])
        assert np.max(np.abs(got - bond)) < 1e-14
        # and the MATLAB function itself equals the reference bond / i^p
        assert np.max(np.abs(
            np.array([generalized_bessel(int(q), u, v) for q in p])
            - bond / (1j ** p))) < 1e-14

    def test_floquet_phase_components_analytic_vs_time_integral(self):
        """Production analytic Bessel branch vs streamed time integral."""
        model, drive = _make_synthetic()
        from floquet_soc.mnosp.bessel import floquet_phase_components
        a = floquet_phase_components(model, drive, nq=4, n_step=400,
                                     analytic=True)
        t = floquet_phase_components(model, drive, nq=4, n_step=400,
                                     analytic=False)
        for q in range(-4, 5):
            assert np.max(np.abs(a[q] - t[q])) < 1e-12


# ---------------------------------------------------------------- analytic
class TestRotatingModelAgainstReference:
    """Production solvers fed H_s(t); compare against reference arrays."""

    @pytest.mark.parametrize("s", [1, -1])
    def test_time_dependent_hamiltonian_is_reference_model(self, s):
        model, drive = _rotating_setup(s)
        g = model.g
        for x in [0.0, 0.37, 1.9, 4.2]:
            t = x / drive.omega
            H = hkt(model, drive, K0, t)
            expected = np.array([[0.0, g * np.exp(-1j * s * x)],
                                 [g * np.exp(+1j * s * x), 0.0]])
            assert np.max(np.abs(H - expected)) < 1e-15

    @pytest.mark.parametrize("s", [1, -1])
    def test_fourier_components_match_reference(self, s, ref):
        key = "plus" if s == 1 else "minus"
        model, drive = _rotating_setup(s)
        comps = hkt_components(model, drive, K0, pmax=3)
        assert np.max(np.abs(comps[1] - ref[f"{key}_Hp"])) < 1e-13
        assert np.max(np.abs(comps[-1] - ref[f"{key}_Hm"])) < 1e-13
        assert np.max(np.abs(comps[0])) < 1e-13
        assert np.max(np.abs(comps[2])) < 1e-13
        assert np.max(np.abs(comps[-2])) < 1e-13

    @pytest.mark.parametrize("s", [1, -1])
    def test_van_vleck_matrix_matches_reference(self, s, ref):
        key = "plus" if s == 1 else "minus"
        model, drive = _rotating_setup(s)
        got = effective_hamiltonian(model, drive, K0, order=2, n_harm=2,
                                    n_step=400, check_validity=False)
        assert np.max(np.abs(got - ref[f"{key}_vv"])) < 1e-13

    @pytest.mark.parametrize("s", [1, -1])
    def test_sambe_matrix_and_modes_match_reference(self, s, ref):
        key = "plus" if s == 1 else "minus"
        model, drive = _rotating_setup(s)
        sam = sambe_modes(model, drive, K0, n_harm=2)
        assert sam["matrix"].shape == ref[f"{key}_F"].shape
        assert np.max(np.abs(sam["matrix"] - ref[f"{key}_F"])) < 1e-13
        # full extended-space spectrum matches elementwise, and the two
        # central (m=0) eigenvalues equal the reference +-delta
        exact = np.sort(ref[f"{key}_exact"])
        ev = np.sort(sam["eigenvalues"])
        assert np.max(np.abs(ev - np.sort(np.linalg.eigvalsh(
            ref[f"{key}_F"])))) < 1e-12
        assert np.max(np.abs(ev[4:6] - exact)) < 1e-12
        q = np.sort(sam["quasienergies"])
        assert q.shape == ev.shape
        folded_ref = (ev + drive.hw / 2) % drive.hw - drive.hw / 2
        assert np.max(np.abs(q - np.sort(folded_ref))) < 1e-12

    @pytest.mark.parametrize("s", [1, -1])
    def test_sambe_lower_state_spin_polarization(self, s, ref):
        key = "plus" if s == 1 else "minus"
        model, drive = _rotating_setup(s)
        sam = sambe_modes(model, drive, K0, n_harm=2)
        ev, vec = np.linalg.eigh(sam["matrix"])
        keep = np.flatnonzero(np.abs(ev) < 0.5 * drive.hw)
        assert len(keep) == 2
        sz = np.diag([1.0, -1.0])
        spin_op = np.kron(np.eye(2 * 2 + 1), sz)
        pol = np.real(np.vdot(vec[:, keep[0]], spin_op @ vec[:, keep[0]]))
        assert pol == pytest.approx(float(ref[f"{key}_pol"]), abs=1e-11)
        # Reference lower spin for this model is s*W/hypot(W,2g)
        assert pol == pytest.approx(s * 2.0 / np.hypot(2.0, 0.2), abs=1e-10)

    @pytest.mark.parametrize("s", [1, -1])
    def test_evolution_quasienergy_and_propagator_match_reference(self, s, ref):
        key = "plus" if s == 1 else "minus"
        model, drive = _rotating_setup(s)
        fm = floquet_modes(model, drive, K0, n_step=2048)
        exact = np.sort(ref[f"{key}_exact"])
        assert np.max(np.abs(np.sort(fm["eps"]) - exact)) < 5e-9
        # U is the time-ordered product of midpoint exponentials; the
        # production sampler uses 400 Fourier samples of a 2-harmonic H(t),
        # so it agrees with the reference product to rounding.
        assert np.max(np.abs(fm["U"] - ref[f"{key}_U"])) < 1e-10

    def test_mnosp_van_vleck_and_cached_match_reference(self, ref):
        """Production mnosp time-integral solver on a real-space Wannier model."""
        model, drive = _make_synthetic()
        k = np.array([0.17, -0.23, 0.0])
        f = _reference_fourier(model, drive, k, nq=4)
        hp = floquet_fourier_components(model, drive, k, nq=4, n_step=400)
        for q in range(-4, 5):
            assert np.max(np.abs(hp[q] - f[q])) < 1e-12, q
        vv_ref = f[0] + sum((f[q] @ f[-q] - f[-q] @ f[q]) / (q * drive.hw)
                            for q in range(1, 5))
        got = van_vleck_hk(model, drive, k, nq=4, n_step=400)
        assert np.max(np.abs(got - vv_ref)) < 1e-12
        assert np.max(np.abs(got - got.conj().T)) < 1e-13
        wrong = f[0] + sum((f[-q] @ f[q] - f[q] @ f[-q]) / (q * drive.hw)
                           for q in range(1, 5))
        assert np.max(np.abs(got - wrong)) > 1e-3
        cached = cached_van_vleck_hamiltonian(model, drive, nq=4, n_step=400)
        assert np.max(np.abs(cached(k) - got)) < 1e-13
        # Eq. (24) check in production's own Fourier components
        for q in range(1, 5):
            assert np.max(np.abs(hp[q] - hp[-q].conj().T)) < 1e-12


# ------------------------------------------------------- synthetic Wannier
def _build_synthetic_model():
    """Two-orbital, five-R tight-binding model with complex hoppings.

    H(0) = diag(0.25, -0.35); H(+x) = A, H(-x) = A^dag, H(+y) = B,
    H(-y) = B^dag, with tau_0 = tau_1 = 0 (so the Peierls displacement is
    R_cart for every matrix element).  A and B are non-Hermitian, so the two
    bond directions produce non-commuting H_q and a nonzero van Vleck
    correction; a single real bond would commute identically.
    """
    A = np.array([[0.12, 0.18 + 0.06j], [0.09 - 0.04j, -0.11]])
    B = np.array([[-0.08, 0.05 - 0.09j], [0.11 + 0.03j, 0.09]])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0],
                  [0, 1, 0], [0, -1, 0]])
    H = np.zeros((5, 2, 2), complex)
    H[0] = np.diag([0.25, -0.35])
    H[1], H[2] = A, A.conj().T
    H[3], H[4] = B, B.conj().T
    win = {"num_wann": 2, "lattice": np.eye(3) * 10.0}
    hr = {"num_wann": 2, "nrpts": 5, "ndegen": np.ones(5, int),
          "R": R, "H": H}
    return WannierModel(win, hr, tau=np.zeros((2, 3)), tau_source="test")


def _synthetic_drive():
    # lattice a=10 -> a_ref=10; gamma=1.2 -> A0=0.12 1/Angstrom
    return Drive(hw=2.0, gamma=1.2, a_ref=10.0, polarization="circular",
                 sign=-1)


def _make_synthetic():
    return _build_synthetic_model(), _synthetic_drive()


def _direct_H(model, k, A_vec):
    """Explicit Peierls sum H(k,A) from HR and displacement tensors."""
    Rc = model.Rlist @ model.lattice
    tau = model.tau
    d = Rc[:, None, None, :] + tau[None, None, :, :] - tau[None, :, None, :]
    phase = np.exp(1j * np.einsum("rijc,c->rij", d, np.asarray(A_vec, float)))
    phase_k = np.exp(2j * np.pi * (model.Rlist @ np.asarray(k, float)))
    return np.einsum("rij,rij,r->ij", phase, model.HR,
                     phase_k / np.asarray(model.ndegen, float))


def _reference_fourier(model, drive, k, nq=4, n=4096):
    """Independent FFT of the explicit H(k,t) = sum_R H(R) exp(i k.R + iA.d)."""
    Rc = model.Rlist @ model.lattice
    tau = model.tau
    d = Rc[:, None, None, :] + tau[None, None, :, :] - tau[None, :, None, :]
    x = 2 * np.pi * np.arange(n) / n
    A = drive.A0 * (np.cos(x)[:, None] * drive.e1[None, :]
                    + drive.ratio * np.cos(x + drive.phi)[:, None]
                    * drive.e2[None, :])
    phase = np.exp(1j * np.einsum("tc,rijc->trij", A, d))
    phase_k = np.exp(2j * np.pi * (model.Rlist @ np.asarray(k, float)))
    H = np.einsum("trij,rij,r->tij", phase, model.HR,
                  phase_k / np.asarray(model.ndegen, float))
    f = np.fft.fft(H, axis=0) / n
    return {q: f[q % n] for q in range(-nq, nq + 1)}


class TestSyntheticWannierModel:
    def test_peierls_hk_and_fourier_components_match_fft(self):
        model, drive = _make_synthetic()
        k = np.array([0.17, -0.23, 0.0])
        # static A=0: peierls_Hk reduces to model.Hk
        zeros = np.zeros(3)
        assert np.max(np.abs(peierls_Hk(model, k, zeros) - model.Hk(k))) < 1e-14
        # explicit Peierls sum with a static vector potential
        A = np.array([0.11, -0.07, 0.0])
        got = peierls_Hk(model, k, A)
        exp = _direct_H(model, k, A)
        assert np.max(np.abs(got - exp)) < 1e-14
        assert np.max(np.abs(got - got.conj().T)) < 1e-14

        f = _reference_fourier(model, drive, k, nq=4)
        hp = peierls_fourier_components(model, drive, k, pmax=4)
        for q in range(-4, 5):
            assert np.max(np.abs(hp[q] - f[q])) < 1e-11, q
        # H_q^dag = H_-q without Hermiticity averaging
        for q in range(1, 5):
            assert np.max(np.abs(hp[q] - hp[-q].conj().T)) < 1e-12

    def test_effective_hamiltonian_equals_reference_commutator(self):
        model, drive = _make_synthetic()
        k = np.array([0.17, -0.23, 0.0])
        f = _reference_fourier(model, drive, k, nq=4)
        vv_ref = f[0] + sum((f[q] @ f[-q] - f[-q] @ f[q]) / (q * drive.hw)
                            for q in range(1, 5))
        got = effective_hamiltonian(model, drive, k, order=2, n_harm=4,
                                    check_validity=False)
        assert np.max(np.abs(got - vv_ref)) < 1e-11
        assert np.max(np.abs(got - got.conj().T)) < 1e-13
        # reversed ordering must not be what production computes
        wrong = f[0] + sum((f[-q] @ f[q] - f[q] @ f[-q]) / (q * drive.hw)
                           for q in range(1, 5))
        assert np.max(np.abs(got - wrong)) > 1e-3

    def test_zero_drive_reduces_to_static(self):
        model, _ = _make_synthetic()
        static = Drive(hw=2.0, gamma=0.0, a_ref=10.0, polarization="linear")
        k = np.array([0.17, -0.23, 0.0])
        H0 = model.Hk(k)
        hp = peierls_fourier_components(model, static, k, pmax=3)
        assert np.max(np.abs(hp[0] - H0)) < 1e-14
        for q in range(1, 4):
            assert np.max(np.abs(hp[q])) < 1e-15
            assert np.max(np.abs(hp[-q])) < 1e-15
        He = effective_hamiltonian(model, static, k, order=2, n_harm=2,
                                   check_validity=False)
        assert np.max(np.abs(He - H0)) < 1e-14
        sam = sambe_modes(model, static, k, n_harm=1)
        e0 = np.linalg.eigvalsh(H0)
        m = np.arange(-1, 2)
        expected = np.sort((e0[None, :] + m[:, None] * static.hw).ravel())
        assert np.max(np.abs(np.sort(sam["eigenvalues"]) - expected)) < 1e-12
        assert np.max(np.abs(sam["matrix"] - sam["matrix"].conj().T)) < 1e-13

    def test_sambe_matrix_matches_reference_blocks(self):
        model, drive = _make_synthetic()
        k = np.array([0.17, -0.23, 0.0])
        f = _reference_fourier(model, drive, k, nq=4)
        Hp = {q: f[q] for q in range(-4, 5)}
        M = sambe_matrix(Hp, drive.hw, n_harm=2)
        mvals = np.arange(-2, 3)
        F = np.zeros((10, 10), complex)
        for ia, m in enumerate(mvals):
            for ib, n in enumerate(mvals):
                F[2 * ia:2 * ia + 2, 2 * ib:2 * ib + 2] = f[int(m - n)]
            F[2 * ia:2 * ia + 2, 2 * ia:2 * ia + 2] += m * drive.hw * np.eye(2)
        assert np.max(np.abs(M - F)) < 1e-13
