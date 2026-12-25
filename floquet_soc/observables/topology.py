# -*- coding: utf-8 -*-
"""Topological diagnostics on a Wannier (or analytic) Hamiltonian.

The module computes the invariants used by the two altermagnet Floquet
papers (Nano Lett. 2026, 26, 12171; Nano Lett. 2026, 26, 11827):

* **Berry curvature** ``Omega_n(k)`` -- Kubo formula with velocity operators
  ``v_x = dH/dk_x`` built from finite differences of the Hamiltonian (the
  standard gauge-invariant form used by WannierTools);
* **Chern number** -- Fukui-Hatsugai plaquette sum over the occupied states
  on a uniform 2D mesh (robust for degenerate bands, no gauge smoothing);
* **AHC** ``sigma_xy(E) = (e^2/h) C(E)`` -- cumulative Chern number below E;
* **Spin Chern number** -- Prodan's projected-spin-operator method: the
  occupied subspace is split into +/- sectors of ``P s_z P`` and the sector
  Chern numbers are added as ``C_s = (C_+ - C_-)/2``;
* **SHC** -- spin Berry curvature with the spin-current operator
  ``J_x^S = {v_x, s_z}/4``, reported in the paper's units ``e/2pi``
  (``sigma_S_xy = (e/2pi) C_s`` when quantized).

Three solver levels select which Hamiltonian the diagnostics act on
(``static`` / ``effective`` / ``sambe``):

* ``static``: plain ``H(k)`` (no drive);
* ``effective``: the high-frequency van Vleck ``H_eff(k)`` of
  :mod:`floquet_soc.solvers.effective` (the high-frequency effective-Hamiltonian route);
* ``sambe``: the extended Floquet Hamiltonian of :mod:`floquet_soc.solvers.sambe`;
  the physical Floquet states are selected by their **mean energy**
  ``Ebar = <u| H_F - hw N_ph |u>``, and the spin operator is promoted to the
  extended basis as ``s_z (x) I_ph`` (the small-frequency Sambe route).

All k points are in **fractional** coordinates, so mesh integrals carry
weights ``dk_i = 1/n_i`` and Chern numbers are exactly the dimensionless
winding numbers (no lattice-constant factors).
"""
from __future__ import annotations

import warnings

import numpy as np

DK = 1e-5        # finite-difference step for the velocity operators (frac.)


class TopologyError(RuntimeError):
    """Topology diagnostics cannot run with the given inputs."""


class TopologyWarning(UserWarning):
    """A topology diagnostic ran outside the regime where it is meaningful."""


# ------------------------------------------------------------- mesh helpers
def mesh2d(nk) -> np.ndarray:
    """Uniform 2D mesh (n1*n2, 3) in fractional coordinates, kz=0."""
    n1, n2 = int(nk[0]), int(nk[1])
    return np.array([[x / n1, y / n2, 0.0]
                     for y in range(n2) for x in range(n1)])


# --------------------------------------------------------- solver dispatch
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
        from ..solvers.effective import effective_hamiltonian
        vv_order = int(kwargs.get("vv_order", 1))
        check_validity = kwargs.get("check_validity", "warn")

        def heff(k):
            return effective_hamiltonian(model, drive, np.asarray(k, float),
                                         vv_order=vv_order, n_harm=n_harm,
                                         n_step=n_step, pmax=pmax,
                                         check_validity=check_validity)
        return heff
    if solver == "sambe":
        from ..solvers.sambe import fourier_components, sambe_matrix

        def hsambe(k):
            hp = fourier_components(model, drive, np.asarray(k, float),
                                    n_harm=n_harm, n_step=n_step, pmax=pmax)
            return sambe_matrix(hp, drive.hw, n_harm)
        return hsambe
    if solver == "van_vleck":
        # MATLAB port (Jian Zhou, mNOSP_NLOSimulPack): time-averaged /
        # Magnus effective Hamiltonian in the original Wannier basis.  No
        # extended photon space -> no replica identification and no Kubo
        # energy inconsistency.
        from ..mnosp.van_vleck import cached_van_vleck_hamiltonian
        # Peierls phase integral is k-independent; precompute it once instead
        # of repeating the time quadrature at every mesh point.
        return cached_van_vleck_hamiltonian(model, drive, nq=max(1, n_harm),
                                            n_step=n_step,
                                            vv_order=int(kwargs.get("vv_order",
                                                                    1)))
    if solver == "self_energy":
        # Recursive Floquet self-energy (Floquet_Recursive_SelfEnergy.m).
        # Non-perturbative in 1/omega: works when hw is comparable to the
        # band gap, where van Vleck/Magnus is invalid.  Returns H_eff(k)
        # directly so eigenvectors and Kubo denominators share one matrix.
        from ..mnosp.self_energy import cached_recursive_self_energy
        eta = kwargs.get("eta", 0.05)
        nsc = kwargs.get("nsc", 300)
        damping = kwargs.get("damping", 1.0)
        return cached_recursive_self_energy(model, drive, eta=eta, nsc=nsc,
                                            n_step=n_step, damping=damping)
    raise TopologyError(
        f"unknown solver {solver!r} "
        f"(static/effective/sambe/van_vleck/self_energy)")


def mean_energy_weights(solver: str, hw: float, n_harm: int, dim_ph: int):
    """Diagonal operator ``hbar*omega*m`` to subtract from the Sambe matrix.

    ``Ebar`` (time-averaged energy) is ``E_sambe - hbar*omega*<m>``, so the
    weight must carry the photon energy -- omitting ``hw`` silently gives the
    right answer only at ``hw = 1``.

    Returns the diagonal photon-number matrix in the same layout as
    :func:`floquet_soc.solvers.sambe.sambe_matrix` (m = -n_harm..n_harm).
    ``None`` for non-sambe solvers (plain eigenvalues are the energies).
    """
    if solver != "sambe":
        return None
    nh = 2 * n_harm + 1
    return np.diag(np.repeat(np.arange(-n_harm, n_harm + 1), dim_ph)) * float(hw)


def _resolve_sambe_m0(ev, vec, dim_ph, tol=1e-8):
    """Rotate degenerate Sambe multiplets onto the ``m = 0`` basis.

    The Sambe spectrum holds ``2*n_harm+1`` photon replicas of every Floquet
    band.  Where those replicas are exactly degenerate (always the case at
    ``gamma = 0``, and wherever ``E_n + m*hw`` coincide) ``eigh`` is free to
    return any mixture across photon blocks, so a single state's m=0 weight
    comes out as e.g. 0.92/0.08 and the "lowest state" is a different mixture
    at every k.  The occupied projector is then discontinuous and the Chern
    number collapses.

    Inside each degenerate multiplet the m=0 projector is diagonalised and the
    eigenvectors are rotated onto its eigenbasis: degeneracies are resolved in
    favour of the physical photon sector.  A rotation inside a multiplet is a
    gauge choice, so the spectrum is untouched; only the basis (and hence the
    weights) become meaningful.

    Returns ``(vec_out, weights, mean_m)``.  Degeneracy is grouped on the raw
    Sambe eigenvalues ``ev`` -- grouping on Ebar would be wrong, because
    members of one multiplet sit in different photon blocks and therefore have
    different mean energies.
    """
    vec = np.asarray(vec, complex)
    ev = np.asarray(ev, float)
    dim_ph = int(dim_ph)
    nph = vec.shape[0] // dim_ph
    c = (nph // 2) * dim_ph
    mvals = np.repeat(np.arange(-(nph // 2), nph // 2 + 1), dim_ph)
    out = vec.copy()
    n = len(ev)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(ev[j] - ev[i]) <= tol:
            j += 1
        if j - i > 1:
            Vg = vec[:, i:j]
            blk = Vg[c:c + dim_ph, :]
            M = blk.conj().T @ blk                    # Vg^dag P_m0 Vg
            M = 0.5 * (M + M.conj().T)
            u, U = np.linalg.eigh(M)
            out[:, i:j] = Vg @ U[:, np.argsort(-np.abs(u))]
        i = j
    block = out[c:c + dim_ph, :]
    weights = (np.abs(block) ** 2).sum(axis=0)
    mean_m = (np.abs(out) ** 2).T @ mvals
    return out, weights, mean_m


def eigenpairs_full(model, Hfn, k, solver="static", hw=0.0, n_harm=3):
    """Eigenpairs at one k: ``(energies, states, dim_ph, weights, raw_ev)``.

    ``energies`` are the *physical* mean energies (plain eigenvalues for
    static/effective/van_vleck, ``Ebar`` for sambe) used for the occupation
    ordering and the conductivity energy axis.  ``raw_ev`` are the actual
    eigenvalues of the matrix that ``Hfn`` returns -- these (and only these)
    are the legitimate Kubo energy denominators, because the velocity
    operators are finite differences of that same matrix.

    For sambe the two differ: ``Ebar = E_sambe - hw*<m>`` folds the photon
    replicas into one zone and is *not* an eigenvalue of H_Sambe.  Using it
    in the Kubo formula creates spurious near-degeneracies (|dE| ~ 1e-6)
    and amplifies the Hermiticity residual by ~1e10, which is why the Berry
    sum rule used to fail by O(1) while the static calculation was clean.
    """
    mat = np.asarray(Hfn(k), complex)
    mat = 0.5 * (mat + mat.conj().T)
    raw_ev, vec = np.linalg.eigh(mat)
    dim_ph = model.nw
    if solver != "sambe":
        return raw_ev, vec, dim_ph, None, raw_ev
    vec, weights, mean_m = _resolve_sambe_m0(raw_ev, vec, dim_ph)
    # Ebar = E_sambe - hbar*omega*<m>, with <m> taken from the final states
    ebar = raw_ev - float(hw) * mean_m
    return ebar, vec, dim_ph, weights, raw_ev


def eigenpairs(model, Hfn, k, solver="static", hw=0.0, n_harm=3):
    """Backward-compatible 4-tuple wrapper around :func:`eigenpairs_full`."""
    energies, states, dim_ph, weights, _raw = eigenpairs_full(
        model, Hfn, k, solver, hw, n_harm)
    return energies, states, dim_ph, weights


def occupied_index(energies, n_occ, weights=None, min_weight=0.5):
    """Indices of the lowest ``n_occ`` physical states at one k.

    ``weights`` (optional) is the m=0 photon weight returned by
    :func:`eigenpairs` for the sambe solver.  Photon replicas of one Floquet
    band are *not* interchangeable: only the m=0 representative is the physical
    state, and the others are its sideband copies (m=0 weight ~0).  Because the
    truncated Sambe basis makes the replicas' mean energies differ by a few
    meV, plain energy ordering happily returns a sideband copy -- which is what
    made the Chern number non-integral even after the degeneracy handling.

    The candidate set is therefore restricted to the m=0-dominant states
    (``weight >= min_weight``) and the ``n_occ`` lowest of those are taken.
    If the drive is so strong that fewer than ``n_occ`` states keep more than
    half of their weight in the m=0 sector, the photon-replica identification
    stops being meaningful: a ``TopologyWarning`` is raised and the caller
    gets the plain energy ordering (use the effective solver there).
    """
    if n_occ > len(energies):
        raise TopologyError(
            f"occupied={n_occ} exceeds the {len(energies)} available states")
    e = np.asarray(energies, float)
    if weights is None:
        return np.argsort(e, kind="stable")[:n_occ]
    w = np.asarray(weights, float)
    if w.shape != e.shape:
        raise TopologyError(
            f"weights shape {w.shape} != energies shape {e.shape}")
    cand = np.flatnonzero(w >= min_weight)
    if len(cand) < n_occ:
        warnings.warn(
            f"only {len(cand)} of {len(e)} Sambe states keep >= {min_weight:.0%} "
            f"of their weight in the m=0 sector, fewer than the {n_occ} "
            f"occupied states requested: falling back to plain energy "
            f"ordering. The drive is too strong for the photon-replica "
            f"identification -- use solver='effective' for this point.",
            TopologyWarning, stacklevel=2)
        return np.argsort(e, kind="stable")[:n_occ]
    return cand[np.argsort(e[cand], kind="stable")[:n_occ]]


# ------------------------------------------------------------- Chern number
def link_phase_sv(a, b):
    """Gauge-invariant FHS link between two state sets (rows ``(n_occ, dim)``).

    Returns ``(phase, sigma_min, |det|)`` where the link phase is
    ``arg det(b^dag a)``.  The reverse orientation ``det(b^dag a)`` (not
    ``det(a^dag b)``) makes the plaquette winding agree with the standard Kubo
    Berry curvature ``F = -2 Im <du/dkx | du/dky>`` -- cross-checked against
    the geometric skyrmion winding of the QAH d-vector.

    ``sigma_min`` is the smallest singular value of the overlap matrix
    ``S = b^dag a``: it is 1 for a smooth gauge and drops towards 0 when the
    fixed-rank subspace becomes discontinuous (FHS breakdown / mesh too
    coarse).  ``|det|`` is returned for diagnostics; the phase comes from the
    determinant directly (no product of four determinants is ever formed).
    """
    a = np.asarray(a)
    b = np.asarray(b)
    S = b.conj() @ a.T
    sign, logabsdet = np.linalg.slogdet(S)
    if sign == 0:
        phase, absdet = 0.0, 0.0
    else:
        phase = float(np.angle(sign))
        absdet = float(np.exp(logabsdet)) if np.isfinite(logabsdet) else 0.0
    sv = np.linalg.svd(S, compute_uv=False)
    smin = float(sv.min()) if sv.size else 0.0
    return phase, smin, absdet


def fhs_from_rows(rows):
    """Streaming FHS Chern number from an iterator of state-mesh rows.

    ``rows`` yields the ``ny`` rows of a periodic mesh; each row is a list of
    ``nx`` arrays ``(n_occ, dim)`` of orthonormal row states.  The iterator is
    consumed lazily: only the previous row, the current row and the first row
    (for the periodic wrap in y) are ever held, so memory is
    ``O(nx * n_occ * dim)`` instead of ``O(ny * nx * n_occ * dim)``.

    Returns a dict with ``chern``, ``max_plaquette_phase`` (radians),
    ``max_plaquette_deg``, ``min_link_singular_value`` and
    ``plaquette_phases`` (shape ``(ny, nx)``).
    """
    it = iter(rows)
    try:
        first = [np.asarray(st) for st in next(it)]
    except StopIteration:
        raise TopologyError("empty state mesh") from None
    nx = len(first)
    if nx == 0:
        raise TopologyError("empty state mesh row")

    def _hlinks(row):
        return [link_phase_sv(row[ix], row[(ix + 1) % nx])
                for ix in range(nx)]

    phases_rows = []
    min_sv = np.inf

    def _track(vals):
        nonlocal min_sv
        for _p, smin, _d in vals:
            if smin < min_sv:
                min_sv = smin

    h_first = _hlinks(first)
    _track(h_first)
    h_prev = h_first
    prev = first
    count = 1
    for cur_list in it:
        cur = [np.asarray(st) for st in cur_list]
        if len(cur) != nx:
            raise TopologyError(
                f"inconsistent mesh row length: {len(cur)} != {nx}")
        h_next = _hlinks(cur)
        _track(h_next)
        # vertical links between prev (row iy) and cur (row iy+1)
        v = [link_phase_sv(prev[ix], cur[ix]) for ix in range(nx)]
        _track(v)
        row_phases = np.empty(nx)
        for ix in range(nx):
            # Plaquette (iy,ix): det(b^dag a) det(c^dag b) det(d^dag c)
            # det(a^dag d) = h(iy,ix) v(iy,ix+1) conj(h(iy+1,ix))
            # conj(v(iy,ix)); F = -arg(product) matches the Kubo curvature
            # convention used by the rest of the package.
            total = (h_prev[ix][0] + v[(ix + 1) % nx][0]
                     - h_next[ix][0] - v[ix][0])
            row_phases[ix] = float(np.angle(np.exp(1j * total)))
        phases_rows.append(row_phases)
        prev, h_prev = cur, h_next
        count += 1
    # Closing row: plaquettes between the last row (ny-1) and row 0.
    v = [link_phase_sv(prev[ix], first[ix]) for ix in range(nx)]
    _track(v)
    row_phases = np.empty(nx)
    for ix in range(nx):
        total = (h_prev[ix][0] + v[(ix + 1) % nx][0]
                 - h_first[ix][0] - v[ix][0])
        row_phases[ix] = float(np.angle(np.exp(1j * total)))
    phases_rows.append(row_phases)
    phases = np.asarray(phases_rows, float)
    return dict(chern=float(phases.sum() / (2.0 * np.pi)),
                max_plaquette_phase=float(np.abs(phases).max()),
                max_plaquette_deg=float(np.degrees(np.abs(phases).max())),
                min_link_singular_value=float(min_sv),
                plaquette_phases=phases, n_rows=count)


def fhs_from_mesh(states_mesh, n_occ=None):
    """Streaming Fukui-Hatsugai-Suzuki Chern number of a state mesh.

    ``states_mesh[iy][ix]`` is an ``(n_occ, dim)`` array of orthonormal row
    states on a periodic ``ny x nx`` mesh (any smooth gauge, degeneracies
    allowed).  Wraps :func:`fhs_from_rows`; periodicity in both directions is
    built in.
    """
    if n_occ is not None:
        return fhs_from_rows(
            [[np.asarray(st)[:int(n_occ)] for st in row]
             for row in states_mesh])
    return fhs_from_rows(states_mesh)


def fhs_chern_states(states_mesh, n_occ=None):
    """Alias of :func:`fhs_from_mesh` with an optional ``n_occ`` slice."""
    if n_occ is not None:
        states_mesh = [[np.asarray(st)[:int(n_occ)] for st in row]
                       for row in states_mesh]
    return fhs_from_mesh(states_mesh)


def chern_plaq(states_mesh) -> float:
    """Fukui-Hatsugai Chern number of a state set on a uniform 2D mesh.

    ``states_mesh[jy][jx]`` is an ``(n_occ, dim)`` array of orthonormal row
    states (any smooth gauge, degeneracies allowed).  The mesh is periodic.
    Thin wrapper around :func:`fhs_from_mesh`.
    """
    return fhs_from_mesh(states_mesh)["chern"]


def chern_states(model, Hfn, nk, n_occ, solver="static", hw=0.0, n_harm=3):
    """Chern number of the ``n_occ`` lowest physical states on an nk mesh."""
    kpts = mesh2d(nk)
    n1, n2 = int(nk[0]), int(nk[1])
    states = [[None] * n1 for _ in range(n2)]
    for ik, k in enumerate(kpts):
        ev, vec, dim_ph, w = eigenpairs(model, Hfn, k, solver, hw, n_harm)
        idx = occupied_index(ev, n_occ, w)
        iy, ix = divmod(ik, n1)
        states[iy][ix] = vec[:, idx].T
    return chern_plaq(states)


# ----------------------------------------------------- spin Chern (Prodan)
def _sector_states(occ_states, sz, dim):
    """Split the occupied subspace by the sign of ``P s_z P`` eigenvalues."""
    pszp = np.asarray(occ_states) @ np.asarray(sz) @ np.asarray(occ_states).conj().T
    pszp = 0.5 * (pszp + pszp.conj().T)
    vals, v = np.linalg.eigh(pszp)
    sectors = {}
    for name, sel in (("pos", vals > 0.0), ("neg", vals < 0.0)):
        n_sec = int(np.count_nonzero(sel))
        if n_sec == 0:
            sectors[name] = np.zeros((0, dim), complex)
            continue
        proj = v[:, sel] @ v[:, sel].conj().T      # in occupied space
        raw = proj @ occ_states                    # (n_occ, dim), rank n_sec
        _u, _s, vh = np.linalg.svd(raw, full_matrices=False)
        sectors[name] = vh[:n_sec]                 # orthonormal sector rows
    return sectors, vals


def spin_chern_states(model, Hfn, nk, n_occ, sz_fn, solver="static",
                      hw=0.0, n_harm=3):
    """Prodan spin Chern number ``C_s = (C_+ - C_-)/2``.

    ``sz_fn(k)`` returns the ``s_z`` Pauli matrix at k (dim x dim; for sambe
    the caller must already promote it to the extended basis).
    """
    kpts = mesh2d(nk)
    n1, n2 = int(nk[0]), int(nk[1])
    dim = None
    pos_mesh = [[None] * n1 for _ in range(n2)]
    neg_mesh = [[None] * n1 for _ in range(n2)]
    split_log = []
    for ik, k in enumerate(kpts):
        ev, vec, dim_ph, w = eigenpairs(model, Hfn, k, solver, hw, n_harm)
        dim = vec.shape[0]
        idx = occupied_index(ev, n_occ, w)
        occ = vec[:, idx].T
        sz = np.asarray(sz_fn(k), complex)
        if sz.shape != (dim, dim):
            sz = np.kron(np.eye(dim // dim_ph), sz)   # promote to sambe basis
        sectors, vals = _sector_states(occ, sz, dim)
        iy, ix = divmod(ik, n1)
        pos_mesh[iy][ix] = sectors["pos"]
        neg_mesh[iy][ix] = sectors["neg"]
        gap = (vals[vals > 0].min() if np.any(vals > 0) else 0.0) - \
              (vals[vals < 0].max() if np.any(vals < 0) else 0.0)
        split_log.append(gap)
    has_pos = all(pos_mesh[iy][ix].shape[0] > 0
                  for iy in range(n2) for ix in range(n1))
    has_neg = all(neg_mesh[iy][ix].shape[0] > 0
                  for iy in range(n2) for ix in range(n1))
    c_pos = chern_plaq(pos_mesh) if has_pos else float("nan")
    c_neg = chern_plaq(neg_mesh) if has_neg else float("nan")
    spin_gap = float(np.min(split_log))
    return dict(cs=(c_pos - c_neg) / 2.0, c_pos=c_pos, c_neg=c_neg,
                spin_gap=spin_gap)


# -------------------------------------------------------------- Kubo forms
def velocity_ops(Hfn, k, dk=DK):
    """Velocity matrices ``(vx, vy)`` from finite differences of H(k)."""
    k = np.asarray(k, float)
    ex = np.array([dk, 0.0, 0.0])
    ey = np.array([0.0, dk, 0.0])
    vx = (np.asarray(Hfn(k + ex)) - np.asarray(Hfn(k - ex))) / (2.0 * dk)
    vy = (np.asarray(Hfn(k + ey)) - np.asarray(Hfn(k - ey))) / (2.0 * dk)
    return vx, vy


def _kubo_sum(ev, vec, op_a, op_b, tol=1e-8):
    """Sum_n ... per band: -2 Im sum_{m!=n} A_nm B_mn / (E_n - E_m)^2.

    Near-degenerate pairs (|E_n - E_m| < ``tol``) are skipped: their 0/0
    contribution is gauge-ambiguous and measure-zero in the continuum, but
    produces NaN on finite meshes when bands cross accidentally.
    """
    a = vec.conj().T @ op_a @ vec
    b = vec.conj().T @ op_b @ vec
    delta = ev[:, None] - ev[None, :]
    close = np.abs(delta) < tol
    denom = delta ** 2
    denom[close] = 1.0
    prod = a * b.T
    prod[close] = 0.0
    return -2.0 * np.imag(prod / denom).sum(axis=1)


def berry_curvature_mesh(model, Hfn, nk, solver="static", hw=0.0,
                         n_harm=3):
    """``Omega_n(k)`` and the physical energies for every band on the mesh.

    Returns dict: ``omegas`` (nk, n_bands), ``energies`` (nk, n_bands),
    ``kpts``, ``nk``.
    """
    kpts = mesh2d(nk)
    omegas, energies = [], []
    for k in kpts:
        ev, vec, _, _, raw_ev = eigenpairs_full(model, Hfn, k, solver, hw,
                                                n_harm)
        vx, vy = velocity_ops(Hfn, k)
        # Kubo must use the eigenvalues whose eigenvectors these are.
        omegas.append(_kubo_sum(raw_ev, vec, vx, vy))
        energies.append(ev)          # Ebar: physical energy axis / occupations
    return dict(omegas=np.array(omegas), energies=np.array(energies),
                kpts=kpts, nk=(int(nk[0]), int(nk[1])))


def cumulative_conductivity(res, emin, emax, nE):
    """Cumulative BZ sums below E: ``sigma_xy(E)`` in e^2/h and per-band data.

    ``res`` is the output of :func:`berry_curvature_mesh`.  Returns
    ``(e_grid, c_of_e, omega_sum)`` where ``omega_sum = sum Omega dk/2pi``
    over the whole mesh (equals the total Chern number of all bands = 0).
    """
    n1, n2 = res["nk"]
    dk = 1.0 / (n1 * n2)
    e_grid = np.linspace(emin, emax, nE)
    c_of_e = np.zeros(nE)
    for j, e in enumerate(e_grid):
        sel = res["energies"] < e
        c_of_e[j] = res["omegas"][sel].sum() * dk / (2.0 * np.pi)
    return e_grid, c_of_e, res["omegas"].sum() * dk / (2.0 * np.pi)


def spin_curvature_mesh(model, Hfn, nk, sz_fn, solver="static", hw=0.0,
                        n_harm=3):
    """Spin Berry curvature ``Omega^S_n(k)`` (paper units: ``e/2pi``).

    Spin-current operator ``J_x^S = {v_x, s_z}/4`` with ``s_z`` in the
    (possibly extended) basis.
    """
    kpts = mesh2d(nk)
    omegas, energies = [], []
    for k in kpts:
        ev, vec, dim_ph, _w, raw_ev = eigenpairs_full(
            model, Hfn, k, solver, hw, n_harm)
        dim = vec.shape[0]
        sz = np.asarray(sz_fn(k), complex)
        if sz.shape != (dim, dim):
            sz = np.kron(np.eye(dim // dim_ph), sz)
        vx, vy = velocity_ops(Hfn, k)
        jx_s = (vx @ sz + sz @ vx) / 4.0
        omegas.append(_kubo_sum(raw_ev, vec, jx_s, vy))
        energies.append(ev)
    return dict(omegas=np.array(omegas), energies=np.array(energies),
                kpts=kpts, nk=(int(nk[0]), int(nk[1])))


# ------------------------------------------------------------------ bundle
def spin_operator_fn(cfg, model):
    """Spin operator ``spin_at_k(k) -> (3, dim, dim)`` or None.

    Uses :func:`floquet_soc.core.spin_operator.load_spin_for_model`; the
    analytic Pauli source (S = sigma/2, units hbar) is rescaled to Pauli
    scale (eigenvalues +-1) so spin Chern and SHC match the paper
    convention ``s_z = sigma_z``.
    """
    from ..core.spin_operator import (SpinInputError, MissingTransformError,
                                      load_spin_for_model)
    try:
        spin = load_spin_for_model(cfg, model)
    except (SpinInputError, MissingTransformError) as exc:
        raise TopologyError(f"spin operator unavailable: {exc}") from exc
    scale = 1.0
    if spin.get("basis") == "pauli":
        scale = 2.0        # S = sigma/2 -> sigma
    fn = spin.get("spin_at_k")
    if fn is None and spin.get("ops") is not None:
        ops = np.asarray(spin["ops"])
        fn = lambda k: ops          # noqa: E731  (k-independent Pauli)
    if fn is None:
        raise TopologyError(
            f"spin operator source {spin.get('basis')!r} provides no "
            f"spin_at_k function")
    # probe the shape once (Gamma): accept (n,n) or (3,n,n), then validate
    probe = np.asarray(fn(np.array([0.0, 0.0, 0.0])), complex)
    ndim3 = probe.ndim == 3 and probe.shape[0] == 3
    n_op = int(probe.shape[1]) if ndim3 else int(probe.shape[0])
    if n_op != model.nw:
        raise TopologyError(
            f"spin operator has dimension {n_op} but the model has "
            f"num_wann={model.nw}: spin Chern / SHC need the full "
            f"Wannier-basis s_z (a windowed/band-basis operator cannot be "
            f"used); provide a matching wannier90.spn transformation")

    def sz(k):
        op = np.asarray(fn(k), complex)
        if op.ndim == 3 and op.shape[0] == 3:
            op = op[2]              # s_z component of the vector operator
        return op * scale
    return sz, spin
