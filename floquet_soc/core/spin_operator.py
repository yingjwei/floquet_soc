# -*- coding: utf-8 -*-
"""Spin operators for Wannier/analytic models.

Two sources are supported:

1. ``pauli`` — exact spin-1/2 operators ``S_i = sigma_i / 2`` for analytic
   2-band models (Rashba, Dresselhaus, Kane-Mele, ...).  Benchmark-verified.

2. ``spn`` — spin matrices read from a VASP-produced ``wannier90.spn`` file.
   The VASP binary format is decoded here.  IMPORTANT: the file produced by
   ``vaspspn`` (header "Created from WAVECAR at ...") contains matrices in the
   *WAVECAR band basis* (num_bands x num_bands, typically > num_wann), NOT in
   the Wannier basis.  Rotating them into the Wannier basis requires the
   Wannier transformation matrices, from either
   ``wannier90.chk`` **or** ``seedname_u.mat`` (+ ``seedname_u_dis.mat``),
   together with ``wannier90.eig`` (see ``core.u_mat``).  If *neither* set is
   complete the framework refuses to guess (see ``MissingTransformError``).

Gauge-consistency rule
----------------------
A spin operator may only be combined with H(k) if both are expressed in the
same basis and the same k-point gauge.  ``load_spin_for_model`` enforces this
and records the decision in the returned metadata.
"""
from __future__ import annotations

import os
import struct

import numpy as np

SIGMA = np.array([[[0, 1], [1, 0]],
                  [[0, -1j], [1j, 0]],
                  [[1, 0], [0, -1]]], dtype=complex)
#: spin-1/2 operators S_i = sigma_i/2 (units of hbar)
SPIN_HALF = 0.5 * SIGMA


class SpinInputError(RuntimeError):
    pass


class MissingTransformError(RuntimeError):
    """Raised when spin matrices cannot be brought to the Wannier basis."""

    def __init__(self, message, missing_files=None):
        super().__init__(message)
        self.missing_files = list(missing_files or [])


# ------------------------------------------------------------------ helpers
def _is_hermitian(M, tol=1e-12):
    return float(np.max(np.abs(M - M.conj().T))) <= tol


def validate_spin_matrices(mats, label="spin"):
    """Numerical quality checks for a set of (nk,3,nb,nb) spin matrices.

    Returns a dict of metrics plus a list of (name, passed, detail) checks.
    Checks that must hold for *any* representation in an orthonormal basis:
      * Hermiticity;
      * real diagonal;
      * eigenvalues within [-1, 1] when matrices are Pauli-like (S=sigma/2
        would be [-0.5,0.5], but VASP .spn convention is Pauli = sigma).
    """
    mats = np.asarray(mats)
    if mats.ndim != 4 or mats.shape[1] != 3 or mats.shape[2] != mats.shape[3]:
        raise ValueError(f"{label}: expected (nk,3,n,n), got {mats.shape}")
    nk, _, nb, _ = mats.shape
    herm = max(float(np.max(np.abs(m - m.conj().T)))
               for m in mats.reshape(-1, nb, nb))
    diag_im = max(float(np.max(np.abs(np.imag(np.diag(m)))))
                  for m in mats.reshape(-1, nb, nb))
    eig_min, eig_max = np.inf, -np.inf
    trace_max = 0.0
    s2_lo, s2_hi = np.inf, -np.inf
    diag_norm_max = 0.0
    for ik in range(nk):
        S = mats[ik]
        for c in range(3):
            ev = np.linalg.eigvalsh(S[c])
            eig_min = min(eig_min, float(ev.min()))
            eig_max = max(eig_max, float(ev.max()))
            trace_max = max(trace_max, abs(float(np.trace(S[c]).real)))
        S2 = S[0] @ S[0] + S[1] @ S[1] + S[2] @ S[2]
        ev2 = np.linalg.eigvalsh(S2)
        s2_lo, s2_hi = min(s2_lo, float(ev2.min())), max(s2_hi, float(ev2.max()))
        pol = np.sqrt(sum(np.diag(S[c].real) ** 2 for c in range(3)))
        diag_norm_max = max(diag_norm_max, float(np.max(pol)))

    checks = [
        ("spin_hermiticity", herm < 1e-10,
         f"max|S-S^dag| = {herm:.2e} (tolerance 1e-10)"),
        ("spin_real_diagonal", diag_im < 1e-10,
         f"max|Im diag| = {diag_im:.2e} (tolerance 1e-10)"),
        ("spin_eigenvalue_bound", (eig_min >= -1.0 - 1e-3)
         and (eig_max <= 1.0 + 1e-3),
         f"eigenvalues in [{eig_min:+.3f},{eig_max:+.3f}], Pauli bound [-1,1]"),
        ("spin_diagonal_polarization_bound", diag_norm_max <= 1.0 + 1e-3,
         f"max |<sigma>_band| = {diag_norm_max:.3f} (Pauli bound 1)"),
    ]
    metrics = dict(hermiticity=herm, diag_imag=diag_im,
                   eig_min=float(eig_min), eig_max=float(eig_max),
                   trace_max=trace_max, S2_min=float(s2_lo),
                   S2_max=float(s2_hi), diag_pol_max=float(diag_norm_max),
                   num_bands=int(nb), num_kpts=int(nk))
    return metrics, checks


# ------------------------------------------------------------------ VASP spn
def read_vasp_spn(path: str) -> dict:
    """Decode the VASP/WAVECAR-derived binary ``wannier90.spn`` file.

    Layout (verified against the writer in
    wannier-berri/utils/vaspspn.py):

    * Fortran-unformatted record 0: 60-byte ASCII header;
    * record 1: int32 [num_bands, num_kpts];
    * one record per k point: 3*N*(N+1)/2 complex128 values, ordered as
      for m in range(N):
          for n in range(m+1):
              SX[n,m], SY[n,m], SZ[n,m]
      i.e. upper triangle (column major) with the 3 spin components
      interleaved.  Matrices are reconstructed as Hermitian.
    """
    with open(path, "rb") as f:

        def rec():
            raw = f.read(4)
            if len(raw) < 4:
                raise SpinInputError(f"{path}: truncated record header")
            n = struct.unpack("<i", raw)[0]
            if n < 0 or n > 10**9:
                raise SpinInputError(f"{path}: bad record length {n}")
            data = f.read(n)
            tail = f.read(4)
            if len(tail) != 4 or struct.unpack("<i", tail)[0] != n:
                raise SpinInputError(f"{path}: record length mismatch")
            return data

        header = rec().decode("ascii", "replace").strip()
        dims = rec()
        if len(dims) != 8:
            raise SpinInputError(f"{path}: expected 2 int32 in dims record")
        num_bands, num_kpts = struct.unpack("<ii", dims)
        tri = num_bands * (num_bands + 1) // 2
        expected = 16 * 3 * tri
        mats = np.empty((num_kpts, 3, num_bands, num_bands), dtype=complex)
        idx = [(i, j) for j in range(num_bands) for i in range(j + 1)]
        for ik in range(num_kpts):
            data = rec()
            if len(data) != expected:
                raise SpinInputError(
                    f"{path}: k-record {ik} has {len(data)} bytes, expected "
                    f"{expected} (=3*{num_bands}*{num_bands+1}/2*16)")
            vec = np.frombuffer(data, dtype=np.complex128).reshape(-1, 3)
            for c in range(3):
                M = np.zeros((num_bands, num_bands), dtype=complex)
                for k, (i, j) in enumerate(idx):
                    M[i, j] = vec[k, c]
                diag = np.diagonal(M).copy()
                M = M + M.conj().T - np.diag(np.diag(M).real)
                np.fill_diagonal(M, diag)     # Wannier90 keeps diag as written
                mats[ik, c] = M
    return dict(header=header, num_bands=num_bands, num_kpts=num_kpts,
                matrices=mats, path=path, format="vasp-binary-spn")


def read_formatted_spn(path: str) -> dict:
    """Read a *formatted* Wannier90 ``.spn`` file (``spn_formatted = .true.``).

    Format (Wannier90 ``conv_read_spn_fmt``): a header line, then
    ``num_bands num_kpts``, then for each k point, for m in 1..num_bands and
    n in 1..m, three complex numbers (Sx, Sy, Sz) for element (n,m).  The
    upper triangle is stored; the lower triangle is filled by conjugation.
    """
    with open(path, "r", encoding="ascii", errors="replace") as f:
        header = f.readline().rstrip()
        dims = f.readline().split()
        if len(dims) < 2:
            raise SpinInputError(f"{path}: cannot read 'num_bands num_kpts'")
        num_bands, num_kpts = int(dims[0]), int(dims[1])
        rest = f.read()
    vals = np.fromstring(rest, sep=" ")
    n_complex = len(vals) // 2
    tri = num_bands * (num_bands + 1) // 2
    if n_complex != 3 * tri * num_kpts:
        raise SpinInputError(
            f"{path}: expected {3 * tri * num_kpts} complex entries, found "
            f"{n_complex}; is this really a formatted spn file?")
    cplx = vals[: 2 * n_complex].reshape(-1, 2)
    cplx = cplx[:, 0] + 1j * cplx[:, 1]
    idx = [(i, j) for j in range(num_bands) for i in range(j + 1)]
    mats = np.zeros((num_kpts, 3, num_bands, num_bands), dtype=complex)
    k = 0
    for ik in range(num_kpts):
        for (i, j) in idx:
            for c in range(3):
                mats[ik, c, i, j] = cplx[k]
                k += 1
        for c in range(3):
            M = mats[ik, c]
            diag = np.diagonal(M).copy()
            M = M + M.conj().T - np.diag(np.diag(M).real)
            np.fill_diagonal(M, diag)         # keep diag exactly as written
            mats[ik, c] = M
    return dict(header=header, num_bands=num_bands, num_kpts=num_kpts,
                matrices=mats, path=path, format="formatted-spn")


def read_wannier_spn(path: str) -> dict:
    """Auto-detect and read either a formatted or a binary (VASP) spn file."""
    with open(path, "rb") as f:
        head = f.read(8)
    is_text = bool(head) and all(32 <= b < 127 or b in (9, 10, 13)
                                 for b in head)
    if is_text:
        return read_formatted_spn(path)
    return read_vasp_spn(path)


#: files that would allow rotating band-basis spin matrices into Wannier basis
TRANSFORM_CANDIDATES = ("wannier90.chk", "wannier90.u.mat",
                        "wannier90.u_dis.mat", "wannier90_u.mat",
                        "wannier90_u_dis.mat", "wannier90.amn",
                        "wannier90.mmn", "wannier90.eig", "wannier90.nnkp")

#: transformation slot -> accepted config keys / seedname file names
_TRANSFORM_SLOTS = ("chk", "eig", "u_mat", "u_dis_mat")

#: max |H_W(k) - H_model(k)| accepted when validating v(k) [eV]
#: (same tolerance the checkpoint route uses: ``h_tolerance=1e-3``)
H_TOLERANCE_EV = 1e-3

_LEGACY_TRANSFORM_NAMES = {
    "chk": ("wannier90.chk",),
    "eig": ("wannier90.eig",),
    "u_mat": ("wannier90_u.mat", "wannier90.u.mat"),
    "u_dis_mat": ("wannier90_u_dis.mat", "wannier90.u_dis.mat"),
}


def find_transform_files(spn_path: str) -> dict:
    d = os.path.dirname(os.path.abspath(spn_path)) or "."
    return {name: os.path.join(d, name) for name in TRANSFORM_CANDIDATES
            if os.path.exists(os.path.join(d, name))}


def seedname_from_spn(spn_path: str) -> str:
    """Wannier90 seedname of an ``.spn`` file, accepting ``/`` and ``\\``.

    Examples: ``wannier90.spn`` -> ``wannier90``; ``C:/data/Si.spn`` -> ``Si``.
    """
    raw = os.fspath(spn_path).replace("\\", "/")
    base = raw.rsplit("/", 1)[-1]
    stem, ext = os.path.splitext(base)
    return stem if ext.lower() == ".spn" else stem


def seedname_transform_names(seedname: str) -> dict:
    """File names wannier90 writes next to ``seedname.spn``."""
    s = str(seedname)
    return {
        "chk": (f"{s}.chk",),
        "eig": (f"{s}.eig",),
        # wannier90 writes 'seedname_u.mat'; the dotted spelling is accepted
        # because it appears in third-party tooling and in older configs
        "u_mat": (f"{s}_u.mat", f"{s}.u.mat"),
        "u_dis_mat": (f"{s}_u_dis.mat", f"{s}.u_dis.mat"),
    }


def resolve_transform_files(spn_path: str, spin_cfg: dict | None = None) -> dict:
    """Locate the files that rotate band-basis spin matrices into Wannier basis.

    Resolution order, per slot and first existing file wins:

    1. explicit config (``spin.chk``, ``spin.eig``, ``spin.u_mat``,
       ``spin.u_dis_mat``) — already absolute after ``load_config``;
    2. names derived from the spn seedname (``the reference spinor model.spn`` -> ``the reference spinor model.chk``,
       ``the reference spinor model.eig``, ``the reference spinor model_u.mat``, ``the reference spinor model_u_dis.mat``; ``wannier90.spn`` ->
       ``wannier90.chk``, ``wannier90_u.mat``, ...);
    3. the legacy ``wannier90.*`` names in the spn directory.

    Returns
    -------
    dict
        ``spn``, ``seedname``, ``directory``, ``files`` (slot -> path|None),
        ``sources`` (slot -> "config"|"seedname"|"wannier90"|None),
        ``candidates`` (slot -> every path tried, in order), ``missing`` (the
        preferred path of every slot that has no file), ``have`` (slot -> bool),
        ``can_chk`` (chk+eig present), ``can_u`` (u.mat+eig present).
    """
    spn_path = os.path.abspath(os.fspath(spn_path))
    d = os.path.dirname(spn_path) or "."
    seed = seedname_from_spn(spn_path)
    cfg = dict(spin_cfg or {})
    derived = seedname_transform_names(seed)

    files, sources, candidates = {}, {}, {}
    for slot in _TRANSFORM_SLOTS:
        cands = []
        explicit = cfg.get(slot)
        explicit = None if not explicit else os.path.abspath(
            os.path.expanduser(str(explicit)))
        if explicit:
            cands.append(explicit)
        cands += [os.path.join(d, n) for n in derived[slot]]
        cands += [os.path.join(d, n) for n in _LEGACY_TRANSFORM_NAMES[slot]]
        seen, ordered = set(), []
        for p in cands:
            if p not in seen:
                seen.add(p)
                ordered.append(p)
        candidates[slot] = ordered
        files[slot], sources[slot] = None, None
        derived_abs = {os.path.join(d, n) for n in derived[slot]}
        for i, p in enumerate(ordered):
            if not os.path.exists(p):
                continue
            files[slot] = p
            if explicit and i == 0:
                sources[slot] = "config"
            elif p in derived_abs:
                sources[slot] = "seedname"
            else:
                sources[slot] = "wannier90"
            break

    missing = [candidates[s][0] for s in _TRANSFORM_SLOTS if files[s] is None]
    return dict(spn=spn_path, seedname=seed, directory=d, files=files,
                sources=sources, candidates=candidates, missing=missing,
                have={s: files[s] is not None for s in _TRANSFORM_SLOTS},
                can_chk=bool(files["chk"] and files["eig"]),
                can_u=bool(files["u_mat"] and files["eig"]))


def _pauli_spin_at_k(_k=None):
    """``spin_at_k(k) -> S = sigma/2`` for a 2-band analytic model.

    The Pauli source has no k dependence, but every consumer
    (``run_points``, ``gauge_invariance_test``, ``compute_map``,
    ``dft_spin.compare``, ``soc_scan``) expects a *callable*.  Without this
    adapter those commands reported BLOCKED on analytic models while
    ``spin_static``/``pst``/``spin_floquet`` worked, and
    ``pst.gauge_invariance_test`` crashed calling an ndarray.
    """
    return SPIN_HALF


def load_spin_for_model(config: dict, model=None) -> dict:
    """Load spin operators for a model according to the material config.

    Returns dict:
        ops       (3,n,n) Pauli-spin operators (analytic) or None
        spn       parsed spn data (or None)
        basis     "pauli" | "wannier" | "vasp-bands"
        status    "ok" | "blocked"
        metadata  provenance/quality information
        checks    list of (name, passed, detail)
    Raises MissingTransformError when a rotation is required but the
    transformation files are absent.
    """
    spin_cfg = config.get("spin", {})
    source = spin_cfg.get("source", "pauli")
    checks = []
    if source == "pauli":
        nw_model = getattr(model, "nw", None)
        if nw_model is not None and nw_model != 2:
            raise SpinInputError(
                f"Pauli spin operators S=sigma/2 are only valid for 2-band "
                f"models; this model has nw={nw_model}. Provide wannier90.spn "
                f"+ .chk/.eig for a material spin operator.")
        return dict(ops=SPIN_HALF, spin_at_k=_pauli_spin_at_k, spn=None,
                    basis="pauli", status="ok",
                    metadata=dict(source="analytic Pauli matrices S=sigma/2",
                                  units="hbar"),
                    checks=[("spin_operator_source_pauli", True,
                             "analytic spin-1/2 operators S=sigma/2")])
    if source != "spn":
        raise SpinInputError(f"unknown spin source {source!r}")

    spn_path = spin_cfg.get("file")
    if not spn_path or not os.path.exists(spn_path):
        raise SpinInputError(f"spin source 'spn' but file not found: {spn_path}")
    spn = read_wannier_spn(spn_path)
    metrics, spin_checks = validate_spin_matrices(spn["matrices"],
                                                  label=os.path.basename(spn_path))
    checks.extend(spin_checks)
    nw = getattr(model, "nw", config.get("num_wann"))
    basis = "vasp-bands" if (nw is None or spn["num_bands"] != nw) else "wannier"
    metadata = dict(source=os.path.basename(spn_path), format=spn["format"],
                    header=spn["header"], num_bands=spn["num_bands"],
                    num_kpts=spn["num_kpts"], num_wann=nw, basis=basis,
                    metrics=metrics, units="Pauli (eigenvalue bound 1)")

    if basis == "wannier":
        # unlikely for VASP files (num_bands==num_wann); accept with warning
        checks.append(("spin_basis_matches_wannier", True,
                       "num_bands == num_wann; still verify gauge manually"))
        return dict(ops=None, spn=spn, basis="wannier", status="ok",
                    metadata=metadata, checks=checks)

    # ---- rotation to the Wannier basis: v(k) from .chk, or from
    #      _u.mat (+_u_dis.mat) when no checkpoint was written
    res = resolve_transform_files(spn_path, spin_cfg)
    files = res["files"]

    if res["can_chk"]:
        chk_path, eig_path = files["chk"], files["eig"]
        from .spin_wannier import (build_wannier_spin_operator,
                                   WannierSpinOperatorError)
        try:
            op, info = build_wannier_spin_operator(spn_path, chk_path,
                                                   eig_path, model=model)
        except WannierSpinOperatorError as exc:
            raise SpinInputError(
                f"spin-operator rotation failed: {exc}") from exc
        checks.extend(info["checks"])
        metadata = dict(source=os.path.basename(spn_path),
                        format=spn["format"], header=spn["header"],
                        num_bands=spn["num_bands"], num_kpts=spn["num_kpts"],
                        num_wann=nw, basis="wannier",
                        transform=os.path.basename(chk_path),
                        v_source="chk",
                        eig=os.path.basename(eig_path),
                        seedname=res["seedname"],
                        transform_resolution=dict(res["sources"]),
                        h_consistency_ev=(None if info["h_consistency"] is None
                                          else info["h_consistency"]["max_H_diff"]),
                        metrics=info["metrics"],
                        spn_quality=info["metrics"],
                        units="Pauli (eigenvalue bound 1)")
        return dict(ops=None, spin_at_k=op.at, spin_operator=op, spn=spn,
                    basis="wannier", status="ok", metadata=metadata,
                    checks=checks)

    if res["can_u"]:
        op, metadata = _spin_operator_from_u_mat(
            spn, spn_path, model, nw, files, res, checks, metrics)
        return dict(ops=None, spin_at_k=op.at, spin_operator=op, spn=spn,
                    basis="wannier", status="ok", metadata=metadata,
                    checks=checks)

    # ---- nothing usable: name the files that are actually missing
    found_u = [p for p in (res["candidates"]["u_mat"]
                           + res["candidates"]["u_dis_mat"])
               if os.path.exists(p)]
    msg = (
        f"{os.path.basename(spn_path)} has {spn['num_bands']} bands but the "
        f"Wannier model has num_wann={nw}: the spin matrices are in the WAVECAR "
        f"band basis, not the Wannier basis. Rotation requires either "
        f"(.chk + .eig) or (_u.mat [+ _u_dis.mat] + .eig), resolved from the "
        f"config (spin.chk/spin.eig/spin.u_mat/spin.u_dis_mat), then from the "
        f"seedname '{res['seedname']}' next to the spn file, then from the "
        f"legacy wannier90.* names. Missing: {', '.join(res['missing'])}")
    if found_u:
        msg += ("; U-matrix files present ("
                + ", ".join(os.path.basename(p) for p in found_u)
                + ") but there is no .eig file to reconstruct H(k)")
    raise MissingTransformError(msg, missing_files=res["missing"])


def _spin_operator_from_u_mat(spn, spn_path, model, nw, files, res, checks,
                              metrics, h_tolerance=H_TOLERANCE_EV):
    """Rotate band-basis spin matrices with v(k) rebuilt from ``_u.mat``.

    ``v(k)`` is assembled exactly as :func:`core.chk.build_v_matrix` would from
    a checkpoint, then validated by requiring
    ``H_W(k) = v† diag(eig) v ≈ H_model(k)`` on the mesh (``h_tolerance`` eV),
    which simultaneously tests k ordering, Bloch gauge and the outer window.
    The window decision is taken from ``dis_win_min/max`` in the model's ``win``
    (``infer_window``) and recorded in ``metadata["window"]``; it is never
    guessed.

    Returns ``(WannierSpinOperator, metadata)``.  Raises
    :class:`SpinInputError` (as the checkpoint route does) when the inputs are
    incomplete or numerically inconsistent.
    """
    from .chk import hamiltonian_consistency, read_eig
    from .spin_wannier import (WannierSpinOperator, WannierSpinOperatorError,
                               rotate_spin_to_wannier)
    from .u_mat import (UMatError, build_v_matrix_from_u, infer_window,
                        read_u_mat, u_mat_checks)

    u_path, eig_path, ud_path = files["u_mat"], files["eig"], files["u_dis_mat"]
    try:
        u = read_u_mat(u_path)
        ud = read_u_mat(ud_path) if ud_path else None
    except UMatError as exc:
        raise SpinInputError(
            f"cannot read the Wannier U matrices: {exc}") from exc
    eig = np.asarray(read_eig(eig_path), float)
    nk, nw_u = int(u["nk"]), int(u["nw"])
    if eig.shape[0] != nk:
        raise SpinInputError(
            f"k-point count mismatch: {u_path} has {nk} k points, {eig_path} "
            f"has {eig.shape[0]}; not the same run")
    nb = int(eig.shape[1])
    if ud is None and nb != nw:
        raise SpinInputError(
            f"{eig_path} has num_bands={nb} but {u_path} is a dense "
            f"{nw} x {nw} matrix: the disentangling _u_dis.mat is missing, so "
            f"v(k) cannot be assembled")
    if nw_u != nw:
        raise SpinInputError(
            f"{u_path} has num_wann={nw_u} but this model has num_wann={nw}")

    win = dict(getattr(model, "win", None) or {}) if model is not None else {}
    kpts, ngrid = win.get("kpoints"), win.get("mp_grid")
    if kpts is None or ngrid is None:
        raise SpinInputError(
            "the _u.mat rotation needs the DFT k mesh, which comes from the "
            "model built with its .win (mp_grid + kpoints) or from a .chk; "
            "neither is available here, and the mesh is not guessed")
    kpts = np.asarray(kpts, float)
    ngrid = np.asarray(ngrid, int).reshape(-1)
    if len(kpts) != nk:
        raise SpinInputError(
            f"k-point count mismatch: {u_path} has {nk} k points, the model "
            f"mesh has {len(kpts)}")
    kmesh_source = win.get("source") or "model k mesh (win/chk metadata)"

    window_info = None
    lwindow = ndimwin = None
    if win.get("dis_win_min") is not None and win.get("dis_win_max") is not None:
        window_info = infer_window(win, eig)
        if window_info["status"] != "OK":
            raise SpinInputError(
                f"window inference from the .win failed: "
                f"{window_info['reason']}")
        lwindow, ndimwin = window_info["lwindow"], window_info["ndimwin"]
        window_desc = "from .win " + window_info["source"]
    elif ud is not None and int(ud["nb"]) > nw:
        raise SpinInputError(
            f"{os.path.basename(ud_path)} has num_bands={int(ud['nb'])} > "
            f"num_wann={nw}, but the model's .win carries no "
            f"dis_win_min/dis_win_max: the disentangling window is unknown and "
            f"v(k) cannot be assembled (the window is never guessed)")
    else:
        window_desc = (f"dense: no u_dis and no dis_win in the model .win "
                       f"(num_bands={nb}, num_wann={nw})")

    try:
        v = build_v_matrix_from_u(u, ud, lwindow=lwindow, ndimwin=ndimwin)
    except UMatError as exc:
        raise SpinInputError(
            f"cannot assemble v(k) from the U matrices: {exc}") from exc
    if v.shape != (nk, nb, nw):
        raise SpinInputError(
            f"v(k) has shape {v.shape}, expected "
            f"(num_kpts, num_bands, num_wann) = ({nk}, {nb}, {nw}); the "
            f"u.mat / u_dis.mat / eig files are not from the same run")

    hc = None
    if model is not None:
        hc = hamiltonian_consistency(
            dict(v_matrix=v, num_kpts=nk, kpt_red=kpts), eig, model)
        if hc["max_H_diff"] > h_tolerance:
            raise SpinInputError(
                f"spin-operator rotation failed: v(k) rebuilt from "
                f"{os.path.basename(u_path)} does not reproduce the Wannier "
                f"Hamiltonian: max|H_W - H_model| = {hc['max_H_diff']:.2e} eV > "
                f"{h_tolerance:g} eV over {nk} k points; the k ordering, the "
                f"Bloch gauge or the window (lwindow/ndimwin) may be "
                f"inconsistent with the model")
    try:
        Sw = rotate_spin_to_wannier(spn, {"v_matrix": v})
        interp = None
        if getattr(model, "Rlist", None) is not None:
            interp = (np.asarray(model.Rlist, int),
                      np.asarray(model.ndegen, int))
        op = WannierSpinOperator(
            kpts, ngrid, Sw,
            lattice=None if model is None else getattr(model, "lattice", None),
            interpolation_set=interp, ws_model=model)
    except WannierSpinOperatorError as exc:
        raise SpinInputError(f"spin-operator rotation failed: {exc}") from exc

    checks.extend(op.checks())
    uchecks = u_mat_checks(u, ud, lwindow=lwindow, ndimwin=ndimwin)
    checks.extend(uchecks["checks"])
    if hc is not None:
        checks.append(("u_mat_hamiltonian_consistency",
                       hc["max_H_diff"] <= h_tolerance,
                       f"max|H_W - H_model| = {hc['max_H_diff']:.2e} eV "
                       f"(tol {h_tolerance:g} eV over {nk} k points)"))

    metadata = dict(
        source=os.path.basename(spn_path), format=spn["format"],
        header=spn["header"], num_bands=spn["num_bands"],
        num_kpts=spn["num_kpts"], num_wann=nw, basis="wannier",
        transform=os.path.basename(u_path),
        v_source=("u_mat+u_dis" if ud is not None else "u_mat"),
        u_mat=os.path.basename(u_path),
        u_dis_mat=None if ud_path is None else os.path.basename(ud_path),
        eig=os.path.basename(eig_path),
        seedname=res["seedname"],
        window=window_desc,
        kmesh_source=kmesh_source,
        num_bands_eig=nb,
        transform_resolution=dict(res["sources"]),
        h_consistency_ev=(None if hc is None else hc["max_H_diff"]),
        metrics=metrics, spn_quality=metrics,
        units="Pauli (eigenvalue bound 1)",
        u_mat_checks={k: v for k, v in uchecks.items() if k != "checks"})
    return op, metadata


def spin_texture_from_spn(spn: dict, k_indices=None) -> np.ndarray:
    """Diagonal spin polarization per band from spn matrices, (nk,nb,3).

    Valid only if the spn matrices are in the same basis as the band
    eigenstates used for interpretation; here only meaningful for the VASP
    band basis (it is the spin expectation of each WAVECAR band).
    """
    mats = spn["matrices"]
    nk, _, nb, _ = mats.shape
    if k_indices is not None:
        mats = mats[np.asarray(k_indices)]
        nk = mats.shape[0]
    tex = np.empty((nk, nb, 3))
    for ik in range(nk):
        for c in range(3):
            tex[ik, :, c] = np.real(np.diag(mats[ik, c]))
    return tex
