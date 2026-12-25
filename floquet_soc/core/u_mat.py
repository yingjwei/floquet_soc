# -*- coding: utf-8 -*-
"""Wannier90 ``seedname_u.mat`` / ``seedname_u_dis.mat`` readers.

Why this module exists
----------------------
A ``.spn`` file produced by VASP (``vaspspn``) carries spin matrices in the
WAVECAR *band* basis.  Rotating them into the Wannier basis needs the Wannier
transformation ``v(k)``.  ``wannier90.chk`` is one source of ``v``; the pair
``seedname_u.mat`` + ``seedname_u_dis.mat`` is the other, and it is the only
source left when a run kept ``write_u_matrices = .true.`` output but not the
checkpoint.  Until this module existed the framework refused the ``.u.mat``
route outright (``docs/PHASE_A_ACCEPTANCE.md`` §4, row
``.u.mat/.u_dis.mat 兼容 = GAP``).

Conventions (identical to :mod:`floquet_soc.core.chk`)
-----------------------------------------------------
* ``U``     : ``(num_kpts, num_wann, num_wann)`` — square, unitary;
* ``u_dis`` : ``(num_kpts, num_wann, num_bands)`` — truncated, ``num_bands >=
  num_wann``, its rows are orthonormal (an isometry, not a unitary);
* both are returned in *file order*; the band-major view used by the algebra
  is ``mats.swapaxes(1, 2)`` — exactly what :func:`core.chk.read_chk` does to
  ``u_matrix`` / ``u_matrix_opt``, so

      v[ik][lwindow[ik], :] = u_dis[ik][:ndimwin[ik], :] @ U[ik]

  reproduces :func:`core.chk.build_v_matrix` element for element.

Format support — and what is *not* verified
-------------------------------------------
wannier90 writes these files either **unformatted** (Fortran sequential
records, little endian) or **formatted**; both are accepted here.  No real
``seedname_u.mat`` ships with this repository (the the spinor benchmark model, the Janus benchmark and PT materials
only carry ``.chk``), so the byte-level layout cannot be cross-checked against
a genuine file.  Instead of guessing one layout and producing plausible-looking
wrong numbers, the reader *probes* a small, documented set of header variants
and accepts only the one whose implied element count equals the number of
values actually present:

unformatted
    V1  one 12-byte record ``(num_kpts, num_wann, num_bands)``   [primary]
    V2  three 4-byte records ``num_kpts``, ``num_wann``, ``num_bands``
    V3  one 4-byte record ``num_kpts``; ``num_wann = num_bands`` solved from
        the data size (square ``U`` only)
formatted
    V1  header line/tokens ``num_kpts num_wann num_bands``       [primary]
    V2  ``num_kpts num_wann`` with ``num_bands = num_wann`` (square ``U``)
    V3  ``num_kpts`` alone, ``num_wann = num_bands`` solved (square ``U``)

Data: ``num_kpts * num_wann * num_bands`` complex values, ``(re, im)`` pairs,
in file order, either as one record or as ``num_kpts`` records per k point
(unformatted) or a free token stream (formatted).  Anything else raises
:class:`UMatError` with the file path, the expected and the actual count, and
the header interpretations that were tried — never a silently misread matrix.

Formatted extras: ``D``/``d`` Fortran exponents, ``#`` and ``!`` comments, and
blank lines are all accepted.
"""
from __future__ import annotations

import os
import re
import warnings

import numpy as np

from .chk import FortranFileR, read_eig


class UMatError(RuntimeError):
    """A ``_u.mat`` / ``_u_dis.mat`` file that cannot be trusted as read."""


_INT_RE = re.compile(r"^[+-]?\d+$")


# ------------------------------------------------------------------ helpers
def _kind_from_path(path: str, kind: str | None) -> str:
    """``u`` or ``u_dis``: from an explicit ``kind`` or the wannier90 file name."""
    if kind in ("u", "u_dis"):
        return kind
    name = os.path.basename(path).lower()
    if name.endswith(("_u_dis.mat", ".u_dis.mat")):
        return "u_dis"
    if name.endswith(("_u.mat", ".u.mat")):
        return "u"
    raise UMatError(
        f"{path}: cannot tell a U matrix from a u_dis matrix by name; expected "
        f"'seedname_u.mat' / 'seedname_u_dis.mat' (wannier90 naming) or an "
        f"explicit kind='u'|'u_dis'")


def _fortran_float(tok: str, path: str) -> float:
    """Parse a Fortran real (``1.0D-3``, ``.5``, ``-2.1e+00``)."""
    try:
        return float(str(tok).replace("D", "E").replace("d", "e"))
    except (TypeError, ValueError):
        raise UMatError(f"{path}: cannot parse {tok!r} as a real number")


def _floats(tokens, path: str) -> np.ndarray:
    """Fast path for plain decimal tokens, Fortran-``D`` fallback otherwise."""
    try:
        return np.asarray(tokens, dtype=float)
    except (TypeError, ValueError):
        return np.array([_fortran_float(t, path) for t in tokens], dtype=float)


def _strip_comment(line: str) -> str:
    for i, ch in enumerate(line):
        if ch in "#!":
            return line[:i]
    return line


def _looks_formatted(path: str) -> bool:
    """Text detection: the first 512 bytes are all printable (spec'd rule)."""
    if os.path.getsize(path) == 0:
        raise UMatError(f"{path}: empty file (no u.mat content)")
    with open(path, "rb") as f:
        head = f.read(512)
    return all(b in (9, 10, 13) or 32 <= b < 127 for b in head)


def _fit_dims(cand: dict, n_values: int, path: str) -> dict:
    """Check one header candidate against the number of complex values found."""
    nk, nw, nb, how = cand["nk"], cand["nw"], cand["nb"], cand["how"]
    if nk is None or nk <= 0:
        raise UMatError(f"{path}: header variant '{how}' gives num_kpts={nk}")
    if nw is None and nb is None:
        # square U with only num_kpts in the header: solve num_wann
        if n_values % nk:
            raise UMatError(
                f"{path}: header variant '{how}': {n_values} complex values "
                f"are not divisible by num_kpts={nk}")
        per_k = n_values // nk
        root = int(round(per_k ** 0.5))
        if root * root != per_k:
            raise UMatError(
                f"{path}: header variant '{how}': {per_k} values per k point "
                f"is not a perfect square, so a square U matrix cannot be "
                f"reconstructed from the data size")
        nw = nb = root
    elif nb is None:
        nb = nw
    if nw <= 0 or nb <= 0:
        raise UMatError(
            f"{path}: header variant '{how}' gives num_wann={nw}, "
            f"num_bands={nb}")
    need = nk * nw * nb
    if need != n_values:
        raise UMatError(
            f"{path}: header variant '{how}' (num_kpts={nk}, num_wann={nw}, "
            f"num_bands={nb}) expects {need} complex values, file holds "
            f"{n_values}")
    return dict(nk=int(nk), nw=int(nw), nb=int(nb), how=how)


def _from_flat(flat: np.ndarray, dims: dict) -> np.ndarray:
    """(re, im) pairs -> complex array shaped ``(nk, nw, nb)`` in file order."""
    if flat.size % 2:
        raise UMatError(f"internal: odd number of reals ({flat.size})")
    cplx = flat[0::2] + 1j * flat[1::2]
    return cplx.reshape((dims["nk"], dims["nw"], dims["nb"]))


# ------------------------------------------------------------------ readers
def _read_formatted(path: str, kind: str):
    with open(path, "rb") as f:
        raw = f.read()
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise UMatError(f"{path}: detected as formatted but is not pure ASCII")
    tokens = []
    for line in text.splitlines():
        tokens.extend(_strip_comment(line).split())
    if not tokens:
        raise UMatError(f"{path}: formatted u.mat contains no numbers")

    n_int = 0
    for tok in tokens:
        if _INT_RE.match(tok):
            n_int += 1
        else:
            break
    # The header must be the *whole* leading run of integer tokens.  Using
    # fewer would swallow a header integer into the data and "match" by
    # accident (a 3-int header would look like a 1-int header plus one extra
    # value), which is exactly the silent misread this reader exists to avoid.
    cands = []
    if n_int >= 3:
        cands.append(dict(nk=int(tokens[0]), nw=int(tokens[1]),
                          nb=int(tokens[2]), n_hdr=3,
                          how="V1 formatted header 'num_kpts num_wann "
                              "num_bands'"))
    elif n_int == 2 and kind == "u":
        cands.append(dict(nk=int(tokens[0]), nw=int(tokens[1]), nb=None,
                          n_hdr=2,
                          how="V2 formatted header 'num_kpts num_wann'"))
    elif n_int == 1 and kind == "u":
        cands.append(dict(nk=int(tokens[0]), nw=None, nb=None, n_hdr=1,
                          how="V3 formatted header 'num_kpts' only"))
    if not cands:
        raise UMatError(
            f"{path}: formatted u.mat starts with {n_int} integer token(s); "
            f"expected the wannier90 header 'num_kpts num_wann num_bands'"
            + ("" if kind == "u_dis" else
               " (a square U may also start with 'num_kpts num_wann' or with "
               "num_kpts alone)"))

    errors = []
    for cand in cands:
        body = tokens[cand["n_hdr"]:]
        if len(body) % 2:
            errors.append(
                f"{cand['how']}: odd number of real values ({len(body)}), so "
                f"the (re, im) pairing is broken")
            continue
        n_values = len(body) // 2
        try:
            dims = _fit_dims(cand, n_values, path)
        except UMatError as exc:
            errors.append(str(exc))
            continue
        flat = _floats(body, path)
        return dims, _from_flat(flat, dims), "formatted"
    raise UMatError(
        f"{path}: no accepted formatted-header variant matches the data "
        f"({len(tokens)} tokens): " + ("; ".join(errors) or "no variant"))


def _read_unformatted(path: str, kind: str):
    F = FortranFileR(path)
    try:
        recs = []
        while True:
            try:
                recs.append(F.record())
            except EOFError:
                break
    except Exception as exc:                      # bad record headers
        raise UMatError(f"{path}: cannot read the Fortran records: {exc}")
    finally:
        F.close()
    if not recs:
        raise UMatError(f"{path}: unformatted u.mat contains no records")

    def _ints(buf):
        return [int(x) for x in np.frombuffer(buf, dtype="<i4")]

    cands = []
    first = recs[0]
    if len(first) == 12:
        nk, nw, nb = _ints(first)
        cands.append(dict(nk=nk, nw=nw, nb=nb, n_hdr=1,
                          how="V1 single 12-byte header record "
                              "(num_kpts, num_wann, num_bands)"))
    if len(recs) >= 3 and all(len(r) == 4 for r in recs[:3]):
        nk, nw, nb = (_ints(r)[0] for r in recs[:3])
        cands.append(dict(nk=nk, nw=nw, nb=nb, n_hdr=3,
                          how="V2 three 4-byte header records "
                              "(num_kpts, num_wann, num_bands)"))
    if len(first) == 4 and kind == "u":
        nk = _ints(first)[0]
        cands.append(dict(nk=nk, nw=None, nb=None, n_hdr=1,
                          how="V3 single 4-byte header record 'num_kpts' only"))

    errors = []
    for cand in cands:
        data = b"".join(recs[cand["n_hdr"]:])
        if len(data) % 16:
            errors.append(
                f"{cand['how']}: {len(data)} data bytes are not a whole number "
                f"of complex128 values (multiple of 16)")
            continue
        n_values = len(data) // 16
        try:
            dims = _fit_dims(cand, n_values, path)
        except UMatError as exc:
            errors.append(str(exc))
            continue
        nrec = len(recs) - cand["n_hdr"]
        if nrec not in (1, dims["nk"]):
            errors.append(
                f"{cand['how']}: {nrec} data records for {dims['nk']} k points "
                f"(expected 1 concatenated record or one record per k)")
            continue
        per_k = 16 * dims["nw"] * dims["nb"]
        if nrec == dims["nk"] and any(len(r) != per_k
                                      for r in recs[cand["n_hdr"]:]):
            errors.append(
                f"{cand['how']}: per-k records are not all {per_k} bytes "
                f"(num_wann*num_bands complex values)")
            continue
        flat = np.frombuffer(data, dtype="<f8")
        return dims, _from_flat(flat, dims), "unformatted"
    raise UMatError(
        f"{path}: no accepted unformatted-header variant matches the record "
        f"structure ({len(recs)} records, first {len(first)} bytes): "
        + ("; ".join(errors) or "no variant"))


def read_u_mat(path: str, kind: str | None = None) -> dict:
    """Parse ``seedname_u.mat`` (``kind='u'``) or ``seedname_u_dis.mat``.

    Parameters
    ----------
    path : str
        File to read.  ``kind`` is inferred from the name (``*_u.mat`` ->
        ``'u'``, ``*_u_dis.mat`` -> ``'u_dis'``) unless given explicitly.
    kind : {'u', 'u_dis', None}
        Matrix family; needed only for files whose names do not follow the
        wannier90 convention.

    Returns
    -------
    dict with
        path, kind, nk, nw, nb, mats, format, header, n_values,
        mats_orientation
    where ``mats`` has shape ``(nk, nw, nb)`` in *file order* (for ``'u'``
    ``nb == nw``).  The band-major view used by the algebra is
    ``mats.swapaxes(1, 2)``; see :func:`build_v_matrix_from_u`.

    Raises
    ------
    UMatError
        Missing file, undecidable kind, undecidable shape, or an element count
        that contradicts every accepted header variant (message carries the
        file path, the expected and actual counts).
    """
    path = os.path.abspath(os.fspath(path))
    if not os.path.exists(path):
        raise UMatError(f"{path}: u.mat/u_dis.mat file not found")
    kind = _kind_from_path(path, kind)
    if _looks_formatted(path):
        dims, mats, fmt = _read_formatted(path, kind)
    else:
        dims, mats, fmt = _read_unformatted(path, kind)

    nk, nw, nb = dims["nk"], dims["nw"], dims["nb"]
    if kind == "u" and nb != nw:
        raise UMatError(
            f"{path}: read as {nw} x {nb} per k point, but U must be square "
            f"(num_wann x num_wann); this looks like a u_dis matrix - pass "
            f"kind='u_dis'")
    if kind == "u_dis" and nb < nw:
        raise UMatError(
            f"{path}: u_dis is {nw} x {nb} (num_wann x num_bands), expected "
            f"num_bands >= num_wann")
    if not np.all(np.isfinite(mats.real)) or not np.all(np.isfinite(mats.imag)):
        raise UMatError(
            f"{path}: matrix contains non-finite values (NaN/Inf) - the file "
            f"is truncated or the shape guess is wrong")

    return dict(path=path, kind=kind, nk=int(nk), nw=int(nw), nb=int(nb),
                mats=np.ascontiguousarray(mats, dtype=complex), format=fmt,
                header=dims["how"], n_values=int(nk * nw * nb),
                mats_orientation=(
                    "file order (nk, nw, nb); band-major algebra view = "
                    "mats.swapaxes(1, 2), as in core.chk.read_chk"))


# ------------------------------------------------------------------ algebra
def build_v_matrix_from_u(u: dict, u_dis: dict | None = None,
                          lwindow=None, ndimwin=None) -> np.ndarray:
    """``v_{m,n}(k)`` from ``U`` (+``u_dis``), shape ``(nk, num_bands, num_wann)``.

    Identical bookkeeping to :func:`core.chk.build_v_matrix`:

    * no ``u_dis`` (or a dense window): ``v[ik] = U[ik]``; this needs
      ``num_bands == num_wann`` and is refused otherwise, because a truncated
      ``U`` cannot be completed without the disentangling window;
    * ``u_dis`` + ``lwindow``/``ndimwin``:
      ``v[ik][lwindow[ik], :] = u_dis_bm[ik][:ndimwin[ik], :] @ U_bm[ik]``
      with the band-major views ``mats.swapaxes(1, 2)``;
    * ``u_dis`` and no window: treated as dense and therefore requires
      ``num_bands == num_wann``; a larger ``num_bands`` raises
      :class:`UMatError` naming the missing ``.win`` information
      (``dis_win_min/max``, ``dis_froz_min/max``) - the window is never
      guessed.

    The outer window must be contiguous; a non-contiguous window raises
    (``u_dis`` row *i* can only be mapped onto the *i*-th window state).  An
    offset window that starts above the lowest band is accepted with the same
    row mapping as :func:`core.chk.build_v_matrix` — u_dis rows are the window
    states in energy order — and emits a ``RuntimeWarning`` because the
    verified checkpoint data cannot distinguish that from a band-index reading
    (its window starts at band 0).  ``u_mat_checks`` reports the same fact as
    ``window_starts_at_lowest_band`` rather than calling it a PASS.

    Parameters
    ----------
    u : dict
        Output of :func:`read_u_mat` with ``kind='u'``.
    u_dis : dict or None
        Output of :func:`read_u_mat` with ``kind='u_dis'``.
    lwindow : (nk, num_bands) bool, optional
        Band inside the outer window, wannier90 ``lwindow``.
    ndimwin : (nk,) int, optional
        Number of bands in the window.  Must equal ``lwindow.sum(axis=1)``
        (the checkpoint invariant); passed alone it is rejected.
    """
    if not isinstance(u, dict) or "mats" not in u:
        raise UMatError("build_v_matrix_from_u: u must be a read_u_mat() dict")
    if u.get("kind", "u") != "u":
        raise UMatError(
            f"{u.get('path', '<u>')}: expected a U matrix (kind='u'), got "
            f"kind={u.get('kind')!r}")
    nk, nw = int(u["nk"]), int(u["nw"])
    U = np.asarray(u["mats"], dtype=complex).swapaxes(1, 2)      # (nk,nw,nw)
    if nw != int(u["nb"]):
        raise UMatError(
            f"{u['path']}: U is not square ({nw} x {u['nb']} per k point); a "
            f"Wannier transformation matrix must be num_wann x num_wann")

    if u_dis is None:
        if lwindow is not None:
            lw = np.asarray(lwindow, dtype=bool)
            if lw.ndim != 2 or lw.shape[0] != nk:
                raise UMatError(
                    f"lwindow has shape {lw.shape}, expected ({nk}, num_bands)")
            if not np.all(lw):
                raise UMatError(
                    "a dense U matrix cannot fill a window that excludes "
                    "bands; provide the matching name_u_dis.mat")
        return U.copy()

    if u_dis.get("kind") != "u_dis":
        raise UMatError(
            f"{u_dis.get('path', '<u_dis>')}: expected kind='u_dis', got "
            f"{u_dis.get('kind')!r}")
    if int(u_dis["nk"]) != nk:
        raise UMatError(
            f"k-point count mismatch: U has {nk}, u_dis has {u_dis['nk']} "
            f"({u['path']} vs {u_dis['path']})")
    if int(u_dis["nw"]) != nw:
        raise UMatError(
            f"num_wann mismatch: U has {nw}, u_dis has {u_dis['nw']} "
            f"({u['path']} vs {u_dis['path']})")
    nb = int(u_dis["nb"])
    UD = np.asarray(u_dis["mats"], dtype=complex).swapaxes(1, 2)  # (nk,nb,nw)

    if lwindow is None and ndimwin is None:
        if nb != nw:
            raise UMatError(
                f"{u_dis['path']}: u_dis has num_bands={nb} > num_wann={nw}, "
                f"so the disentangling window is required: pass lwindow/"
                f"ndimwin, or build the window from the .win input with "
                f"dis_win_min/dis_win_max/dis_froz_min/dis_froz_max "
                f"(see infer_window). The window is not guessed.")
        v = np.empty((nk, nb, nw), dtype=complex)
        for ik in range(nk):
            v[ik] = UD[ik] @ U[ik]
        return v

    if lwindow is None:
        raise UMatError(
            "ndimwin was given without lwindow: which bands enter v(k) is "
            "only known from lwindow")
    lw = np.asarray(lwindow, dtype=bool)
    if lw.shape != (nk, nb):
        raise UMatError(
            f"lwindow has shape {lw.shape}, expected (num_kpts, num_bands) = "
            f"({nk}, {nb}) from {u_dis['path']}")
    nd = (np.asarray(ndimwin, dtype=int).reshape(-1) if ndimwin is not None
          else lw.sum(axis=1).astype(int))
    if nd.shape != (nk,):
        raise UMatError(f"ndimwin has shape {nd.shape}, expected ({nk},)")

    v = np.zeros((nk, nb, nw), dtype=complex)
    warned_offset = False
    for ik in range(nk):
        nwin = int(nd[ik])
        if not 0 <= nwin <= nb:
            raise UMatError(
                f"ndimwin[{ik}] = {nwin} outside [0, num_bands={nb}]")
        if int(lw[ik].sum()) != nwin:
            raise UMatError(
                f"window bookkeeping inconsistent at k index {ik}: "
                f"sum(lwindow) = {int(lw[ik].sum())} != ndimwin = {nwin} "
                f"(the checkpoint invariant is sum(lwindow) == ndimwin)")
        idx = np.where(lw[ik])[0]
        if len(idx) and idx[-1] - idx[0] + 1 != len(idx):
            raise UMatError(
                f"outer window at k index {ik} is {idx.tolist()} (0-based "
                f"bands), i.e. not contiguous: u_dis row i must map onto the "
                f"i-th window state, which a non-contiguous window cannot "
                f"guarantee (the checkpoint reader has the same requirement, "
                f"see core.chk.checkpoint_checks 'window_inconsistent')")
        if len(idx) and idx[0] != 0 and not warned_offset:
            warned_offset = True
            warnings.warn(
                f"outer window at k index {ik} starts at band {int(idx[0])}, "
                f"not at the lowest band: u_dis rows are taken to be the window "
                f"states in energy order (exactly what core.chk.build_v_matrix "
                f"does). The band-index vs window-rank reading of u_dis is "
                f"indistinguishable in the verified checkpoint data (its window "
                f"starts at band 0), so this case is NOT validated.",
                RuntimeWarning, stacklevel=2)
        v[ik][lw[ik], :] = UD[ik][:nwin, :] @ U[ik]
    return v


# ------------------------------------------------------------------ checks
def u_mat_checks(u: dict, u_dis: dict | None = None, lwindow=None,
                 ndimwin=None) -> dict:
    """Quality metrics of the parsed u.mat pair (naming as checkpoint_checks).

    Reported quantities
    -------------------
    ``u_unitarity``            max_k max|U†U - 1|
    ``u_dis_isometry``         max_k max|u_dis_bm† u_dis_bm - 1| (band-major)
    ``v_isometry``             max_k max|v†v - 1| of the assembled v(k)
    ``nk_consistent``          U and u_dis carry the same number of k points
    ``nb_consistent``          u_dis has num_bands >= num_wann and, when
                               ``lwindow`` is given, num_bands ==
                               lwindow.shape[1]
    ``u_dis_outside_window``   max |u_dis[j]| over bands j outside ``lwindow``
                               (must be ~0; wannier90 zeroes those rows)
    ``u_dis_beyond_ndimwin``   max |u_dis_bm[ndimwin:]| (checkpoint analogue)
    ``window_starts_at_lowest_band``  contiguity/offset guard of build_v_matrix
    plus ``num_kpts``, ``num_wann``, ``num_bands``, ``format``, ``checks``.
    """
    nk, nw = int(u["nk"]), int(u["nw"])
    U = np.asarray(u["mats"], dtype=complex).swapaxes(1, 2)
    uerr = max(float(np.max(np.abs(U[ik].conj().T @ U[ik] - np.eye(nw))))
               for ik in range(nk))
    out = dict(kind=u["kind"], format=u["format"], num_kpts=nk,
               num_wann=nw, num_bands=int(u["nb"]), have_u_dis=u_dis is not None,
               u_unitarity=uerr, u_dis_isometry=None, v_isometry=None,
               nk_consistent=None, nb_consistent=None,
               u_dis_outside_window=None, u_dis_beyond_ndimwin=None,
               window_starts_at_lowest_band=None)
    checks = [("u_mat_unitarity", uerr < 1e-10,
               f"max|U^dag U - 1| = {uerr:.2e} (tolerance 1e-10, "
               f"{nk} k points)")]

    if u_dis is not None:
        nb = int(u_dis["nb"])
        UD = np.asarray(u_dis["mats"], dtype=complex).swapaxes(1, 2)
        iso = max(float(np.max(np.abs(UD[ik].conj().T @ UD[ik] - np.eye(nw))))
                  for ik in range(int(u_dis["nk"])))
        out["u_dis_isometry"] = iso
        out["nk_consistent"] = bool(int(u_dis["nk"]) == nk)
        nb_ok = bool(nb >= nw)
        lw = None
        if lwindow is not None:
            lw = np.asarray(lwindow, dtype=bool)
            nb_ok = bool(nb_ok and lw.ndim == 2 and lw.shape[1] == nb)
        out["nb_consistent"] = nb_ok
        out["num_bands"] = nb
        checks.append(("u_mat_nk_consistent", out["nk_consistent"],
                       f"num_kpts U={nk}, u_dis={u_dis['nk']}"))
        checks.append(("u_mat_nb_consistent", nb_ok,
                       f"num_bands={nb}, num_wann={nw}"
                       + ("" if lw is None else f", lwindow.shape={lw.shape}")))
        checks.append(("u_mat_u_dis_isometry", iso < 1e-10,
                       f"max|u_dis^dag u_dis - 1| = {iso:.2e} "
                       f"(tolerance 1e-10)"))
        if lw is not None and lw.shape == (nk, nb):
            outside = 0.0
            nbad = 0
            for ik in range(nk):
                rows = ~lw[ik]
                if np.any(rows):
                    worst = float(np.max(np.abs(UD[ik][rows])))
                    outside = max(outside, worst)
                    nbad += int(np.any(np.abs(UD[ik][rows]) > 1e-8))
            out["u_dis_outside_window"] = outside
            checks.append(("u_mat_u_dis_inside_window", outside < 1e-8,
                           f"max|u_dis[j]| for bands outside lwindow = "
                           f"{outside:.2e} over {nbad} k point(s) (0 expected)"))
            idx0 = [int(np.where(lw[ik])[0][0]) if np.any(lw[ik]) else -1
                    for ik in range(nk)]
            ok0 = all(i == 0 for i in idx0)
            out["window_starts_at_lowest_band"] = ok0
            checks.append(("u_mat_window_starts_at_lowest_band", ok0,
                           "outer window starts at band 0 for every k point"
                           if ok0 else
                           f"NOT_VALIDATED: outer window starts at bands "
                           f"{sorted(set(idx0))}, not at band 0; u_dis rows are "
                           f"mapped to the window states in energy order (as "
                           f"core.chk.build_v_matrix does), and the verified "
                           f"checkpoint data cannot distinguish that from a "
                           f"band-index reading"))
            nd = (np.asarray(ndimwin, int).reshape(-1) if ndimwin is not None
                  else lw.sum(axis=1).astype(int))
            beyond = 0.0
            for ik in range(nk):
                nwin = int(nd[ik])
                if nwin < nb:
                    beyond = max(beyond,
                                 float(np.max(np.abs(UD[ik][nwin:]))))
            out["u_dis_beyond_ndimwin"] = beyond
            checks.append(("u_mat_u_dis_beyond_ndimwin", beyond < 1e-8,
                           f"max|u_dis[ndimwin:]| = {beyond:.2e} "
                           f"(checkpoint analogue: u_opt_beyond_window)"))
            try:
                v = build_v_matrix_from_u(u, u_dis, lwindow=lw, ndimwin=nd)
            except UMatError as exc:
                checks.append(("u_mat_v_matrix", False, str(exc)))
            else:
                verr = max(float(np.max(np.abs(v[ik].conj().T @ v[ik]
                                                 - np.eye(nw))))
                           for ik in range(nk))
                out["v_isometry"] = verr
                checks.append(("u_mat_v_matrix", verr < 1e-8,
                               f"max|v^dag v - 1| = {verr:.2e} (tolerance "
                               f"1e-8)"))
    out["checks"] = checks
    return out


# ------------------------------------------------------------------ windows
def infer_window(win, eig) -> dict:
    """Per-k ``lwindow`` / ``ndimwin`` from the ``.win`` disentangling windows.

    wannier90 semantics implemented here
    ------------------------------------
    * ``lwindow[ik][j]`` : band ``j`` of k point ``ik`` lies in the **outer**
      window ``[dis_win_min, dis_win_max]``;
    * ``ndimwin[ik]`` : number of bands in the outer window,
      ``lwindow[ik].sum()`` — this is the invariant the checkpoint reader
      relies on (``core.chk.checkpoint_checks`` flags any mismatch);
    * ``nfrozen[ik]`` : number of bands in the **frozen** window
      ``[dis_froz_min, dis_froz_max]``.  The frozen window must sit inside the
      outer window, and the frozen states are simply those bands — they are
      *not* required to be the lowest bands of the outer window (the spinor benchmark model:
      ``dis_froz = [-3.44, 2.56]`` selects the valence bands while
      ``dis_win = [-64.84, 9.13]`` starts far below them).  Only contiguity of
      the frozen band indices is checked.

    Comparison of a band exactly at a window edge: ``|E - edge| <= 1e-8``
    counts as inside; such bands are counted in ``boundary_bands`` so the
    choice is visible instead of hidden.

    Parameters
    ----------
    win : dict or str
        Parsed ``.win`` dict (``core.wannier.read_win`` output) or a path to a
        ``.win`` file.
    eig : (nk, nb) array or str
        Eigenvalues (eV) or a path to a ``.eig`` file.

    Returns
    -------
    dict
        ``{"status": "OK", "lwindow", "ndimwin", "nfrozen", "dis_win",
        "dis_froz", "checks", ...}``, or ``{"status": "NEEDS_INPUT",
        "reason": ...}`` when the window information is absent or
        self-contradictory.  It never guesses a window.
    """
    if isinstance(win, (str, os.PathLike)):
        from .wannier import read_win
        win_path = os.fspath(win)
        w = read_win(win_path)
    else:
        w = dict(win or {})
        win_path = w.get("path")
    if isinstance(eig, (str, os.PathLike)):
        eig_path = os.fspath(eig)
        E = np.asarray(read_eig(eig_path), dtype=float)
    else:
        eig_path = None
        E = np.asarray(eig, dtype=float)

    def _need(reason, **extra):
        out = dict(status="NEEDS_INPUT", reason=reason, win_path=win_path,
                   eig_path=eig_path, lwindow=None, ndimwin=None,
                   nfrozen=None, dis_win=None, dis_froz=None)
        out.update(extra)
        return out

    if E.ndim == 1:
        E = E[None, :]
    if E.ndim != 2 or E.shape[0] == 0 or E.shape[1] == 0:
        return _need(f"eigenvalues have shape {E.shape}, expected "
                     f"(num_kpts, num_bands)")
    nk, nb = int(E.shape[0]), int(E.shape[1])

    dw_lo, dw_hi = w.get("dis_win_min"), w.get("dis_win_max")
    df_lo, df_hi = w.get("dis_froz_min"), w.get("dis_froz_max")
    dis_froz = (None if df_lo is None or df_hi is None
                else (float(df_lo), float(df_hi)))
    if dw_lo is None or dw_hi is None:
        return _need(
            "the .win input has no dis_win_min/dis_win_max: the outer window "
            "(lwindow/ndimwin) cannot be determined. wannier90 disentangling "
            "windows are required whenever num_bands != num_wann; add them to "
            "the .win or supply lwindow/ndimwin explicitly",
            num_kpts=nk, num_bands=nb)
    dw_lo, dw_hi = float(dw_lo), float(dw_hi)
    if dw_lo > dw_hi:
        return _need(f"dis_win_min={dw_lo:g} > dis_win_max={dw_hi:g}",
                     num_kpts=nk, num_bands=nb)
    if dis_froz is not None and dis_froz[0] > dis_froz[1]:
        return _need(f"dis_froz_min={dis_froz[0]:g} > "
                     f"dis_froz_max={dis_froz[1]:g}", num_kpts=nk, num_bands=nb)
    kpts = w.get("kpoints")
    if kpts is not None and len(kpts) != nk:
        return _need(
            f"the .win lists {len(kpts)} k points but the eigenvalues cover "
            f"{nk}: the k ordering (and hence the window bookkeeping) cannot be "
            f"matched", num_kpts=nk, num_bands=nb)

    tol = 1e-8
    lwindow = (E >= dw_lo - tol) & (E <= dw_hi + tol)
    ndimwin = lwindow.sum(axis=1).astype(int)
    if np.any(ndimwin == 0):
        bad = np.where(ndimwin == 0)[0].tolist()
        return _need(
            f"the outer window [{dw_lo:g}, {dw_hi:g}] eV is empty at k "
            f"index {bad}: no band can enter v(k)",
            num_kpts=nk, num_bands=nb)

    nfrozen = None
    frozen_mask = None
    if dis_froz is not None:
        frozen_mask = (E >= dis_froz[0] - tol) & (E <= dis_froz[1] + tol)
        nfrozen = frozen_mask.sum(axis=1).astype(int)

    boundary = int(np.sum(np.minimum(np.abs(E - dw_lo),
                                     np.abs(E - dw_hi)) <= tol))
    checks = []
    checks.append(("window_inferred_from_win", True,
                   f"outer window [{dw_lo:g}, {dw_hi:g}] eV, ndimwin in "
                   f"[{int(ndimwin.min())},{int(ndimwin.max())}] over {nk} k"))
    if boundary:
        checks.append(("window_boundary_bands", True,
                       f"{boundary} band(s) lie within {tol:g} eV of a window "
                       f"edge and were counted as inside"))
    nw = w.get("num_wann")
    if nw is not None:
        ok = bool(np.all(ndimwin >= int(nw)))
        checks.append(("window_large_enough", ok,
                       f"min ndimwin = {int(ndimwin.min())} >= num_wann = "
                       f"{int(nw)}" if ok else
                       f"min ndimwin = {int(ndimwin.min())} < num_wann = "
                       f"{int(nw)}: the window holds too few bands"))
    frozen_ok = None
    frozen_inside = None
    if frozen_mask is not None:
        frozen_inside = bool(dis_froz[0] >= dw_lo and dis_froz[1] <= dw_hi)
        checks.append(("window_frozen_inside_outer", frozen_inside,
                       f"dis_froz=[{dis_froz[0]:g},{dis_froz[1]:g}] inside "
                       f"dis_win=[{dw_lo:g},{dw_hi:g}]"
                       if frozen_inside else
                       f"dis_froz=[{dis_froz[0]:g},{dis_froz[1]:g}] is not "
                       f"inside dis_win=[{dw_lo:g},{dw_hi:g}]"))
        outside = int(np.sum(frozen_mask & ~lwindow))
        frozen_ok = outside == 0
        checks.append(("window_frozen_inside_window", frozen_ok,
                       f"{outside} frozen band(s) fall outside the outer "
                       f"window"))
        # The frozen bands are the bands inside [dis_froz_min, dis_froz_max].
        # They need NOT be the lowest bands of the outer window: on the spinor benchmark model the
        # frozen window [-3.44, 2.56] eV holds the valence bands while the
        # outer window starts at -64.84 eV (semicore states are disentangled,
        # not frozen).  Only contiguity is required, and only as a sanity check
        # that the eigenvalues really are sorted by band index.
        contig = True
        starts_at_lowest = True
        for ik in range(nk):
            froz_idx = np.where(frozen_mask[ik])[0]
            if len(froz_idx) == 0:
                continue
            if froz_idx[-1] - froz_idx[0] + 1 != len(froz_idx):
                contig = False
            win_idx = np.where(lwindow[ik])[0]
            if len(win_idx) == 0 or froz_idx[0] != win_idx[0]:
                starts_at_lowest = False
        checks.append(("window_frozen_contiguous", contig,
                       "frozen bands form a contiguous band-index range at "
                       "every k point (eigenvalues sorted ascending)"
                       if contig else
                       "frozen bands are not contiguous in band index; the "
                       "eigenvalue ordering does not match the band index, so "
                       "the window cannot be trusted"))
        if not starts_at_lowest:
            checks.append((
                "window_frozen_starts_at_lowest_band", True,
                "informational: the frozen window starts above the lowest "
                "band of the outer window (normal wannier90 usage, e.g. the spinor benchmark model "
                "dis_froz=[-3.44,2.56] vs dis_win=[-64.84,9.13]); nfrozen is "
                "reported but not asserted"))

    frozen_txt = ("" if dis_froz is None
                  else f" dis_froz=[{dis_froz[0]:g},{dis_froz[1]:g}]")
    return dict(status="OK", lwindow=lwindow, ndimwin=ndimwin, nfrozen=nfrozen,
                frozen_contiguous=(None if frozen_mask is None else contig),
                frozen_starts_at_lowest_band=(None if frozen_mask is None
                                              else starts_at_lowest),
                dis_win=(dw_lo, dw_hi), dis_froz=dis_froz,
                num_kpts=nk, num_bands=nb, num_wann=nw, tolerance=tol,
                boundary_bands=boundary, win_path=win_path,
                eig_path=eig_path, checks=checks,
                source=(f"dis_win=[{dw_lo:g},{dw_hi:g}]" + frozen_txt),
                conventions=(
                    "lwindow = band inside [dis_win_min, dis_win_max]; "
                    "ndimwin = sum(lwindow) (the invariant "
                    "core.chk.checkpoint_checks enforces); nfrozen = bands "
                    "inside [dis_froz_min, dis_froz_max]"))
