# -*- coding: utf-8 -*-
"""Generic Wannier90 tight-binding reader.

No hard coding of num_wann / num_electrons / orbital types: everything is read
from the input files (``.win``, ``_hr.dat``, ``_centres.xyz``).

Conventions
-----------
* R vectors are integer lattice translations (in units of the real-space
  lattice vectors given in ``.win``).
* k points are fractional (crystal) coordinates; the Bloch phase is
  ``exp(2*pi*i * k . R)`` (Wannier90 convention).
* ``H(k) = sum_R H(R) exp(2*pi*i k.R) / ndegen(R)``.
"""
from __future__ import annotations

import os
import re

import numpy as np


def ws_supercell(ngrid, lattice):
    """Wannier90 WS interpolation set R and degeneracy factors ndegen.

    R_i runs over ``-(N_i//2) .. N_i//2``: N+1 values for even N and N values
    for odd N (e.g. N=15 -> -7..7, N=16 -> -8..8), which is the Wannier90
    convention and makes the set symmetric under R -> -R for both parities.
    ndegen(R) = number of R' in this set with R' == R (mod N).
    For an unshifted k mesh the interpolant
    H(k)=sum_R H(R)exp(2*pi*i k.R)/ndegen(R) reproduces H(k) on the mesh and
    is Hermitian for every k (the set is symmetric under R -> -R and ndegen
    is symmetric).

    Notes
    -----
    v0.1.5-rc1 fix: the previous code used ``np.arange(-N // 2, ...)``; for odd
    N Python floor division gives ``-N//2 == -(N+1)//2``, which produced an
    asymmetric, oversized R set (N=15 -> 16 values -8..7; N=1 -> 2 values
    -1..0).  For the reference benchmark 15x15x1 mesh that made the spin-operator
    interpolation use 512 R points with ndegen 2/4/8 instead of the 225
    points with ndegen 1 written by Wannier90, so the off-grid spin operator
    was non-Hermitian (max|S-S^dag| ~ 1).  The H(k) reader was unaffected
    (it uses the R list from ``_hr.dat``), but the spin operator and
    ``from_chk_eig`` use this helper.
    """
    from collections import Counter
    import numpy as np
    ngrid = [int(x) for x in ngrid]
    ranges = [np.arange(-(N // 2), N // 2 + 1) for N in ngrid]
    R = np.array(np.meshgrid(*ranges, indexing="ij")).reshape(3, -1).T
    R = R.astype(int)
    key = np.mod(R, np.asarray(ngrid, int))
    cnt = Counter(tuple(int(v) for v in row) for row in key)
    ndegen = np.array([cnt[tuple(int(v) for v in row)] for row in key], int)
    return R, ndegen


class WannierInputError(RuntimeError):
    pass


class HermiticityError(WannierInputError):
    """H(k) is not Hermitian beyond the accepted tolerance.

    Raised instead of silently averaging, because a non-Hermitian H(k) means
    the real-space data (``_hr.dat`` R/-R pairs, or ``wsvec.dat`` coverage) is
    wrong; ``np.linalg.eigvalsh`` would otherwise read one triangle and return
    plausible-looking but wrong eigenvalues.
    """


def assert_hermitian(H, k=None, rtol: float = 1e-10, what: str = "H(k)") -> float:
    """Return max|H - H^dag|, raising :class:`HermiticityError` if too large.

    The threshold is *relative* (``rtol`` times the matrix scale, with an
    absolute floor of 1) because the residual of a legitimate Fourier sum
    grows with |H|: a 156x156, |H| ~ 57 eV model sits at ~1e-14, twenty
    orders below the default threshold.

    Once this passes, ``eigvalsh`` (one triangle, ~2x faster than ``eigh``)
    is a legitimate choice rather than a hidden assumption.
    """
    H = np.asarray(H)
    res = float(np.max(np.abs(H - np.conj(np.swapaxes(H, -1, -2)))))
    scale = max(1.0, float(np.max(np.abs(H))))
    tol = rtol * scale
    if res > tol:
        where = "" if k is None else f" at k={np.asarray(k, float).tolist()}"
        raise HermiticityError(
            f"{what} not Hermitian{where}: max|H - H^dag| = {res:.3e} "
            f"> tol {tol:.3e} (scale {scale:.3e}). Check the _hr.dat R/-R "
            f"pairs and the wannier90_wsvec.dat shift coverage; a one-sided "
            f"wsvec block set produces exactly this.")
    return res


# ------------------------------------------------------------------ .win
def _fortran_float(txt):
    """Parse a Fortran-style real (1.0d0, 1.0D-2, .5) as float."""
    return float(str(txt).strip().replace("D", "E").replace("d", "e"))


def read_win(path: str) -> dict:
    """Parse the subset of ``.win`` needed by the framework."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    info = dict(path=path, num_wann=None, num_bands=None, spinors=False,
                lattice=None, atoms=[], kpoints=None, mp_grid=None,
                projections=[], use_bloch_phases=False,
                dis_win_min=None, dis_win_max=None,
                dis_froz_min=None, dis_froz_max=None)
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        s = raw.split("!")[0].strip()
        low = s.lower()
        if low.startswith("num_wann"):
            info["num_wann"] = int(s.split("=")[1].split()[0])
        elif low.startswith("num_bands"):
            info["num_bands"] = int(s.split("=")[1].split()[0])
        elif low.startswith("spinors"):
            info["spinors"] = "t" in s.split("=")[1].strip().lower()[:4]
        elif low.startswith("use_bloch_phases"):
            info["use_bloch_phases"] = "t" in s.split("=")[1].strip().lower()[:4]
        elif low.startswith("dis_win_min"):
            info["dis_win_min"] = _fortran_float(s.split("=")[1].split()[0])
        elif low.startswith("dis_win_max"):
            info["dis_win_max"] = _fortran_float(s.split("=")[1].split()[0])
        elif low.startswith("dis_froz_min"):
            info["dis_froz_min"] = _fortran_float(s.split("=")[1].split()[0])
        elif low.startswith("dis_froz_max"):
            info["dis_froz_max"] = _fortran_float(s.split("=")[1].split()[0])
        elif low.startswith("mp_grid"):
            info["mp_grid"] = [int(x) for x in s.split("=")[1].split()]
        elif low.startswith("begin unit_cell_cart"):
            i += 1
            lat = []
            while i < n and not lines[i].strip().lower().startswith("end"):
                p = lines[i].split()
                if len(p) >= 3:
                    lat.append([_fortran_float(x) for x in p[:3]])
                i += 1
            info["lattice"] = np.array(lat, float)
        elif low.startswith("begin atoms_cart"):
            i += 1
            atoms = []
            while i < n and not lines[i].strip().lower().startswith("end"):
                p = lines[i].split()
                if len(p) >= 4:
                    atoms.append((p[0], np.array([_fortran_float(x) for x in p[1:4]])))
                i += 1
            info["atoms"] = atoms
        elif low.startswith("begin kpoints"):
            i += 1
            kk = []
            while i < n and not lines[i].strip().lower().startswith("end"):
                p = lines[i].split()
                if len(p) >= 3:
                    kk.append([_fortran_float(x) for x in p[:3]])
                i += 1
            info["kpoints"] = np.array(kk, float)
        elif low.startswith("begin projections"):
            i += 1
            proj = []
            while i < n and not lines[i].strip().lower().startswith("end"):
                s2 = lines[i].strip()
                if s2:
                    proj.append(s2)
                i += 1
            info["projections"] = proj
        i += 1

    if info["num_wann"] is None:
        raise WannierInputError(f"{path}: num_wann not found")
    if info["lattice"] is None:
        raise WannierInputError(f"{path}: unit_cell_cart not found")
    return info


# ------------------------------------------------------------------ _hr.dat
def read_hr(path: str) -> dict:
    """Parse ``seedname_hr.dat`` (Wannier90 format)."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if not lines:
        raise WannierInputError(f"{path}: empty")
    i = 0
    # optional header comment line
    def is_int(tok):
        return re.fullmatch(r"[+-]?\d+", tok) is not None

    if not is_int(lines[0]):
        i = 1
    nw = int(lines[i]); i += 1
    nrpts = int(lines[i]); i += 1
    # degeneracy lines: nrpts integers (15 per line)
    ndegen = []
    while len(ndegen) < nrpts:
        ndegen.extend(int(x) for x in lines[i].split())
        i += 1
    ndegen = np.array(ndegen[:nrpts], int)
    Rlist = np.zeros((nrpts, 3), int)
    H = np.zeros((nrpts, nw, nw), dtype=complex)

    # Two hr.dat dialects exist in the wild:
    #  (a) a separate "R1 R2 R3" line followed by nw*nw lines "m n Re Im";
    #  (b) every line carries "R1 R2 R3 m n Re Im" (VASP's writer).
    #         We support both, and reject anything inconsistent.
    ir = -1
    cur_R = None
    count = 0
    total = 0
    n_total = nrpts * nw * nw

    def _check_block_complete(block_R, block_count):
        # A short block silently shifted every following matrix element; that
        # is the worst failure mode (wrong numbers, no error), so it must be
        # rejected here rather than left to the leftover-lines check (which
        # only catches junk at the very end of the file).
        if block_R is not None and block_count != nw * nw:
            raise WannierInputError(
                f"{path}: R-block (R={tuple(block_R)}) has {block_count} "
                f"elements, expected {nw*nw} — hr.dat truncated or format "
                f"corrupted")

    while i < len(lines) and total < n_total:
        p = lines[i].split()
        if len(p) >= 7:
            r = (int(p[0]), int(p[1]), int(p[2]))
            m, n = int(p[3]) - 1, int(p[4]) - 1
            val = complex(float(p[5]), float(p[6]))
            if r != cur_R:
                _check_block_complete(cur_R, count)
                ir += 1
                if ir >= nrpts:
                    raise WannierInputError(
                        f"{path}: more R blocks than nrpts={nrpts}")
                cur_R = r
                Rlist[ir] = r
                count = 0
            if not (0 <= m < nw and 0 <= n < nw):
                raise WannierInputError(
                    f"{path}: band index out of range ({m},{n})")
            H[ir, m, n] = val
            count += 1
            total += 1
        elif len(p) == 3:
            _check_block_complete(cur_R, count)
            ir += 1
            if ir >= nrpts:
                raise WannierInputError(
                    f"{path}: more R blocks than nrpts={nrpts}")
            cur_R = (int(p[0]), int(p[1]), int(p[2]))
            Rlist[ir] = cur_R
            count = 0
        elif len(p) == 4 and cur_R is not None:
            m, n = int(p[0]) - 1, int(p[1]) - 1
            val = complex(float(p[2]), float(p[3]))
            if not (0 <= m < nw and 0 <= n < nw):
                raise WannierInputError(
                    f"{path}: band index out of range ({m},{n})")
            H[ir, m, n] = val
            count += 1
            total += 1
        else:
            raise WannierInputError(
                f"{path}: cannot parse line {i}: {lines[i][:80]!r}")
        i += 1
    _check_block_complete(cur_R, count)
    if ir != nrpts - 1:
        raise WannierInputError(
            f"{path}: parsed only {ir + 1} of {nrpts} R blocks")
    if total != n_total:
        raise WannierInputError(
            f"{path}: parsed {total} matrix elements, expected {n_total} "
            f"(nrpts={nrpts}, nw={nw})")
    if i != len(lines):
        raise WannierInputError(
            f"{path}: {len(lines)-i} leftover lines after parsing")
    return dict(num_wann=nw, nrpts=nrpts, ndegen=ndegen, R=Rlist, H=H,
                path=path)


def write_hr(path: str, num_wann: int, Rlist, ndegen, H,
             decimals: int = 12) -> str:
    """Write a Wannier90 ``_hr.dat`` in the native 7-column format.

    Used to export derived real-space Hamiltonians (photon-resolved ``H_p(R)``
    or the light-dressed effective Hamiltonian) in the standard Wannier90
    ``_hr.dat`` format: a leading comment line, ``num_wann``, ``nrpts``,
    ``nrpts`` degeneracies (15 per line), then one line
    ``R1 R2 R3 m n Re Im`` per matrix element.  (An older dialect that put
    ``R1 R2 R3`` on its own line is rejected by standard seven-value-per-line
    readers; ``read_hr`` still accepts both.)

    ``H`` has shape ``(nrpts, num_wann, num_wann)``; ``ndegen`` has length
    ``nrpts`` (pass ones for an already-weighted/expanded representation).
    ``decimals`` controls the printed fractional digits (default 12 matches
    Wannier90 output; derived exports pass 15 to preserve double precision).
    """
    decimals = int(decimals)
    if decimals < 0 or decimals > 17:
        raise WannierInputError(f"write_hr: decimals={decimals} out of range")
    width = max(18, decimals + 7)
    vfmt = f"{{:>{width}.{decimals}f}}"
    Rlist = np.asarray(Rlist, int).reshape(-1, 3)
    H = np.asarray(H, complex)
    ndegen = np.asarray(ndegen, int).reshape(-1)
    nrpts = len(Rlist)
    if H.shape != (nrpts, num_wann, num_wann):
        raise WannierInputError(
            f"write_hr: H shape {H.shape} != ({nrpts},{num_wann},{num_wann})")
    if len(ndegen) != nrpts:
        raise WannierInputError(
            f"write_hr: ndegen length {len(ndegen)} != nrpts {nrpts}")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(" written by floquet_soc.write_hr\n")
        f.write(f"{num_wann}\n{nrpts}\n")
        for i in range(0, nrpts, 15):
            f.write(" ".join(str(int(x)) for x in ndegen[i:i + 15]) + "\n")
        for ir in range(nrpts):
            r1, r2, r3 = (int(x) for x in Rlist[ir])
            for m in range(num_wann):
                for n in range(num_wann):
                    v = H[ir, m, n]
                    f.write(f"{r1:5d}{r2:5d}{r3:5d}"
                            f"{m + 1:5d}{n + 1:5d}"
                            f"  {vfmt.format(v.real)}  "
                            f"{vfmt.format(v.imag)}\n")
    return path


def estimate_hr_export_resources(num_wann, Rlist, H, *, decimals=15,
                                 pmax=None, compaction_enabled=False):
    """Pre-export disk / peak-memory estimate and exact-zero R-block audit.

    The estimate follows the exact 7-column layout of :func:`write_hr` with
    ``width = max(18, decimals + 7)``; no lossy rounding or fixed-precision
    reduction is applied by default.  Strictly zero ``R`` blocks are counted
    for information only: ``compaction_enabled`` defaults to False so the
    exported HR keeps the validated full R/-R paired, ``ndegen = 1``,
    Hermitian, Fourier-consistent layout.
    """
    nw = int(num_wann)
    Rlist = np.asarray(Rlist, int).reshape(-1, 3)
    H = np.asarray(H, complex)
    nrpts = len(Rlist)
    decimals = int(decimals)
    width = max(18, decimals + 7)
    bytes_per_matrix_row = 5 * 5 + 2 * (2 + width) + 1
    header_bytes = 34 + 12 + 16 * ((nrpts + 14) // 15)
    est_file_bytes = int(header_bytes + nrpts * nw * nw * bytes_per_matrix_row)
    n_harm = (2 * int(pmax) + 1) if pmax is not None else 0
    arr_bytes = nrpts * nw * nw * 16
    est_peak_bytes = int(arr_bytes * (1 + n_harm) + nrpts * 3 * 8
                         + est_file_bytes)
    zero_blocks = 0
    if H.size:
        zero_blocks = int(np.sum(np.all(H == 0.0, axis=tuple(range(1, H.ndim)))))
    rset = {tuple(int(x) for x in r) for r in Rlist}
    r_minus_r_paired = all(tuple(-int(x) for x in r) in rset for r in rset)
    return dict(
        num_wann=nw, n_rpoints=nrpts, decimals=decimals,
        estimated_file_bytes=est_file_bytes,
        estimated_file_mb=round(est_file_bytes / (1024.0 ** 2), 3),
        estimated_peak_memory_bytes=est_peak_bytes,
        estimated_peak_memory_mb=round(est_peak_bytes / (1024.0 ** 2), 3),
        strictly_zero_r_blocks=zero_blocks,
        potential_compaction_savings_bytes=int(
            zero_blocks * nw * nw * bytes_per_matrix_row),
        r_minus_r_paired=bool(r_minus_r_paired),
        compaction_enabled=bool(compaction_enabled),
        lossy_truncation_enabled=False,
        note=("diagnostic estimate only; exported wannier90_hr.dat always "
              "keeps full precision (decimals=15), ndegen=1, R/-R pairing, "
              "Hermiticity and Fourier read-back"))


# ------------------------------------------------------------------ wsvec
def header_flag(header: str, key: str):
    """Parse ``key = .true./.false.`` out of a Wannier90 comment header.

    Returns ``True``/``False`` when the token is present and ``None`` when it
    is absent, so the caller can apply a documented inference instead of
    silently assuming a value.  A real ``wannier90_wsvec.dat`` header often
    contains no tokens at all (`` use_ws_distance=.true. `` is optional), which
    is exactly the case that used to fall back to the *folded* convention and
    produce wrong off-grid H(k).
    """
    txt = header.replace(" ", "").replace("\t", "").lower()
    i = txt.find(key.lower())
    if i < 0:
        return None
    rest = txt[i + len(key):].lstrip("=")
    for token, value in ((".true.", True), (".false.", False),
                         ("true", True), ("false", False),
                         ("t", True), ("f", False)):
        if rest.startswith(token):
            return value
    return None


def read_wsvec(path: str, keep_vectors: bool = False):
    """Parse ``wannier90_wsvec.dat``.

    Format: one comment header, then blocks

        R1 R2 R3  i j
        n_wsvec
        v1 v2 v3
        ... (n_wsvec lines)

    The listed vectors are *supercell* translations (multiples of ``mp_grid``)
    that must be added to ``R`` to put the second Wannier function in the
    Wigner-Seitz cell of the first one (Wannier90 ``use_ws_distance``).

    Returns (all compact):
        header            : the raw comment line
        use_ws_distance   : True/False from the header, or None when the
                           header carries no token (callers must then
                           apply the documented inference)
        write_ndegen_applied : token in the header; if True the shifts are
                           already folded in the real-space files and must NOT
                           be applied again
        R                 : unique R set (nrpts,3)
        Rblocks           : R of every block (nblocks,3)
        ijs               : (nblocks,2) Wannier indices (0-based)
        n_wsvec           : (nblocks,) number of shifts per block
        shift_start       : (nblocks+1,) offsets into shifts_flat
        shifts_flat       : (ntot,3) all listed shifts (int32)
        vectors           : list of (n,3) arrays, only if keep_vectors
    """
    Rs = []
    ijs = []
    ns = []
    vec_list = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()
    header = lines[0] if lines else ""
    i = 1                                   # skip the comment header
    nlines = len(lines)
    while i < nlines:
        p = lines[i].split()
        if not p:
            i += 1
            continue
        if len(p) == 5:
            r = (int(p[0]), int(p[1]), int(p[2]))
            ij = (int(p[3]) - 1, int(p[4]) - 1)
            n = int(lines[i + 1].split()[0])
            vs = []
            for k in range(n):
                q = lines[i + 2 + k].split()
                vs.append((int(q[0]), int(q[1]), int(q[2])))
            Rs.append(r)
            ijs.append(ij)
            ns.append(n)
            vec_list.append(vs)
            i += 2 + n
        else:
            i += 1
    shift_start = np.zeros(len(vec_list) + 1, dtype=np.int64)
    shift_start[1:] = np.cumsum(ns)
    shifts_flat = np.array([v for vs in vec_list for v in vs],
                           dtype=np.int32).reshape(-1, 3)
    out = dict(
        header=header,
        use_ws_distance=header_flag(header, "use_ws_distance"),
        write_ndegen_applied=header_flag(header, "write_ndegen_applied") is True,
        header_use_ws_distance=header_flag(header, "use_ws_distance"),
        R=np.array(sorted(set(Rs)), dtype=int),
        Rblocks=np.asarray(Rs, dtype=int),
        ijs=np.asarray(ijs, dtype=int),
        n_wsvec=np.asarray(ns, dtype=np.int64),
        shift_start=shift_start,
        shifts_flat=shifts_flat,
        blocks=len(Rs),
    )
    if keep_vectors:
        out["vectors"] = vec_list
    return out


# ------------------------------------------------------------------ centres
def read_centres(path: str, num_wann: int | None = None) -> np.ndarray:
    """Read Wannier centres (lines whose first token is ``X``)."""
    tau = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.split()
            if p and p[0] == "X" and len(p) >= 4:
                tau.append([float(x) for x in p[1:4]])
    tau = np.asarray(tau, float)
    if num_wann is not None and len(tau) != num_wann:
        raise WannierInputError(
            f"{path}: found {len(tau)} 'X' centres, expected num_wann="
            f"{num_wann}")
    return tau


# Wannier90 angular-momentum shells: one shell holds 1/3/5/7 functions.
_SHELL_COUNT = {"s": 1, "p": 3, "d": 5, "f": 7, "g": 9, "h": 11}


def count_projection_functions(spec: str) -> int:
    """Number of Wannier functions per atom for one projection spec.

    Wannier90 syntax allows several shells per atom, optionally with an
    explicit function count per shell, e.g. ``s``, ``p``, ``s;d``,
    ``sp3`` (=s + 3 p -> 4), ``sp3d5`` (=1+3+5 -> 9), ``d2`` (=2 d -> 2).
    A digit run gives the number of *functions* in that shell (not the number
    of shells); without digits the full shell (1/3/5/7) is used.
    """
    total = 0
    i = 0
    spec = spec.replace(";", " ")
    while i < len(spec):
        ch = spec[i].lower()
        if ch in _SHELL_COUNT:
            mult = ""
            i += 1
            while i < len(spec) and spec[i].isdigit():
                mult += spec[i]
                i += 1
            total += int(mult) if mult else _SHELL_COUNT[ch]
        else:
            i += 1
    return total


def atoms_as_tau(win: dict) -> np.ndarray:
    """Fallback Wannier centres: atomic positions repeated per Wannier function.

    Only used when the ``*_centres.xyz`` file is absent; the result is flagged
    as an approximation in the model metadata (never silently equal to true
    centres).  Per-element orbital counts are inferred from
    ``begin projections`` so that any Wannier90 system works.  A win file
    without a projection block has no portable way to distribute Wannier
    functions over atoms, so an explicit error asks for a centres file.
    """
    per_elem: dict[str, int] = {}
    for line in win.get("projections") or []:
        if ":" not in line:
            continue
        elem, spec = line.split(":", 1)
        n = count_projection_functions(spec)
        if n:
            per_elem[elem.strip()] = n
    if not per_elem:
        raise WannierInputError(
            "cannot infer Wannier centres without a 'begin projections' "
            "block or a *_centres.xyz file")
    nspin = 2 if win.get("spinors") else 1
    tau = []
    for elem, pos in win["atoms"]:
        if elem not in per_elem:
            raise WannierInputError(
                f"unknown element {elem!r} for fallback centres; provide "
                f"*_centres.xyz")
        tau += [pos] * (per_elem[elem] * nspin)
    tau = np.asarray(tau, float)
    if win["num_wann"] and len(tau) != win["num_wann"]:
        raise WannierInputError(
            f"fallback centres give {len(tau)} orbitals != num_wann="
            f"{win['num_wann']}")
    return tau


# ------------------------------------------------------------------ model
def _u_mat_seedname(u_mat_path: str) -> str:
    """wannier90 seedname of a u.mat file (``the reference spinor model_u.mat`` -> ``the reference spinor model``)."""
    base = os.path.basename(os.path.abspath(os.fspath(u_mat_path)))
    low = base.lower()
    for suffix in ("_u_dis.mat", ".u_dis.mat", "_u.mat", ".u.mat"):
        if low.endswith(suffix):
            return base[: -len(suffix)]
    return os.path.splitext(base)[0]


def _find_centres(win_path: str | None, u_mat_path: str) -> str | None:
    """``<seedname>_centres.xyz`` next to the .win (then the u.mat), if present.

    Only the exact name belonging to this seedname is accepted: centres from a
    different run would silently displace every Wannier function, and the
    Peierls displacement tensor with it.
    """
    name = f"{_u_mat_seedname(u_mat_path)}_centres.xyz"
    dirs = []
    for p in (win_path, u_mat_path):
        if p:
            d = os.path.dirname(os.path.abspath(os.fspath(p)))
            if d not in dirs:
                dirs.append(d)
    for d in dirs:
        cand = os.path.join(d, name)
        if os.path.exists(cand):
            return cand
    return None


def _reconstruct_hr(kpts, ngrid, lattice, Hw, header):
    """Fourier-transform H_W(k) on a Wannier90 mesh into H(R).

    Shared by :meth:`WannierModel.from_chk_eig` and
    :meth:`WannierModel.from_u_mat` so both reconstruction routes use exactly
    the same R/ndegen bookkeeping:

    * unshifted mesh -> Wannier90 WS supercell R set with ``ws_supercell``
      degeneracies (Hermitian for every k, physical Wannier H(R));
    * shifted mesh -> one residue per direction plus allowed image shifts,
      i.e. *alias* (Dirichlet-kernel) coefficients; exact on the mesh only.

    Returns ``(hr_dict, interpolation_label)``.
    """
    kpts = np.asarray(kpts, float)
    ngrid = tuple(int(x) for x in ngrid)
    lattice = np.asarray(lattice, float)
    Hw = np.asarray(Hw, complex)
    nk = Hw.shape[0]
    nw = Hw.shape[1]

    def mesh_shift(N, vals):
        """s = k*N mod 1 for this direction (0 if N==1)."""
        if N == 1:
            return 0.0
        sv = np.mod(np.asarray(vals, float) * N, 1.0)
        sv = np.round(sv, 10)
        sv[sv > 1 - 1e-9] = 0.0
        return float(sv[0])

    shift = np.mod(kpts * np.asarray(ngrid, float), 1.0)
    shift[np.abs(shift - 1.0) < 1e-9] = 0.0
    unshifted = bool(np.all(np.abs(shift) < 1e-9))
    if unshifted:
        # Wannier90 WS/ndegen reconstruction: Hermitian for every k.
        Rlist, ndegen = ws_supercell(ngrid, lattice)
        interpolation = "wannier90_ws"
    else:
        allowed = []
        for d in range(3):
            N = ngrid[d]
            s_d = mesh_shift(N, kpts[:, d])
            q = 1
            while q < 24 and abs(round(s_d * q) - s_d * q) > 1e-7:
                q += 1
            allowed.append(q * N)          # allowed R image shift
        reps = []
        for i in range(ngrid[0]):
            for j in range(ngrid[1]):
                for kz in range(ngrid[2]):
                    cands = [(i + a, j + b, kz + c)
                             for a in (-allowed[0], 0, allowed[0])
                             for b in (-allowed[1], 0, allowed[1])
                             for c in (-allowed[2], 0, allowed[2])]
                    reps.append(min(cands, key=lambda R: float(
                        np.linalg.norm(np.asarray(R, float) @ lattice))))
        Rlist = np.array(sorted(set(reps)), dtype=int)
        ndegen = np.ones(len(Rlist), dtype=int)
        interpolation = "shifted_alias"
    nr = len(Rlist)
    HR = np.zeros((nr, nw, nw), dtype=complex)
    for ir, R in enumerate(Rlist):
        phase = np.exp(-2j * np.pi * (kpts @ R))
        # NB: H(R) itself is *not* Hermitian (H(-R)=H(R)^dagger); only the
        # full H(k) is.  Do not symmetrise individual R blocks.
        HR[ir] = np.tensordot(phase, Hw, axes=(0, 0)) / nk

    hr = dict(num_wann=nw, nrpts=nr, R=Rlist, H=HR,
              ndegen=np.asarray(ndegen, dtype=int), header=header)
    return hr, interpolation


class WannierModel:
    """Generic Wannier90 tight-binding model H(k).

    Array attributes (``HR``, ``Rlist``, ``ndegen``, ``tau``, ``lattice`` and
    the wsvec-expanded ``HR_full``/``Rlist_full``) are **read-only** so an
    in-place edit can never desynchronise the interpolation, geometry tensors
    and caches silently.  To change the model, replace a whole array, e.g.
    ``model.HR = model.HR + delta_HR`` or ``model.tau = new_tau``; such a
    replacement bumps the model state version and drops the dependent
    geometry caches.  In-place writes raise ``ValueError`` (NumPy read-only
    array).  Rebuild the model from files if you need a new R list on a
    wsvec-expanded model.
    """

    kind = "wannier90"
    _ARRAY_ATTRS = frozenset({"HR", "HR_full", "Rlist", "Rlist_full",
                              "ndegen", "tau", "lattice"})
    _GEOMETRY_CACHE_ATTRS = ("_R_cart", "_d_tensor", "_d_tensor_full")

    @staticmethod
    def _readonly(value):
        if value is None:
            return None
        arr = np.asarray(value)
        if arr.flags.writeable:
            arr.setflags(write=False)
        return arr

    def __setattr__(self, name, value):
        if name not in self._ARRAY_ATTRS:
            object.__setattr__(self, name, value)
            return
        if value is None:
            if name not in ("HR_full", "Rlist_full"):
                raise ValueError(f"model.{name} cannot be None")
            arr = None
        else:
            arr = np.asarray(value)
        wsvec = self.__dict__.get("wsvec_info")
        if (name == "Rlist" and wsvec
                and wsvec.get("applied_to_model")):
            raise ValueError(
                "cannot replace Rlist on a wsvec-expanded model; rebuild "
                "the model from files instead")
        if name == "HR" and wsvec and wsvec.get("applied_to_model"):
            if (arr.ndim != 3 or arr.shape[1] != arr.shape[2]
                    or arr.shape[0] != len(self.Rlist)):
                raise WannierInputError(
                    f"HR shape {arr.shape} incompatible with expanded model "
                    f"(Rlist={len(self.Rlist)})")
        if arr is not None:
            arr = self._readonly(arr)
        self.__dict__[name] = arr
        self.__dict__["_cache_version"] = (
            self.__dict__.get("_cache_version", 0) + 1)
        for attr in self._GEOMETRY_CACHE_ATTRS:
            self.__dict__.pop(attr, None)
        if name == "lattice":
            self.__dict__["a_ref"] = float(np.linalg.norm(arr[0]))
        elif name == "Rlist" and self.__dict__.get("HR_full") is not None:
            # Rlist could only be replaced on a non-wsvec model; any stored
            # expanded representation would now be stale, so drop it.
            self.__dict__["Rlist_full"] = None
            self.__dict__["HR_full"] = None
            self.__dict__["_cache_version"] += 1
        elif name in ("HR", "ndegen") and self.__dict__.get("HR_full") is not None:
            if wsvec and wsvec.get("applied_to_model"):
                self._refresh_hr_full()
            elif name == "HR":
                # manually supplied expanded arrays cannot be re-derived
                self.__dict__["Rlist_full"] = None
                self.__dict__["HR_full"] = None
                self.__dict__["_cache_version"] += 1

    def __init__(self, win: dict, hr: dict, tau: np.ndarray | None = None,
                 tau_source: str = "centres", wsvec_path: str | None = None,
                 wsvec_use_ws_distance: bool | None = None):
        if win["num_wann"] != hr["num_wann"]:
            raise WannierInputError(
                f"num_wann mismatch: win={win['num_wann']} hr={hr['num_wann']}")
        self.win = win
        self.hr = hr
        self.nw = hr["num_wann"]
        self.nrpts = hr["nrpts"]
        self.ndegen = hr["ndegen"]
        self.Rlist = hr["R"]
        self.HR = hr["H"]
        self.lattice = np.asarray(win["lattice"], float)
        self.a_ref = float(np.linalg.norm(self.lattice[0]))
        if tau is not None:
            self.tau = np.asarray(tau, float)
            self.tau_source = tau_source
        else:
            self.tau = atoms_as_tau(win)
            self.tau_source = "atomic-positions (fallback, approximate)"
        # Wannier90 use_ws_distance expansion (v0.1.6-rc1)
        self.wsvec_path = None
        self.wsvec_info = None
        self.Rlist_full = None
        self.HR_full = None
        self._init_wsvec(wsvec_path, wsvec_use_ws_distance)

    def _init_wsvec(self, wsvec_path: str | None,
                    override: bool | None = None):
        """Build the expanded (Wannier90 ws_apply_ndegen) representation.

        With ``use_ws_distance=.true.`` and ``write_ndegen_applied`` absent,
        the R list in ``wannier90_hr.dat`` is *folded*; the pair-dependent
        supercell shifts in ``wannier90_wsvec.dat`` must be applied before the
        plain Fourier transform:

            H_ij(k) = sum_R (1/ndegen) sum_deg (1/ws_ndeg)
                      H_ij(R) exp(2*pi*i k.(R + shift_deg(R,i,j)))

        This is Wannier90's ws_apply_ndegen + plain Fourier on the expanded
        list.  With ``write_ndegen_applied=.true.`` the real-space files are
        already expanded and no shift is applied here.
        """
        if not wsvec_path or not os.path.exists(wsvec_path):
            return
        wv = read_wsvec(wsvec_path)
        header_flag = wv["header_use_ws_distance"]
        if override is not None:
            flag, source = bool(override), "config override"
        elif header_flag is not None:
            flag, source = header_flag, "header"
        else:
            # wannier90 writes wannier90_wsvec.dat only when
            # use_ws_distance=.true., so a token-free header means "true".
            # This is an inference, not a fallback: it is recorded below.
            flag, source = True, "inferred (wsvec.dat exists)"
        has_shifts = bool(np.any(np.asarray(wv["shifts_flat"]) != 0))
        if override is None and header_flag is False and has_shifts:
            raise WannierInputError(
                f"{wsvec_path}: header says use_ws_distance=.false. but the "
                f"file lists {int(wv['blocks'])} shift blocks; the input is "
                f"self-contradictory. Set files.wsvec_use_ws_distance to "
                f"resolve it explicitly.")
        info = dict(path=wsvec_path, header=wv["header"],
                    use_ws_distance=flag,
                    use_ws_distance_source=source,
                    header_use_ws_distance=header_flag,
                    config_override=override,
                    write_ndegen_applied=bool(wv["write_ndegen_applied"]),
                    n_blocks=int(wv["blocks"]),
                    n_nonzero_shift_blocks=int(np.sum(
                        np.any(wv["shifts_flat"] != 0, axis=1))),
                    n_multi_shift_blocks=int(np.sum(wv["n_wsvec"] > 1)))
        self.wsvec_path = wsvec_path
        if not flag or wv["write_ndegen_applied"]:
            info.update(applied_to_model=False,
                        reason=("use_ws_distance=false (%s)" % source if not
                                flag else
                                "write_ndegen_applied=true (already folded "
                                "into hr.dat)"))
            self.wsvec_info = info
            return
        ridx = {tuple(int(x) for x in r): i
                for i, r in enumerate(self.Rlist)}
        Rblocks = wv["Rblocks"]
        nblocks = wv["blocks"]
        # unique expanded vectors
        vecs = set()
        for ib in range(nblocks):
            r = Rblocks[ib]
            n0 = wv["shift_start"][ib]
            n1 = wv["shift_start"][ib + 1]
            for sh in wv["shifts_flat"][n0:n1]:
                vecs.add(tuple(int(x) for x in (r + sh)))
        Rfull = np.array(sorted(vecs), dtype=int)
        rfidx = {tuple(int(x) for x in r): j for j, r in enumerate(Rfull)}
        nrf = len(Rfull)
        Hfull = np.zeros((nrf, self.nw, self.nw), dtype=complex)
        for ib in range(nblocks):
            r = Rblocks[ib]
            ir = ridx.get(tuple(int(x) for x in r))
            if ir is None:
                raise WannierInputError(
                    f"{wsvec_path}: R {tuple(r)} not present in hr.dat")
            a, b = int(wv["ijs"][ib, 0]), int(wv["ijs"][ib, 1])
            n0 = wv["shift_start"][ib]
            n1 = wv["shift_start"][ib + 1]
            ns = int(n1 - n0)
            w = 1.0 / (float(self.ndegen[ir]) * float(ns))
            for sh in wv["shifts_flat"][n0:n1]:
                jr = rfidx[tuple(int(x) for x in (r + sh))]
                Hfull[jr, a, b] += self.HR[ir, a, b] * w
        info.update(applied_to_model=True, Rlist_full=Rfull,
                    n_expanded_R=nrf, blocks=nblocks,
                    ijs=np.asarray(wv["ijs"], int),
                    shift_start=np.asarray(wv["shift_start"], int),
                    shifts_flat=np.asarray(wv["shifts_flat"], int),
                    Rblocks=np.asarray(Rblocks, int),
                    ridx=ridx, rfidx=rfidx)
        self.wsvec_info = info
        self.Rlist_full = Rfull
        self.HR_full = Hfull

    def _refresh_hr_full(self):
        """Re-expand ``HR`` into ``HR_full`` after a controlled HR update."""
        info = self.__dict__.get("wsvec_info") or {}
        if not info.get("applied_to_model"):
            return
        HR = np.asarray(self.HR, complex)
        deg = np.asarray(self.ndegen, float)
        Rlist = np.asarray(self.Rlist, int)
        Rfull = np.asarray(self.Rlist_full, int)
        ridx = {tuple(int(x) for x in r): i for i, r in enumerate(Rlist)}
        rfidx = {tuple(int(x) for x in r): j for j, r in enumerate(Rfull)}
        Hfull = np.zeros((len(Rfull), HR.shape[1], HR.shape[2]), complex)
        Rblocks = np.asarray(info["Rblocks"], int)
        ijs = np.asarray(info["ijs"], int)
        ss = np.asarray(info["shift_start"], int)
        shifts = np.asarray(info["shifts_flat"], int)
        for ib in range(len(Rblocks)):
            r = Rblocks[ib]
            ir = ridx.get(tuple(int(x) for x in r))
            if ir is None:
                raise WannierInputError(
                    f"cannot rebuild HR_full: R {tuple(int(x) for x in r)} "
                    f"is missing from Rlist")
            a, b = int(ijs[ib, 0]), int(ijs[ib, 1])
            n0, n1 = int(ss[ib]), int(ss[ib + 1])
            ns = int(n1 - n0)
            w = 1.0 / (float(deg[ir]) * float(ns))
            for sh in shifts[n0:n1]:
                jr = rfidx[tuple(int(x) for x in (r + sh))]
                Hfull[jr, a, b] += HR[ir, a, b] * w
        self.HR_full = Hfull

    @property
    def use_ws_distance(self) -> bool:
        return getattr(self, "HR_full", None) is not None

    def __setstate__(self, state):
        """Unpickle cached models safely (v0.3.2 state version)."""
        self.__dict__.update(state)
        for k in ("wsvec_path", "wsvec_info", "Rlist_full", "HR_full"):
            self.__dict__.setdefault(k, None)
        for attr in self._GEOMETRY_CACHE_ATTRS:
            self.__dict__.pop(attr, None)
        for attr in self._ARRAY_ATTRS:
            val = self.__dict__.get(attr)
            if val is not None:
                self.__dict__[attr] = self._readonly(val)
        self.__dict__.setdefault("_cache_version", 0)
        self.__dict__["_cache_version"] += 1

    # ---- basic
    @classmethod
    def from_files(cls, win_path: str, hr_path: str,
                   centres_path: str | None = None,
                   wsvec_path: str | None = None,
                   wsvec_use_ws_distance: bool | None = None):
        win = read_win(win_path)
        hr = read_hr(hr_path)
        tau = None
        src = "atomic-positions (fallback, approximate)"
        if centres_path and os.path.exists(centres_path):
            tau = read_centres(centres_path, hr["num_wann"])
            src = "wannier90_centres.xyz"
        return cls(win, hr, tau, src, wsvec_path=wsvec_path,
                   wsvec_use_ws_distance=wsvec_use_ws_distance)

    @classmethod
    def from_chk(cls, chk_path: str, hr_path: str,
                 centres_path: str | None = None,
                 wsvec_path: str | None = None,
                 wsvec_use_ws_distance: bool | None = None):
        """Build a model when wannier90.win is unavailable.

        The missing win metadata (lattice, k points, num_wann/num_bands,
        mp_grid) is taken from ``wannier90.chk``; consistency with the hr
        file is enforced (num_wann) and the k mesh is validated separately by
        the checkpoint H-consistency check.  The reconstructed ``win`` dict is
        flagged in ``model.win["source"]`` so validation can report it.
        """
        from .chk import read_chk
        chk = read_chk(chk_path)
        hr = read_hr(hr_path)
        if chk["num_wann"] != hr["num_wann"]:
            raise WannierInputError(
                f"num_wann mismatch: chk={chk['num_wann']} "
                f"hr={hr['num_wann']}")
        win = dict(
            num_wann=int(chk["num_wann"]), num_bands=int(chk["num_bands"]),
            lattice=np.asarray(chk["real_lattice"], float),
            kpoints=np.asarray(chk["kpt_red"], float),
            mp_grid=np.asarray(chk["mp_grid"], int),
            kpoint_weights=np.full(len(chk["kpt_red"]), 1.0
                                   / len(chk["kpt_red"])),
            atoms=[], spinors=None,
            source="reconstructed from wannier90.chk (win file missing)")
        tau = None
        src = "atomic-positions (fallback, approximate)"
        if centres_path and os.path.exists(centres_path):
            tau = read_centres(centres_path, hr["num_wann"])
            src = "wannier90_centres.xyz"
        return cls(win, hr, tau, src, wsvec_path=wsvec_path,
                   wsvec_use_ws_distance=wsvec_use_ws_distance)

    @classmethod
    def from_chk_eig(cls, chk_path: str, eig_path: str,
                     win_path: str | None = None):
        """Build a model from ``.chk`` + ``.eig`` only (no ``_hr.dat``).

        H_W(k)=v^dagger diag(eig) v is evaluated on the DFT k-mesh and Fourier
        transformed to H(R).  For a shifted mesh k_i=(n_i+s_i)/N_i, R and
        R+N_i are *not* equivalent; only shifts g=q_i*N_i with q_i*s_i integer
        leave exp(2*pi*i k.R) invariant.  The reconstruction therefore uses one
        residue R_i=0..N_i-1 per direction and only allowed image shifts,
        which reproduces H_W exactly on the mesh.  Between mesh points it is a
        Fourier interpolation of the Wannier Hamiltonian; for shifted meshes
        the coefficients are alias (Dirichlet-kernel) coefficients rather than
        physical Wannier H(R), which is stated in ``win["source"]``.
        """
        from .chk import read_chk, read_eig
        chk = read_chk(chk_path)
        eig = read_eig(eig_path)
        nk = int(chk["num_kpts"])
        nw = int(chk["num_wann"])
        nb = int(chk["num_bands"])
        if eig.shape != (nk, nb):
            raise WannierInputError(
                f"eig shape {eig.shape} != (nk,num_bands)=({nk},{nb}); the "
                f"chk and eig files are not from the same run")
        V = np.asarray(chk["v_matrix"], complex)
        lattice = np.asarray(chk["real_lattice"], float)
        kpts = np.asarray(chk["kpt_red"], float)
        ngrid = tuple(int(x) for x in chk["mp_grid"])

        Hw = np.empty((nk, nw, nw), dtype=complex)
        for ik in range(nk):
            Vk = V[ik]
            Hw[ik] = np.conj(Vk.T) @ (eig[ik].astype(complex)[:, None] * Vk)
            Hw[ik] = 0.5 * (Hw[ik] + np.conj(Hw[ik].T))

        hr, interpolation = _reconstruct_hr(
            kpts, ngrid, lattice, Hw, "reconstructed from chk+eig")
        win = dict(num_wann=nw, num_bands=nb, lattice=lattice,
                   kpoints=kpts, mp_grid=np.asarray(ngrid),
                   kpoint_weights=np.ones(nk) / nk, atoms=[], spinors=None,
                   source=("reconstructed from wannier90.chk+eig "
                           f"({interpolation})"))
        if win_path and os.path.exists(win_path):
            w = read_win(win_path)
            for key in ("num_bands", "lattice", "atoms", "spinors",
                        "mp_grid", "kpoints", "kpoint_weights"):
                if key in w and w[key] is not None:
                    win[key] = w[key]
            win["source"] = ("wannier90.chk+eig Fourier interpolation (+win "
                             "metadata); no hr.dat")
        tau = np.asarray(chk["centres"], float)
        obj = cls(win, hr, tau, "wannier90.chk centres")
        obj.reconstructed = True          # HR is a Fourier reconstruction
        obj.interpolation = interpolation
        return obj

    @classmethod
    def from_u_mat(cls, u_mat_path: str, eig_path: str,
                   win_path: str | None = None,
                   u_dis_path: str | None = None):
        """Build a model from ``seedname_u.mat`` (+ ``_u_dis.mat``) and ``.eig``.

        This is the route for runs that kept ``write_u_matrices = .true.``
        output but no checkpoint.  ``v(k)`` is assembled with exactly the
        bookkeeping of :func:`core.chk.build_v_matrix` (band-major views of U
        and u_dis, outer window ``lwindow``/``ndimwin``), so
        ``H_W(k) = v† diag(eig) v`` and the Fourier reconstruction give the
        same numbers as :meth:`from_chk_eig` for the same run — asserted in
        ``tests/test_u_mat.py`` against a synthetic checkpoint.

        ``win_path`` is required: a ``.u.mat`` file stores only
        ``num_kpts/num_wann/num_bands`` and the matrices — no k coordinates, no
        lattice, no disentangling window — so the mesh geometry needed for
        ``H(R)`` cannot be recovered from it (or from ``.eig``) by inference.
        When ``win_path`` is omitted the wannier90 name
        ``<seedname>.win`` (same directory, ``<seedname>`` from
        ``<seedname>_u.mat``) is used if it exists; otherwise this method
        raises instead of guessing a mesh.

        The outer window is evaluated from ``dis_win_min/max`` (and
        ``dis_froz_min/max`` for the frozen count) by
        :func:`core.u_mat.infer_window`; the decision is recorded in
        ``model.window_info`` and in ``model.win["window_source"]``.  A
        ``u_dis`` file with ``num_bands > num_wann`` and no window information
        raises instead of silently treating the matrix as dense.

        Metadata: ``model.win["source"]`` reads
        ``"reconstructed from wannier90_u.mat+eig"`` (``+u_dis`` when a
        ``_u_dis.mat`` was used), mirroring ``from_chk_eig``;
        ``model.win["win_path"]``/``["win_source"]`` record where the mesh
        metadata came from.
        """
        from .chk import read_eig
        from .u_mat import (read_u_mat, build_v_matrix_from_u, infer_window)

        for label, path in (("u.mat", u_mat_path), ("eig", eig_path),
                            ("u_dis.mat", u_dis_path)):
            if path and not os.path.exists(path):
                raise WannierInputError(f"{label} file not found: {path}")
        win_source = "argument"
        if not win_path:
            seed = _u_mat_seedname(u_mat_path)
            guess = os.path.join(os.path.dirname(os.path.abspath(u_mat_path)),
                                 f"{seed}.win")
            if os.path.exists(guess):
                win_path, win_source = guess, "seedname"
        if not win_path or not os.path.exists(win_path):
            _missing = win_path if win_path else (
                "no <seedname>.win next to the u.mat and no win_path given")
            raise WannierInputError(
                f"from_u_mat needs the .win input (missing: "
                f"{_missing}): a "
                f"u.mat file carries only num_kpts/num_wann/num_bands and the "
                f"matrices, so the k mesh (mp_grid + begin kpoints), the "
                f"lattice and the disentangling window cannot be reconstructed "
                f"from u.mat/.eig. Pass the .win used for the wannier90 run.")

        u = read_u_mat(u_mat_path)
        eig = np.asarray(read_eig(eig_path), float)
        nk_eig, nb_eig = eig.shape
        nw = int(u["nw"])
        if u["nk"] != nk_eig:
            raise WannierInputError(
                f"k-point count mismatch: {u_mat_path} has num_kpts={u['nk']}, "
                f"{eig_path} has {nk_eig} k points; the files are not from the "
                f"same run")
        ud = read_u_mat(u_dis_path) if u_dis_path else None
        if ud is None and nb_eig != nw:
            raise WannierInputError(
                f"{eig_path} has num_bands={nb_eig} but {u_mat_path} is a dense "
                f"{nw} x {nw} matrix (num_bands == num_wann): the disentangling "
                f"matrix is missing. Provide the matching '_u_dis.mat' written "
                f"by wannier90 (write_u_matrices = .true.) and the .win windows")

        w = read_win(win_path)
        if w.get("num_wann") is not None and int(w["num_wann"]) != nw:
            raise WannierInputError(
                f"num_wann mismatch: {win_path} says {int(w['num_wann'])}, "
                f"{u_mat_path} has {nw}")
        if w.get("num_bands") is not None and int(w["num_bands"]) != nb_eig:
            raise WannierInputError(
                f"num_bands mismatch: {win_path} says {int(w['num_bands'])}, "
                f"{eig_path} has {nb_eig}")
        kpts = w.get("kpoints")
        ngrid = w.get("mp_grid")
        if kpts is None or ngrid is None:
            raise WannierInputError(
                f"{win_path}: both 'mp_grid' and a 'begin kpoints' block are "
                f"required to put the eigenvalues on their mesh; one of them is "
                f"missing")
        kpts = np.asarray(kpts, float)
        ngrid = tuple(int(x) for x in ngrid)
        if len(kpts) != nk_eig:
            raise WannierInputError(
                f"k-point count mismatch: {win_path} lists {len(kpts)} k "
                f"points, {eig_path} has {nk_eig}")
        if int(np.prod(ngrid)) != nk_eig:
            raise WannierInputError(
                f"mp_grid={list(ngrid)} gives {int(np.prod(ngrid))} points but "
                f"the eigenvalues cover {nk_eig}; the .win and .eig do not "
                f"belong to the same mesh")
        lattice = np.asarray(w["lattice"], float)

        window_info = None
        lwindow = ndimwin = None
        if w.get("dis_win_min") is not None and w.get("dis_win_max") is not None:
            window_info = infer_window(w, eig)
            if window_info["status"] != "OK":
                raise WannierInputError(
                    f"{win_path}: window inference failed: "
                    f"{window_info['reason']}")
            lwindow = window_info["lwindow"]
            ndimwin = window_info["ndimwin"]
        elif ud is not None and int(ud["nb"]) > nw:
            raise WannierInputError(
                f"{os.path.basename(u_dis_path)} has num_bands={int(ud['nb'])} "
                f"> num_wann={nw} but {win_path} carries no "
                f"dis_win_min/dis_win_max: the disentangling window is unknown, "
                f"so v(k) cannot be assembled. Add dis_win/dis_froz to the .win "
                f"(wannier90 semantics, see core.u_mat.infer_window); the window "
                f"is never guessed")

        v = build_v_matrix_from_u(u, ud, lwindow=lwindow, ndimwin=ndimwin)
        if v.shape != (nk_eig, nb_eig, nw):
            raise WannierInputError(
                f"v(k) has shape {v.shape} but the eigenvalues imply "
                f"(num_kpts, num_bands, num_wann) = ({nk_eig}, {nb_eig}, {nw}); "
                f"the u.mat / u_dis.mat / eig files are not from the same run")

        Hw = np.empty((nk_eig, nw, nw), dtype=complex)
        for ik in range(nk_eig):
            Vk = v[ik]
            Hw[ik] = np.conj(Vk.T) @ (eig[ik].astype(complex)[:, None] * Vk)
            Hw[ik] = 0.5 * (Hw[ik] + np.conj(Hw[ik].T))

        source = ("reconstructed from wannier90_u.mat"
                  + ("+u_dis" if ud is not None else "") + "+eig")
        hr, interpolation = _reconstruct_hr(kpts, ngrid, lattice, Hw, source)
        window_source = ("dense (no u_dis window needed)" if window_info is None
                         else window_info["source"])
        win = dict(num_wann=nw, num_bands=nb_eig, lattice=lattice,
                   kpoints=kpts, mp_grid=np.asarray(ngrid),
                   kpoint_weights=np.ones(nk_eig) / nk_eig,
                   atoms=list(w.get("atoms") or []),
                   spinors=w.get("spinors"),
                   projections=list(w.get("projections") or []),
                   use_bloch_phases=w.get("use_bloch_phases"),
                   dis_win_min=w.get("dis_win_min"),
                   dis_win_max=w.get("dis_win_max"),
                   dis_froz_min=w.get("dis_froz_min"),
                   dis_froz_max=w.get("dis_froz_max"),
                   window_source=window_source,
                   u_mat=u_mat_path,
                   u_dis_mat=u_dis_path,
                   win_path=win_path,
                   win_source=win_source,
                   source=(f"{source} Fourier interpolation ({interpolation})"
                           f" (+win metadata); no chk, no hr.dat"))
        tau = None
        tau_source = "atomic-positions (fallback, approximate)"
        centres_path = _find_centres(win_path, u_mat_path)
        if centres_path is not None:
            try:
                tau = read_centres(centres_path, nw)
                tau_source = f"wannier90 centres ({os.path.basename(centres_path)})"
            except WannierInputError as exc:
                tau = None
                tau_source = (f"atomic-positions (fallback: {centres_path} "
                              f"unusable - {exc})")
        if tau is None:
            try:
                tau = atoms_as_tau(win)
                if centres_path is None:
                    tau_source = "atomic-positions (fallback, approximate)"
            except WannierInputError as exc:
                tau = np.zeros((nw, 3))
                tau_source = (
                    "zeros (no '<seedname>_centres.xyz' and no usable "
                    "atoms/projections in the .win, so the Peierls "
                    f"displacement tensor is not physical: {exc})")
        obj = cls(win, hr, tau, tau_source)
        obj.reconstructed = True          # HR is a Fourier reconstruction
        obj.interpolation = interpolation
        obj.u_mat_path = u_mat_path
        obj.u_dis_path = u_dis_path
        obj.win_path = win_path
        obj.v_matrix = v                 # (nk, num_bands, num_wann)
        obj.eig = eig
        obj.window_info = window_info
        return obj

    @property
    def R_cart(self) -> np.ndarray:
        """Cartesian R vectors (nrpts,3), row vectors R @ lattice.

        Cached against the model state version and invalidated whenever
        ``Rlist`` or ``lattice`` is replaced.
        """
        cached = self.__dict__.get("_R_cart")
        if cached is None:
            cached = self._readonly(self.Rlist @ self.lattice)
            self.__dict__["_R_cart"] = cached
        return cached

    def _Hk_raw(self, k_frac) -> np.ndarray:
        k = np.asarray(k_frac, float).reshape(3)
        if getattr(self, "HR_full", None) is not None:
            phase = np.exp(2j * np.pi * (self.Rlist_full @ k))
            return np.einsum("r,rij->ij", phase, self.HR_full)
        phase = np.exp(2j * np.pi * (self.Rlist @ k))
        return np.einsum("r,rij->ij", phase / self.ndegen, self.HR)

    def Hk(self, k_frac, check: bool = True) -> np.ndarray:
        """H(k) for a single k point (fractional coordinates).

        With ``check=True`` (default) a non-Hermitian result raises
        :class:`HermiticityError` instead of being silently averaged or fed to
        ``eigvalsh``.  ``check=False`` exists for diagnostics that need to
        *measure* the residual.
        """
        H = self._Hk_raw(k_frac)
        if check:
            assert_hermitian(H, k_frac)
        return H

    def _Hk_batch_raw(self, kpts) -> np.ndarray:
        kpts = np.atleast_2d(np.asarray(kpts, float))
        if getattr(self, "HR_full", None) is not None:
            phases = np.exp(2j * np.pi * (kpts @ self.Rlist_full.T))
            return np.einsum("kr,rij->kij", phases, self.HR_full)
        phases = np.exp(2j * np.pi * (kpts @ self.Rlist.T))   # (nk,nrpts)
        return np.einsum("kr,rij->kij", phases / self.ndegen, self.HR)

    def Hk_batch(self, kpts, check: bool = True) -> np.ndarray:
        """H(k) on many k points; ``check`` as in :meth:`Hk`."""
        Hk = self._Hk_batch_raw(kpts)
        if check:
            assert_hermitian(Hk, None, what="H(k) batch")
        return Hk


    def static_bands(self, kpts) -> np.ndarray:
        return np.linalg.eigvalsh(self.Hk_batch(kpts))

    # ---- geometry for Peierls substitution
    def displacement_tensor(self) -> np.ndarray:
        """d_ij(R) = R_cart + tau_j - tau_i, shape (nrpts,nw,nw,3).

        With use_ws_distance the expanded R list is used, so the Peierls
        phase sees the same shortest Bravais vector as the interpolation.
        The cached tensor is invalidated whenever ``Rlist``, ``Rlist_full``,
        ``HR_full``, ``lattice`` or ``tau`` is replaced.
        """
        if getattr(self, "HR_full", None) is not None:
            cached = self.__dict__.get("_d_tensor_full")
            if cached is None:
                Rc = self.Rlist_full @ self.lattice
                shift = (self.tau[None, None, :, :]
                         - self.tau[None, :, None, :])
                cached = self._readonly(Rc[:, None, None, :] + shift)
                self.__dict__["_d_tensor_full"] = cached
            return cached
        cached = self.__dict__.get("_d_tensor")
        if cached is None:
            shift = (self.tau[None, None, :, :]
                     - self.tau[None, :, None, :])
            cached = self._readonly(self.R_cart[:, None, None, :] + shift)
            self.__dict__["_d_tensor"] = cached
        return cached

    # ---- checks
    def hermiticity_errors(self, ktest=None) -> dict:
        """Hermiticity residuals, split by representation.

        ``HR_hermiticity_folded``  : max|H(-R) - H(R)^dag| on the *folded* R
            set from ``_hr.dat``.  ``None`` when that set is not closed under
            R -> -R, in which case the residual is *undefined* (reporting 0.0
            there used to be a false PASS).
        ``Hk_hermiticity_expanded`` : max|H(k) - H(k)^dag|, evaluated through
            :meth:`_Hk_batch_raw` so it covers ``HR_full`` (wsvec-expanded)
            models as well.  The probe mesh includes **off-mesh** k points:
            wsvec shifts are integer supercell vectors, so at any k with
            k*mp_grid integral the shift phases are all 1 and the expansion
            is invisible -- an on-mesh-only probe cannot detect a one-sided
            wsvec block set.
        """
        Ridx = {tuple(r): i for i, r in enumerate(self.Rlist)}
        err_hr = 0.0
        unpaired = []
        for i, r in enumerate(self.Rlist):
            j = Ridx.get(tuple(-r))
            if j is None:
                unpaired.append(tuple(int(x) for x in r))
                continue
            err_hr = max(err_hr, float(np.max(np.abs(self.HR[i]
                                                     - self.HR[j].conj().T))))
        folded = None if unpaired else err_hr
        if ktest is None:
            ktest = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0],
                              [0.25, 0.25, 0.0],
                              # off-mesh probes: make the wsvec shifts visible
                              [0.137, 0.083, 0.021],
                              [0.3211, 0.1129, 0.0473]])
        ktest = np.atleast_2d(np.asarray(ktest, float))
        per_k = [float(np.max(np.abs(H - H.conj().T)))
                 for H in self._Hk_batch_raw(ktest)]
        err_k = max(per_k)
        return dict(
            HR_hermiticity_folded=folded,
            HR_hermiticity=folded,          # legacy alias, same semantics
            n_unpaired_R=len(unpaired),
            unpaired_R=unpaired[:8],
            Hk_hermiticity=err_k,           # legacy alias
            Hk_hermiticity_expanded=err_k,
            Hk_per_k=np.asarray(per_k),
            ktest=ktest,
            wsvec_expanded=getattr(self, "HR_full", None) is not None,
        )


    def ndegen_consistency(self) -> dict:
        """Check that R and -R pairs share the same degeneracy factor."""
        Ridx = {tuple(r): i for i, r in enumerate(self.Rlist)}
        bad = 0
        for i, r in enumerate(self.Rlist):
            j = Ridx.get(tuple(-r))
            if j is not None and self.ndegen[i] != self.ndegen[j]:
                bad += 1
        return dict(ndegen_mismatch=bad, ndegen_min=int(self.ndegen.min()),
                    ndegen_max=int(self.ndegen.max()))
