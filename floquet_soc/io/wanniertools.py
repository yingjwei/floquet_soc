# -*- coding: utf-8 -*-
"""Input-file generation for WannierTools (single generator).

WannierTools reads a Fortran namelist + card-deck file (``wt.in``).  Two
conventions are easy to get wrong and are therefore generated here, never by
hand in workflow scripts:

* ``PROJECTORS`` must hold **one entry per atom** (not per Wannier function).
  With ``SOC = 1`` every entry counts spatial orbitals and WannierTools
  expands each into two spinor states, so ``sum(PROJECTORS) == num_wann / 2``
  for a spinor Wannier model.  The per-atom counts are derived from the
  ``projections`` block of ``wannier90.win`` (or from the Wannier centres
  when the projection block is absent) and are checked against ``num_wann``;
  if they cannot be derived unambiguously the result is ``NEEDS_INPUT``
  instead of a file that silently mislabels the basis.
* The file is written with Unix line endings (LF); WannierTools' list-directed
  Fortran input is sensitive to stray CR bytes on Linux.

Nothing in this module runs WannierTools or claims that a generated file has
been validated.  A generated file carries ``validation_status =
"NOT_VALIDATED"``; running the executable is recorded separately by
:func:`run_wanniertools` (exit code + detected version).
"""
from __future__ import annotations

import os
import re
import subprocess

import numpy as np

from ..core.wannier import count_projection_functions


class WTInputError(RuntimeError):
    """wt.in cannot be generated from the available model data."""


DEFAULT_2D_KPATH = [("G", [0.0, 0.0, 0.0]), ("X", [0.5, 0.0, 0.0]),
                    ("S", [0.5, 0.5, 0.0]), ("Y", [0.0, 0.5, 0.0]),
                    ("G", [0.0, 0.0, 0.0])]

_SPECIAL_LABELS = {"G": "G", "GAMMA": "G", "M": "M", "K": "K", "K'": "Kp",
                   "KP": "Kp", "X": "X", "Y": "Y", "S": "S"}


def _atoms(win):
    out = []
    for entry in (win.get("atoms") or []):
        symbol, pos = entry[0], np.asarray(entry[1], float).reshape(3)
        out.append((str(symbol), pos))
    return out


def _parse_projection_sites(win):
    """Per-element and per-site orbital counts from ``begin projections``.

    Returns ``(per_elem, site_groups)`` where ``per_elem[elem]`` is the
    number of spatial orbitals from element-only lines (apply to every atom
    of that element) and ``site_groups`` is a list of
    ``(elem, position_or_None, count)``.  Lines carrying an explicit site
    (``N: pz : 0.0,0.0,0.0``) are kept separately so they can be matched to
    the closest atom.
    """
    per_elem = {}
    site_groups = []
    for raw in (win.get("projections") or []):
        line = str(raw).strip()
        if not line or ":" not in line:
            continue
        parts = [p.strip() for p in line.split(":")]
        elem = parts[0]
        spec = parts[1] if len(parts) > 1 else ""
        n = count_projection_functions(spec)
        if n <= 0:
            continue
        site = None
        if len(parts) >= 3 and parts[2]:
            try:
                site = np.array([float(x) for x in
                                 re.split(r"[,\s]+", parts[2]) if x],
                                float)
                if site.size != 3:
                    site = None
            except ValueError:
                site = None
        if site is None:
            per_elem[elem] = per_elem.get(elem, 0) + n
        else:
            site_groups.append((elem, site, n))
    return per_elem, site_groups


def projector_counts(model):
    """Derive per-atom WannierTools projector counts (spatial orbitals).

    Returns ``(counts, source, messages)`` where ``counts`` has one positive
    integer per atom (``None`` if it cannot be derived).  ``source`` names the
    rule that succeeded: ``"projections"`` (``wannier90.win`` projection
    block) or ``"wannier-centres"`` (Wannier centres matched to atoms).  All
    consistency checks are recorded in ``messages``.
    """
    win = getattr(model, "win", None) or {}
    atoms = _atoms(win)
    nw = int(getattr(model, "nw", win.get("num_wann") or 0))
    messages = []
    if not atoms:
        return None, None, ["no ATOM_POSITIONS: wannier90.win has no "
                            "'begin atoms_*' block"]
    spinor = bool(win.get("spinors") or win.get("spinor"))
    nspin = 2 if spinor else 1
    if nw <= 0:
        return None, None, ["num_wann is unknown"]
    if nw % nspin:
        messages.append(f"num_wann={nw} is not divisible by spinor factor "
                        f"{nspin}")

    # ---- rule 1: projection block ---------------------------------------
    per_elem, sites = _parse_projection_sites(win)
    if per_elem or sites:
        counts = []
        ok = True
        for elem, pos in atoms:
            if sites:
                matched = [(np.linalg.norm(pos - s[1]), s[2])
                           for s in sites if s[0] == elem]
                near = [n for d, n in matched if d < 0.5]
                if near:
                    counts.append(int(sum(near)))
                    continue
            if elem in per_elem:
                counts.append(int(per_elem[elem]))
            elif sites:
                # maybe element-only line absent for this element
                ok = False
                messages.append(f"atom {elem} at {pos.tolist()} has no "
                                f"projection line")
            else:
                ok = False
                messages.append(f"element {elem!r} not present in the "
                                f"projections block")
        if ok and all(c > 0 for c in counts):
            if sum(counts) * nspin == nw:
                return counts, "projections", messages
            messages.append(
                f"projections give {sum(counts)} spatial orbitals/atom-total "
                f"({sum(counts)}*{nspin}={sum(counts) * nspin}) != "
                f"num_wann={nw}")
        elif ok:
            messages.append("some atoms received zero projectors from the "
                            "projections block")

    # ---- rule 2: Wannier centres matched to atoms ------------------------
    tau = getattr(model, "tau", None)
    if tau is not None:
        tau = np.asarray(tau, float)
        if tau.shape == (nw, 3) and np.all(np.isfinite(tau)):
            dist = np.linalg.norm(tau[:, None, :] - np.array(
                [p for _e, p in atoms])[None, :, :], axis=2)
            nearest = np.argmin(dist, axis=1)
            min_d = dist[np.arange(nw), nearest]
            if len(atoms) and float(np.max(min_d)) <= 0.1:
                assigned = [int(np.sum(nearest == ia)) for ia in range(len(atoms))]
                if all(a > 0 and a % nspin == 0 for a in assigned):
                    counts = [a // nspin for a in assigned]
                    if sum(counts) == nw // nspin:
                        return counts, "wannier-centres", messages
                messages.append(
                    "Wannier centres do not partition into positive "
                    f"per-atom multiples of {nspin}: {assigned}")
            else:
                messages.append(
                    "Wannier centres are not localized on atoms "
                    f"(max distance {float(np.max(min_d)):.3f} Ang); "
                    "cannot assign projectors by centre matching")
    messages.append("per-atom PROJECTORS could not be derived consistently "
                    "with num_wann")
    return None, None, messages


def _surface_indices(surface):
    if surface is None:
        return None
    if isinstance(surface, str):
        key = surface.strip().lower()
        mapping = {"a1": (1, 0, 0), "a2": (0, 1, 0), "a3": (0, 0, 1),
                   "b1": (1, 0, 0), "b2": (0, 1, 0), "b3": (0, 0, 1)}
        if key in mapping:
            return mapping[key]
        raise WTInputError(
            f"unknown surface {surface!r}; use a1/a2/a3 or three integers")
    vec = [int(x) for x in surface]
    if len(vec) != 3:
        raise WTInputError(
            f"surface normal needs 3 integer indices, got {surface!r}")
    return tuple(vec)


def _kpath_lines(kpath):
    """Normalise a k-path to ``[(label, (kx, ky, kz)), ...]``."""
    out = []
    for seg in (kpath or []):
        if isinstance(seg, dict):
            label = seg.get("label", "K")
            k = seg.get("k")
        elif len(seg) == 2:
            label, k = seg[0], seg[1]
        else:  # [label, kx, ky, kz]
            label, k = seg[0], seg[1:4]
        label = str(label)
        label = _SPECIAL_LABELS.get(label.upper(), label)
        out.append((label, tuple(float(x) for x in k)))
    return out


def build_wt_input(model, *, hrfile="effective_hr.dat", num_occupied=None,
                   fermi_ev=None, bulk_kpath=None, slab_kpath=None,
                   slab=False, nslab=10, surface=None, surface_indices=None,
                   nk=(101, 101, 1), omega=(-2.0, 2.0, 401),
                   package="VASP", bulk_band=None, dos=False,
                   hrfile_exists=None, extra_flags=None):
    """Build a WannierTools ``wt.in`` text and a complete status report.

    Missing mandatory data (projectors, lattice, ``num_occupied``, Fermi
    level, slab surface) never aborts: the file is still produced with clear
    ``! MISSING:`` comments and ``status = "NEEDS_INPUT"``.  A file whose
    inputs are all present has ``status = "READY"`` -- which only states that
    the file content is complete, not that WannierTools was run:
    ``validation_status`` is always ``"NOT_VALIDATED"`` until
    :func:`run_wanniertools` records a successful execution.

    Parameters
    ----------
    num_occupied : int
        Number of occupied **spinor bands** (equals ``num_electrons`` for a
        non-spin-polarized SOC calculation).  This is ``NumOccupied`` in
        WannierTools, distinct from ``num_wann`` (basis size).
    fermi_ev : float
        Fermi level in eV (energy zero of the exported ``_hr.dat``).
    bulk_kpath, slab_kpath : list of ``[label, kx, ky, kz]``
        Explicit k paths.  When omitted the documented 2D default
        G-X-S-Y-G is used and flagged in ``notes``.
    """
    win = getattr(model, "win", None) or {}
    missing = []
    notes = []
    atoms = _atoms(win)
    lattice = win.get("lattice")
    if lattice is None:
        lattice = getattr(model, "lattice", None)
    if lattice is None:
        missing.append("LATTICE (unit cell not available on the model)")
        lattice = np.eye(3)
    else:
        lattice = np.asarray(lattice, float)
        if lattice.shape != (3, 3) or not np.all(np.isfinite(lattice)):
            missing.append(f"LATTICE (invalid shape {lattice.shape})")
            lattice = np.eye(3)
    nw = int(getattr(model, "nw", win.get("num_wann") or 0))
    spinor = bool(win.get("spinors") or win.get("spinor"))
    soc = 1 if spinor else 0
    if not atoms:
        missing.append("ATOM_POSITIONS (no atoms block in wannier90.win)")
    counts, p_source, p_msgs = projector_counts(model)
    if counts is None:
        missing.append("PROJECTORS (" + "; ".join(p_msgs) + ")")
        counts = []
    else:
        if sum(counts) * (2 if spinor else 1) != nw:
            missing.append(
                f"PROJECTORS sum {sum(counts)} x spinor factor "
                f"{2 if spinor else 1} != num_wann={nw}")
    if num_occupied is None:
        missing.append("NumOccupied (num_occupied / num_electrons not given)")
        nocc_txt = "0"
    else:
        nocc_txt = str(int(num_occupied))
        if not 1 <= int(num_occupied) <= nw:
            missing.append(
                f"NumOccupied={num_occupied} outside 1..num_wann={nw}")
    if fermi_ev is None:
        missing.append("E_FERMI (fermi_ev not provided)")
        fermi_txt = "0.0"
    else:
        fermi_txt = f"{float(fermi_ev):.8f}"
    if hrfile_exists is not None and not os.path.exists(hrfile_exists):
        missing.append(f"Hrfile {hrfile!r} not found at {hrfile_exists}")
    if extra_flags:
        notes.append(f"extra CONTROL flags ignored: {sorted(extra_flags)}")

    # ---- k paths / slab --------------------------------------------------
    bulk = _kpath_lines(bulk_kpath) if bulk_kpath else []
    slabp = _kpath_lines(slab_kpath) if slab_kpath else []
    if not bulk:
        bulk = _kpath_lines(DEFAULT_2D_KPATH)
        notes.append("bulk_kpath not given; using default 2D G-X-S-Y-G")
    if slab and not slabp:
        slabp = bulk
        notes.append("slab_kpath not given; reusing the bulk path")
    surf = None
    if surface_indices is not None:
        surf = _surface_indices(surface_indices)
    elif surface is not None:
        surf = _surface_indices(surface)
    if slab and surf is None:
        missing.append("SURFACE (slab calculation requested without a "
                       "surface normal)")
    if bulk_band is None:
        bulk_band = not slab
    status = "NEEDS_INPUT" if missing else "READY"

    lines = []
    w = lines.append
    w("! Generated by floquet_soc.io.wanniertools (single wt.in generator)")
    w(f"! file_status: {status}; validation_status: NOT_VALIDATED "
      f"(WannierTools was not run by this writer)")
    w(f"! Hrfile: {hrfile} (first-order van Vleck effective model, "
      f"ndegen = 1, complex)")
    w(f"! projector_source: {p_source or 'unavailable'}; num_wann = {nw}; "
      f"SOC = {soc}")
    for note in notes:
        w(f"! NOTE: {note}")
    for miss in missing:
        w(f"! MISSING: {miss}")
    w("&TB_FILE")
    w(f"  Hrfile = '{hrfile}'")
    w(f"  Package = '{package}'")
    w("/")
    w("&CONTROL")
    w(f"  BulkBand_calc = {'T' if bool(bulk_band) else 'F'}")
    w(f"  DOS_calc = {'T' if bool(dos) else 'F'}")
    w(f"  SlabBand_calc = {'T' if slab else 'F'}")
    w(f"  SlabSS_calc = {'T' if slab else 'F'}")
    w("  SlabArc_calc = F")
    w("  SlabSpintexture_calc = F")
    w("  wanniercenter_calc = F")
    w("/")
    w("&SYSTEM")
    w(f"  NSLAB = {int(nslab)}")
    w(f"  NumOccupied = {nocc_txt}"
      + ("  ! MISSING" if num_occupied is None else
         "  ! occupied spinor bands"))
    w(f"  SOC = {soc}")
    w(f"  E_FERMI = {fermi_txt}"
      + ("  ! MISSING" if fermi_ev is None else ""))
    w("/")
    w("&PARAMETERS")
    w(f"  OmegaNum = {int(omega[2])}")
    w(f"  OmegaMin = {float(omega[0]):.6f}")
    w(f"  OmegaMax = {float(omega[1]):.6f}")
    w(f"  Nk1 = {int(nk[0])}")
    w(f"  Nk2 = {int(nk[1])}")
    w(f"  Nk3 = {int(nk[2])}")
    w("  NP = 1")
    w("/")
    w("LATTICE")
    w("Angstrom")
    for row in lattice:
        w("  %18.12f %18.12f %18.12f" % tuple(float(x) for x in row))
    w("ATOM_POSITIONS")
    w("Cartesian")
    for symbol, pos in atoms:
        w("  %16.10f %16.10f %16.10f   ! %s" % (pos[0], pos[1], pos[2],
                                                symbol))
    w("PROJECTORS")
    w("  " + (" ".join(str(int(c)) for c in counts) if counts else "0"))
    tau = getattr(model, "tau", None)
    if tau is not None:
        w("WANNIER_CENTRES")
        w("Cartesian")
        for row in np.asarray(tau, float).reshape(-1, 3):
            w("  %16.10f %16.10f %16.10f" % tuple(row))
    if surf is not None:
        w("SURFACE")
        w(f"  {surf[0]} {surf[1]} {surf[2]}")
    active_path = slabp if slab else bulk
    w("KPATH")
    for label, k in active_path:
        w(f"  {label} {k[0]:.10f} {k[1]:.10f} {k[2]:.10f}")
    if slab:
        w("! BULK_KPATH (for reference, not used by the slab run):")
        for label, k in bulk:
            w(f"!   {label} {k[0]:.10f} {k[1]:.10f} {k[2]:.10f}")
    else:
        w("! SLAB_KPATH (for reference, not used by the bulk run):")
        for label, k in slabp:
            w(f"!   {label} {k[0]:.10f} {k[1]:.10f} {k[2]:.10f}")
    text = "\n".join(lines) + "\n"
    return dict(status=status, file_status=status, ready=status == "READY",
                missing=missing, notes=notes, text=text,
                validation_status="NOT_VALIDATED",
                num_wann=nw, soc=soc, num_occupied=num_occupied,
                fermi_ev=fermi_ev, projector_source=p_source,
                projector_counts=list(counts),
                num_atoms=len(atoms),
                num_projectors=int(sum(counts)) if counts else 0,
                atoms=[dict(symbol=s, position=[float(x) for x in p])
                       for s, p in atoms],
                surface=list(surf) if surf is not None else None,
                bulk_kpath=[[lab, list(k)] for lab, k in bulk],
                slab_kpath=[[lab, list(k)] for lab, k in slabp])


def write_wt_in(path, model, **kwargs):
    """Write ``wt.in`` with LF endings; returns the :func:`build_wt_input` dict."""
    report = build_wt_input(model, **kwargs)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(report["text"])
    report["path"] = os.path.abspath(path)
    return report


def detect_wt_version(executable, timeout=15):
    """Best-effort WannierTools version string from ``--version``/``-v``."""
    for flag in ("--version", "-v"):
        try:
            out = subprocess.run([executable, flag], capture_output=True,
                                 text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            continue
        blob = ((out.stdout or "") + "\n" + (out.stderr or "")).strip()
        for line in blob.splitlines():
            line = line.strip()
            if line and re.search(r"\d", line):
                return line[:200]
    return "unknown"


def run_wanniertools(executable, workdir, *, wt_in="wt.in", timeout=None):
    """Run WannierTools in ``workdir`` and record version + exit code.

    WannierTools reads ``wt.in`` from its working directory.  The returned
    dict is a *run record* only: ``validation_status`` stays
    ``"NOT_VALIDATED"`` because a zero exit code does not by itself verify
    the physical results; compare the generated bands/WCC against the
    independent solver before accepting them.
    """
    exe = os.path.abspath(executable)
    wd = os.path.abspath(workdir)
    version = detect_wt_version(exe)
    if not os.path.isfile(os.path.join(wd, wt_in)):
        return dict(status="NEEDS_INPUT", validation_status="NOT_VALIDATED",
                    executable=exe, workdir=wd, wt_in=wt_in,
                    wt_version=version, exit_code=None,
                    reason=f"{wt_in} not found in {wd}")
    try:
        proc = subprocess.run([exe], cwd=wd, capture_output=True, text=True,
                              timeout=timeout)
        rc = int(proc.returncode)
        tail = ((proc.stdout or "")[-2000:], (proc.stderr or "")[-2000:])
    except subprocess.TimeoutExpired as exc:
        rc = None
        tail = (str(exc), "")
    except OSError as exc:
        return dict(status="BLOCKED", validation_status="NOT_VALIDATED",
                    executable=exe, workdir=wd, wt_in=wt_in,
                    wt_version=version, exit_code=None, reason=str(exc))
    return dict(status="RAN" if rc == 0 else "FAILED",
                validation_status="NOT_VALIDATED",
                executable=exe, workdir=wd, wt_in=wt_in,
                wt_version=version, exit_code=rc,
                stdout_tail=tail[0], stderr_tail=tail[1])
