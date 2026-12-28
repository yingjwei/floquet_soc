# -*- coding: utf-8 -*-
"""v0.4.8 user-facing workflow: one input file, lean outputs, resumable scans.

The physics core (Wannier interpolation, Peierls coupling, first-order van
Vleck effective Hamiltonian, Sambe/time-evolution solvers, effective-HR
export and read-back) is called unchanged from v0.3.2.  This module only
orchestrates input discovery, calculation modes, honest validity diagnostics,
output levels, progress reporting and parameter scans.
"""
from __future__ import annotations

import csv
import ctypes
import ctypes.util
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

from ..core.band_data import BandData, resolve_energy_reference, vbm_from_data
from ..core.geometry import kpath_distance, sym_node_indices
from ..core.model_factory import (build_model, kpath_from_cfg,
                                   numerics_from_cfg, resolve_config_paths)
from ..core.plot_config import PlotConfig
from ..core.wannier import estimate_hr_export_resources, read_hr, write_hr
from ..core.wannier_discovery import resolve_wannier_files
from ..drives.peierls import (Drive, DriveConfigError, drive_from_cfg,
                             peierls_hr_components, resolve_a_ref)
from ..solvers.effective import effective_hamiltonian
from ..solvers.effective_hr import effective_real_space
from ..solvers.validity import ValidityThresholds, normalize_status
from ..band_plot import render, mode_filename
from ..version import __version__, __release__, ALGORITHM_VERSION
from .dressed_export import _bands_from_hr, _gap_metrics, DEFAULT_FALLBACK_KPATH
from .validity_diag import (DiagnosticsError, evaluate_validity,
                            compute_exact_solvers)

DEFAULT_OUT = "results"
OUTPUT_LEVELS = ("minimal", "standard", "debug")
CALC_MODES = ("fast", "standard", "rigorous")
V040_CALC_NAMES = ("validate", "bands", "export_dressed", "field_scan")
CACHE_SCHEMA = "floquet_soc.v043.scan/1"
PLOT_MODES = ("static", "effective", "overlay", "zoom",
              "field_compare", "gap_vs_field", "gap_map")


class V040Error(RuntimeError):
    """Configuration or execution error in the v0.4.x workflow."""


# --------------------------------------------------------------------- utils
def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_number(value, name, *, positive=False, nonnegative=False):
    """Return a finite float or raise a concise V040Error input message."""
    if isinstance(value, bool):
        raise V040Error(f"{name} must be a finite number, got {value!r}")
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise V040Error(f"{name} must be a finite number, got {value!r}") from exc
    if not np.isfinite(v):
        raise V040Error(f"{name} must be a finite number, got {value!r}")
    if positive and v <= 0.0:
        raise V040Error(f"{name} must be > 0, got {value!r}")
    if nonnegative and v < 0.0:
        raise V040Error(f"{name} must be >= 0, got {value!r}")
    return v


def _validate_nk(nk, name="k mesh"):
    """Validate a three-component positive-integer k mesh."""
    if isinstance(nk, (str, bytes)) or not hasattr(nk, "__len__") or len(nk) != 3:
        raise V040Error(
            f"{name} must contain three positive integers, got {nk!r}")
    out = []
    for item in nk:
        if isinstance(item, bool):
            raise V040Error(
                f"{name} must contain three positive integers, got {nk!r}")
        try:
            v = float(item)
        except (TypeError, ValueError) as exc:
            raise V040Error(
                f"{name} must contain three positive integers, got {nk!r}"
            ) from exc
        if (not np.isfinite(v)) or (v != int(v)) or int(v) < 1:
            raise V040Error(
                f"{name} must contain three positive integers, got {nk!r}")
        out.append(int(v))
    return out


def _drive_from_cfg_checked(cfg, model):
    """Build a drive, converting user-facing Drive errors to V040Error."""
    try:
        return drive_from_cfg(cfg, model)
    except (DriveConfigError, ValueError) as exc:
        raise V040Error(str(exc)) from exc


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


def _dump_json(path, obj):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(_to_jsonable(obj), handle, indent=2, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _model_fingerprint(model, cfg):
    """Stable content hash of model arrays and all Wannier input files.

    Includes the wsvec-expanded ``HR_full`` / ``Rlist_full`` / ``ndegen_full``
    arrays used by the Peierls solver, so a change in wsvec or in any input
    file invalidates every cached scan point.
    """
    h = hashlib.sha256()
    h.update(f"num_wann={int(model.nw)}".encode())
    for name in ("HR", "Rlist", "ndegen", "HR_full", "Rlist_full",
                 "ndegen_full", "lattice", "tau", "wsvec", "displacement"):
        arr = getattr(model, name, None)
        if arr is None:
            continue
        arr = np.asarray(arr)
        if arr.dtype.kind not in "biufc":
            continue
        h.update(name.encode())
        h.update(str(arr.shape).encode())
        h.update(np.ascontiguousarray(arr).tobytes())
    for key, suffix in (("win", ".win"), ("hr", "_hr.dat"),
                        ("centres", "_centres.xyz"), ("wsvec", "_wsvec.dat"),
                        ("chk", ".chk"), ("eig", ".eig"), ("spn", ".spn"),
                        ("wout", ".wout")):
        p = (cfg.get("files") or {}).get(key)
        if p and os.path.isfile(p):
            h.update((key + ":" + os.path.basename(p)).encode())
            h.update(_sha256_file(p).encode())
    # Also hash every file present under the discovered seedname root, so an
    # explicit override or a changed .win/.chk cannot silently leave a stale key.
    root = cfg.get("root") or cfg.get("_root")
    seed = cfg.get("seedname") or "wannier90"
    if root and os.path.isdir(root):
        for fn in sorted(os.listdir(root)):
            if fn.lower().startswith(seed.lower()):
                full = os.path.join(root, fn)
                if os.path.isfile(full):
                    h.update(fn.encode())
                    h.update(_sha256_file(full).encode())
    return h.hexdigest()[:20]


def _set_threads(n):
    """Apply a thread limit to env vars *and* already-loaded BLAS libraries.

    Setting environment variables after NumPy/SciPy have been imported does
    not limit OpenBLAS/MKL.  We therefore also invoke the native thread
    setters on loaded libraries via ctypes (no extra dependency) and report
    which libraries were actually controlled.
    """
    if n is None:
        return None
    n = int(n)
    if n < 1:
        raise V040Error(f"threads must be >= 1, got {n}")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = str(n)
    controlled = []
    candidates = []
    # Linux: libraries already mapped into this process.
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                path = line.split()[-1] if line.split() else ""
                if (".so" in path and any(
                        k in path.lower() for k in
                        ("openblas", "mkl_rt", "blis", "libiomp", "libgomp"))):
                    candidates.append(path)
    except OSError:
        pass
    # Windows / macOS: bundled wheel libraries next to numpy and scipy.
    for pkg in ("numpy", "scipy"):
        try:
            mod = __import__(pkg)
            sp_dir = os.path.dirname(os.path.dirname(
                os.path.abspath(mod.__file__)))
            for libdir in (sp_dir + f"/{pkg}.libs",
                           os.path.join(sp_dir, pkg + ".libs")):
                for pattern in ("*openblas*.dll", "*openblas*.so",
                                "*openblas*.dylib", "*mkl_rt*"):
                    candidates.extend(glob.glob(os.path.join(libdir, pattern)))
        except Exception:                                  # noqa: BLE001
            pass
    for libname in ("mkl_rt", "openblas"):
        found = ctypes.util.find_library(libname)
        if found:
            candidates.append(found)
    seen = set()
    for path in candidates:
        if path in seen or not os.path.isfile(path):
            continue
        seen.add(path)
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for sym in ("scipy_openblas_set_num_threads64_",
                    "openblas_set_num_threads64_",
                    "openblas_set_num_threads",
                    "mkl_set_num_threads", "omp_set_num_threads"):
            fn = getattr(lib, sym, None)
            if fn is None:
                continue
            try:
                fn.argtypes = [ctypes.c_int]
                fn(ctypes.c_int(n))
                label = f"{os.path.basename(path)}:{sym}"
                if label not in controlled:
                    controlled.append(label)
                break
            except (OSError, ValueError):
                continue
    return dict(requested=n, env_set=True, controlled=controlled,
                native=bool(controlled))


class Progress:
    """Lightweight terminal + log progress reporter (headless Linux safe).

    ``update`` advances discrete workflow *stages* (or scan points), while
    ``sample`` reports k-point sampling inside a stage without changing the
    stage count.  The two counters are deliberately separate so the stage
    numerator can never exceed its denominator and the remaining time can
    never become negative.
    """

    def __init__(self, total, log_path=None, label="stages", stream=None):
        self.total = max(1, int(total))
        self.done = 0
        self.t0 = time.perf_counter()
        self.log_path = log_path
        self.stream = stream or sys.stdout
        self.label = label
        self.phase = ""
        self.log(f"floquet-soc {__version__} | algorithm {ALGORITHM_VERSION}")

    def log(self, message):
        line = f"[{time.perf_counter() - self.t0:7.1f}s] {message}"
        print(line, file=self.stream, flush=True)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def start(self, phase, detail=""):
        self.phase = phase
        self.log(f"phase: {phase}" + (f" | {detail}" if detail else ""))

    def update(self, *, cache_hit=False, detail=""):
        if self.done < self.total:
            self.done += 1
        elapsed = max(0.0, time.perf_counter() - self.t0)
        remaining = max(0, self.total - self.done)
        eta = (elapsed / self.done * remaining) if (self.done > 0 and remaining) else 0.0
        frac = 100.0 * self.done / self.total
        bits = [f"{self.phase}", f"{self.done}/{self.total} {self.label} "
                f"({frac:.0f}%)", f"elapsed={elapsed:.1f}s",
                f"eta={max(0.0, eta):.1f}s",
                f"cache={'HIT' if cache_hit else 'MISS'}"]
        if detail:
            bits.append(detail)
        self.log(" | ".join(bits))

    def sample(self, phase, done, total, detail=""):
        """Report sub-stage k-point sampling without advancing stages."""
        total = max(1, int(total))
        done = min(max(0, int(done)), total)
        frac = 100.0 * done / total
        message = (f"{phase} | sampling {done}/{total} k-points "
                   f"({frac:.0f}%)")
        if detail:
            message += f" | {detail}"
        self.log(message)

    def finish(self):
        if self.done < self.total:
            self.done = self.total
            elapsed = max(0.0, time.perf_counter() - self.t0)
            self.log(f"{self.phase} | {self.done}/{self.total} {self.label} "
                     f"(100%) | elapsed={elapsed:.1f}s | eta=0.0s")


# ------------------------------------------------------------------ input
def load_v040_input(path, *, root=None, output_level=None, calc_mode=None,
                    overwrite=False, resume=False):
    """Parse a v0.4.x ``floquet.in`` and discover Wannier files."""
    from ..core.input_file import parse_input

    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise V040Error(
            f"input file not found: {path}; run 'floquet-soc init' to create "
            "a minimal template, or 'floquet-soc example' for a public case")
    with open(path, encoding="utf-8-sig") as fh:
        text = fh.read()
    cfg = parse_input(text, source=path)
    cfg["_config_dir"] = os.path.dirname(path)
    base = root if root is not None else cfg.get("root")
    if base is None:
        base = cfg.get("_config_dir")
    else:
        base = os.path.normpath(os.path.join(cfg["_config_dir"],
                                             os.path.expanduser(
                                                 os.path.expandvars(str(base)))))
    cfg["root"] = base
    cfg["_root"] = base
    resolve_config_paths(cfg)
    discovery = resolve_wannier_files(cfg)
    if not cfg.get("kind"):
        seed = cfg.get("seedname") or "wannier90"
        raise V040Error(
            f"no Wannier90 model found in root={base} for "
            f"seedname={seed!r}: expected {seed}.win and {seed}_hr.dat "
            f"(or {seed}.chk); set 'seedname', 'root' or explicit file "
            "keywords, or use 'kind = analytic'")
    resolve_config_paths(cfg)
    from ..core.config_schema import ConfigSchema
    ConfigSchema.from_dict(cfg)
    cfg["output_level"] = output_level or cfg.get("output_level") or "standard"
    if cfg["output_level"] not in OUTPUT_LEVELS:
        raise V040Error(f"output_level must be one of {OUTPUT_LEVELS}")
    cfg["calc_mode"] = calc_mode or cfg.get("calc_mode") or "standard"
    if cfg["calc_mode"] not in CALC_MODES:
        raise V040Error(f"calc_mode must be one of {CALC_MODES}")
    cfg["overwrite"] = bool(overwrite or cfg.get("overwrite", False))
    cfg["resume"] = bool(resume or cfg.get("resume", False))
    cfg["_input_path"] = path
    cfg["_input_sha256"] = _sha256_file(path)
    cfg["_discovery"] = discovery
    return cfg


def _effective_params(cfg, model):
    """Solver settings for the chosen calculation mode (recorded verbatim)."""
    num = numerics_from_cfg(cfg, model)
    mode = cfg["calc_mode"]
    pmax = int(num.get("pmax", 4))
    n_step = int(num.get("n_step", 150))
    m_sp = int(num.get("m_sp", 16))
    nk_seg = int(cfg.get("nk_seg", 40))
    fs = dict(cfg.get("field_scan") or {})
    do_exact = bool(fs.get("do_exact", False))
    do_quasi = bool(fs.get("do_quasi", False))
    if mode == "fast":
        pmax = min(pmax, 3)
        n_step = min(n_step, 80)
        nk_seg = max(4, min(nk_seg, 20))
        m_sp = min(m_sp, 8)
    elif mode == "rigorous":
        refine = fs.get("refine_nk")
        if refine:
            nk_seg = max(nk_seg, int(refine[0]))
        pmax = max(pmax, 5)
        n_step = max(n_step, 300)
    return dict(mode=mode, pmax=pmax, n_step=n_step, m_sp=m_sp,
                nk_seg=nk_seg, do_exact=do_exact, do_quasi=do_quasi,
                exact_n_harm=int(fs.get("exact_n_harm", min(3, m_sp))),
                solver=("first-order van Vleck + real-space HR convolution"
                        if do_exact else "first-order van Vleck"),
                n_photons=pmax)


def _kpath_and_data(cfg, model, energies_static, energies_eff, params,
                    e_ref, energy_reference, occ=None):
    kpts, labels = kpath_from_cfg(cfg, nk_seg=params["nk_seg"])
    if kpts is None:
        kpts, labels = kpath_from_cfg(DEFAULT_FALLBACK_KPATH,
                                      nk_seg=params["nk_seg"])
    kpts = np.asarray(kpts, float)
    lat = np.asarray(model.lattice, float)
    nodes = sym_node_indices(len(kpts), labels, nk_seg=params["nk_seg"])
    meta = dict(num_occupied_bands=occ)
    common = dict(x=kpath_distance(kpts, lat), kpts=kpts,
                  labels=list(labels or []), node_indices=nodes, lattice=lat,
                  energy_reference=energy_reference, e_ref=e_ref,
                  name=cfg.get("name", "material"), metadata=dict(meta))
    static = BandData(energies=np.asarray(energies_static, float),
                      note="static", **common)
    eff = (BandData(energies=np.asarray(energies_eff, float),
                    note="light-dressed (first-order van Vleck)",
                    **dict(common, metadata=dict(meta)))
           if energies_eff is not None else None)
    return kpts, labels, nodes, static, eff


def _effective_hr_arrays(model, drive, params):
    """Effective real-space HR used for both export and cheap k-grid checks."""
    hr = peierls_hr_components(model, drive, pmax=params["pmax"])
    R = np.asarray(hr["Rlist"], int)
    deg = hr["ndegen"]
    weighted = deg is not None
    den = np.asarray(deg, float) if weighted else np.ones(len(R), float)
    p_orders = sorted(hr["Hp_R"])
    Hp_R = np.stack([np.asarray(hr["Hp_R"][p], complex) for p in p_orders])
    T_p = Hp_R / den[None, :, None, None] if weighted else Hp_R
    comps = {int(p): T_p[i] for i, p in enumerate(p_orders)}
    R_out, T_eff = effective_real_space(R, comps, drive.hw)
    return dict(R=R, p_orders=p_orders, Hp_R=Hp_R, T_p=T_p, den=den,
                R_eff=R_out, H_eff=T_eff)


#: Files the v0.4.x workflow itself may write into an output directory.
#: ``overwrite = true`` removes only these names (and never a symlink or an
#: input file); unrelated files and subdirectories are preserved.
_SOFTWARE_OUTPUT_FILES = frozenset({
    "result.json", "run.log", "wannier90_hr.dat",
    "bands_static.dat", "bands_effective.dat", "bands_data.npz",
    "gap_report.csv", "field_scan_cache.json",
    "physics_validity.json", "convergence.json",
    "harmonics.npz", "effective_hr.npz",
    "bands_static.png", "bands_dressed.png", "bands_comparison.png",
    "bands_zoom.png", "bands_field_compare.png",
    "gap_vs_field.png", "gap_map.png",
})
_SOFTWARE_OUTPUT_PATTERNS = (
    r"gap_vs_field_[A-Za-z0-9_+.-]+\.png",
    r"gap_map_[A-Za-z0-9_+.-]+\.png",
)


def _is_software_output_name(name):
    import re
    if name in _SOFTWARE_OUTPUT_FILES:
        return True
    return any(re.fullmatch(pat, name) for pat in _SOFTWARE_OUTPUT_PATTERNS)


def _protected_input_paths(cfg):
    """Every input file/directory that must never be deleted or overwritten."""
    cfg = cfg or {}
    out = set()
    for key in ("_input_path",):
        val = cfg.get(key)
        if val:
            out.add(os.path.realpath(os.path.abspath(str(val))))
    files = cfg.get("files") or {}
    if isinstance(files, dict):
        for val in files.values():
            if val:
                out.add(os.path.realpath(os.path.abspath(str(val))))
    discovery = cfg.get("_discovery") or {}
    for item in discovery.get("files", []) if isinstance(discovery, dict) else []:
        if isinstance(item, dict) and item.get("path"):
            out.add(os.path.realpath(os.path.abspath(item["path"])))
    for key in ("root", "_root", "_config_dir"):
        val = cfg.get(key)
        if val:
            out.add(os.path.realpath(os.path.abspath(str(val))))
    return out


def _check_output_path_conflicts(cfg, outdir):
    """Reject symlink/dir/file conflicts before touching any output file."""
    out_abs = os.path.abspath(outdir)
    if os.path.islink(out_abs):
        raise V040Error(
            f"path conflict: output directory {out_abs} is a symbolic link; "
            "refusing to write or delete through a symlink")
    if os.path.exists(out_abs) and not os.path.isdir(out_abs):
        raise V040Error(
            f"path conflict: output path {out_abs} exists and is not a "
            "directory")
    out_real = os.path.realpath(out_abs)
    protected = _protected_input_paths(cfg)
    cfg_dirs = set()
    for key in ("root", "_root", "_config_dir"):
        val = (cfg or {}).get(key)
        if val:
            cfg_dirs.add(os.path.realpath(os.path.abspath(str(val))))
    if out_real in cfg_dirs:
        raise V040Error(
            f"path conflict: output directory {out_abs} is an input "
            "directory; choose a separate results directory")
    for p in protected:
        if os.path.isdir(p) and out_real == p:
            raise V040Error(
                f"path conflict: output directory {out_abs} is an input "
                "directory; choose a separate results directory")
        if not os.path.isdir(p) and (out_real == p or
                                      out_real.startswith(p + os.sep)):
            raise V040Error(
                f"path conflict: input file {p} is the output path itself; "
                "refusing to overwrite an input file")
        if p.startswith(out_real + os.sep):
            raise V040Error(
                f"path conflict: input file {p} lies inside output directory "
                f"{out_abs}; choose a separate results directory")
    return out_real


def _check_software_output_symlinks(outdir):
    """Reject existing software-output files that are symbolic links.

    Checked for every mode (in particular both ``overwrite`` and ``resume``)
    before any file is read, replaced or deleted, so a symlink cannot be used
    to redirect an output write to an arbitrary target.
    """
    if not os.path.isdir(outdir):
        return
    for fn in sorted(os.listdir(outdir)):
        p = os.path.join(outdir, fn)
        if _is_software_output_name(fn) and os.path.islink(p):
            raise V040Error(
                f"path conflict: software output {p} is a symbolic link; "
                "refusing to read, overwrite or delete it")


def _check_output_dir(outdir, *, overwrite=False, resume=False, cfg=None):
    out_real = _check_output_path_conflicts(cfg, outdir)
    _check_software_output_symlinks(outdir)
    if overwrite:
        if os.path.isdir(outdir):
            protected = _protected_input_paths(cfg)
            to_remove = []
            # Validate every candidate before deleting anything: a single
            # symlink/input conflict aborts with all files still intact.
            for fn in sorted(os.listdir(outdir)):
                p = os.path.join(outdir, fn)
                if not _is_software_output_name(fn):
                    continue
                if os.path.islink(p):
                    raise V040Error(
                        f"path conflict: generated output {p} is a symbolic "
                        "link; refusing to delete it")
                if not os.path.isfile(p):
                    continue
                if os.path.realpath(p) in protected:
                    raise V040Error(
                        f"path conflict: {p} is an input file; refusing to "
                        "delete it")
                to_remove.append(p)
            for p in to_remove:
                os.remove(p)
        return out_real
    if resume:
        # resume only protects an explicitly compatible scan checkpoint.
        cache_path = os.path.join(outdir, "field_scan_cache.json")
        calcs = (cfg or {}).get("calc") or []
        if ("field_scan" in calcs and os.path.isfile(cache_path)):
            try:
                with open(cache_path, encoding="utf-8") as fh:
                    ck = json.load(fh)
                if isinstance(ck, dict) and ck.get("schema") == CACHE_SCHEMA:
                    return out_real
            except (OSError, ValueError):
                pass
        raise V040Error(
            f"resume=true requires a compatible {CACHE_SCHEMA} scan "
            f"checkpoint in {outdir}; none found (refusing to bypass "
            "output-directory protection; use overwrite = true explicitly)")
    if os.path.isdir(outdir) and os.listdir(outdir):
        raise V040Error(
            f"output directory {outdir} exists and is not empty; refusing "
            "to overwrite existing results (use a new --outdir, "
            "overwrite = true, or a compatible resume checkpoint)")
    return out_real


def _effective_hr_export(cfg, model, drive, params, outdir, debug=False,
                         arrays=None):
    """Export wannier90_hr.dat with independent read-back validation."""
    arr = arrays if arrays is not None else _effective_hr_arrays(
        model, drive, params)
    R = arr["R"]
    den = arr["den"]
    Hp_R = arr["Hp_R"]
    T_p = arr["T_p"]
    R_eff, T_eff = arr["R_eff"], arr["H_eff"]
    resource_estimate = estimate_hr_export_resources(
        int(model.nw), R_eff, T_eff, decimals=15,
        pmax=params.get("pmax"))
    hr_path = os.path.join(outdir, "wannier90_hr.dat")
    write_hr(hr_path, int(model.nw), R_eff, np.ones(len(R_eff), int),
             T_eff, decimals=15)
    back = read_hr(hr_path)
    R_read, H_read = np.asarray(back["R"], int), np.asarray(back["H"], complex)
    rng = np.random.default_rng(20261227)
    k_test = np.vstack([rng.random((12, 3)), np.zeros((1, 3))])
    dmat = dspec = dherm = 0.0
    for k in k_test:
        H_r = np.einsum("r,rij->ij",
                        np.exp(2j * np.pi * (R_read @ k)), H_read)
        H_dir = effective_hamiltonian(model, drive, k, vv_order=1,
                                      n_harm=max(1, params["m_sp"]),
                                      n_step=params["n_step"],
                                      pmax=params["pmax"],
                                      check_validity="warn")
        dmat = max(dmat, float(np.max(np.abs(H_r - H_dir))))
        dspec = max(dspec, float(np.max(np.abs(
            np.linalg.eigvalsh(H_r) - np.linalg.eigvalsh(H_dir)))))
        dherm = max(dherm, float(np.max(np.abs(H_r - H_r.conj().T))))
    ok = (back["num_wann"] == model.nw and np.all(back["ndegen"] == 1)
          and dmat <= 1e-8 and dspec <= 1e-6 and dherm <= 1e-10)
    if debug:
        np.savez_compressed(os.path.join(outdir, "harmonics.npz"),
                            R=R, p=np.asarray(arr["p_orders"], int),
                            Hp_R=Hp_R, T_p=T_p, ndegen=den, R_eff=R_eff,
                            Heff_R=T_eff, hw=float(drive.hw),
                            gamma=float(drive.gamma), p_max=params["pmax"])
        np.savez_compressed(os.path.join(outdir, "effective_hr.npz"),
                            R=R_read, H_eff=H_read,
                            ndegen=np.ones(len(R_read), int),
                            num_wann=int(model.nw), units="eV")
    return dict(status="PASS" if ok else "FAIL",
                method="independent read-back of wannier90_hr.dat vs k-space H_eff",
                max_matrix_abs_diff_ev=dmat, max_spectral_abs_diff_ev=dspec,
                max_hermiticity_ev=dherm, n_kpoints=len(k_test),
                resource_estimate=resource_estimate,
                n_rpoints=len(R_read), num_wann=int(model.nw),
                ndegen_all_one=bool(np.all(back["ndegen"] == 1)))


GAP_CSV_COLS = [
    "kind", "scope", "mesh", "num_occupied_bands",
    "hw_ev", "kA_inv_ang", "gamma", "E0_v_nm", "sign",
    "polarization", "ellipticity", "phi_rad",
    "min_direct_gap_ev", "indirect_gap_ev",
    "min_gap_k_frac", "vbm_k_frac", "cbm_k_frac", "vbm_ev", "cbm_ev",
    "truncation_status", "physics_status", "exact_status",
    "exact_solver_status", "validity_status", "exact_kpoints",
    "exact_validation_scope", "elapsed_s", "cache_key",
]


def _gap_report_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=GAP_CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: _csv_val(r.get(c)) for c in GAP_CSV_COLS})


def _csv_val(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        arr = np.asarray(v, float).ravel()
        return "(" + ",".join(f"{float(x):.6f}" for x in arr) + ")"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.8e}"
    return v


def _gap_row(kind, scope, mesh, gm, occ, extra=None):
    row = dict(
        kind=kind, scope=scope, mesh=mesh, num_occupied_bands=occ,
        min_direct_gap_ev=gm.get("direct_gap_ev"),
        indirect_gap_ev=gm.get("indirect_gap_ev"),
        min_gap_k_frac=gm.get("direct_gap_k"),
        vbm_k_frac=gm.get("vbm_k"), cbm_k_frac=gm.get("cbm_k"),
        vbm_ev=gm.get("vbm_ev"), cbm_ev=gm.get("cbm_ev"),
        truncation_status="NOT_EVALUATED", physics_status="NOT_EVALUATED",
        exact_status="NOT_EVALUATED", elapsed_s=None, cache_key="")
    if extra:
        row.update(extra)
    return row


def _finalize_gap_status(row, rep, exact_info=None):
    """Finalize JSON/CSV status fields with one shared status vocabulary.

    ``exact_status`` is an execution flag (``EXECUTED`` / ``NOT_REQUESTED``);
    ``exact_solver_status`` is the graded verdict (``PASS`` / ``FAIL`` /
    ``UNVERIFIED`` / ``NOT_EVALUATED`` / ``NOT_REQUESTED``).  Exact checks
    are local to ``exact_kpoints`` and never claim a whole-BZ PASS.
    """
    comps = (rep or {}).get("components") or {}
    ex_comp = comps.get("exact_solver_check") or {}
    ex = exact_info or {}
    executed = (ex.get("exact_status") == "EXECUTED"
                or ex.get("quasi_status") == "EXECUTED")
    row["exact_status"] = "EXECUTED" if executed else "NOT_REQUESTED"
    row["exact_solver_status"] = normalize_status(
        ex_comp.get("status", "NOT_REQUESTED"))
    tr_comp = (comps.get("harmonic_truncation")
               or comps.get("photon_resonance") or {})
    row["truncation_status"] = normalize_status(
        tr_comp.get("status", "NOT_EVALUATED"))
    row["physics_status"] = (rep or {}).get("physics_status", "NOT_VALIDATED")
    row["validity_status"] = ("PASS" if (rep or {}).get("physics_valid")
                              else "NOT_VALIDATED")
    kps = ex.get("exact_kpoints") or ex_comp.get("exact_kpoints") or []
    if kps:
        row["exact_kpoints"] = kps
    row["exact_validation_scope"] = (
        "listed exact_kpoints only (local verification, not whole "
        "Brillouin-zone PASS)" if executed else "not requested")
    return row


def _kgrid_gap_diff(model, drive, params, kpts, occ, cfg=None,
                    eff_arrays=None, uniform=False):
    """Measure a real coarse/fine k-mesh gap difference using exported HR."""
    if occ is None or not (0 < int(occ) < int(model.nw)):
        return None, None
    arr = eff_arrays if eff_arrays is not None else _effective_hr_arrays(
        model, drive, params)
    R, H = arr["R_eff"], arr["H_eff"]
    if uniform:
        mesh = [16, 16, 1]
        coarse = _grid_from_nk(mesh)
        fine = _grid_from_nk([2 * mesh[0], 2 * mesh[1], 1])
        g1 = _gap_metrics(_bands_from_hr(R, H, np.ones(len(R), int), coarse),
                          occ, coarse, "uniform BZ mesh (coarse)")
        g2 = _gap_metrics(_bands_from_hr(R, H, np.ones(len(R), int), fine),
                          occ, fine, "uniform BZ mesh (fine)")
        details = dict(source="uniform Brillouin-zone k mesh",
                       coarse_mesh=mesh, fine_mesh=[2 * mesh[0], 2 * mesh[1], 1])
    else:
        src = cfg if (cfg and cfg.get("kpath")) else {"kpath": DEFAULT_FALLBACK_KPATH}
        k2, _ = kpath_from_cfg(src, nk_seg=max(2, int(params["nk_seg"]) * 2))
        if k2 is None:
            return None, None
        k2 = np.asarray(k2, float)
        g1 = _gap_metrics(_bands_from_hr(R, H, np.ones(len(R), int), kpts),
                          occ, kpts, "k path")
        g2 = _gap_metrics(_bands_from_hr(R, H, np.ones(len(R), int), k2),
                          occ, k2, "k path refined")
        details = dict(source="k-path nk_seg refinement (1D sampling proxy)",
                       nk_seg=[int(params["nk_seg"]),
                               max(2, int(params["nk_seg"]) * 2)])
    if "direct_gap_ev" not in g1 or "direct_gap_ev" not in g2:
        return None, details
    return abs(float(g1["direct_gap_ev"]) - float(g2["direct_gap_ev"])), details


def _spinor_metadata(cfg, model):
    """Actual spinor status of the model (never assume spinor for a win file)."""
    try:
        from ..core.input_validation import inspect_wannier_input
        audit = inspect_wannier_input(cfg, model)
        flag = audit.get("spinors")
        src = audit.get("spinors_source")
        if flag is not None:
            return bool(flag), src
    except Exception:                                      # noqa: BLE001
        pass
    raw = (getattr(model, "win", {}) or {}).get("spinors")
    if raw is None:
        return False, "not declared in win (assumed scalar)"
    return bool(raw), "win spinors"


# --------------------------------------------------------------------- check
def check_v040_input(cfg, verbose=True):
    """Validate input and build the model; no expensive Floquet calculation."""
    from ..core.input_file import InputFileError
    calcs = cfg.get("calc") or ["bands"]
    if isinstance(calcs, str):
        calcs = [calcs]
    bad = [c for c in calcs if c not in V040_CALC_NAMES]
    if bad:
        raise V040Error(
            f"unsupported calc task(s): {', '.join(bad)}; supported v0.4.8 "
            f"tasks: {', '.join(V040_CALC_NAMES)} (advanced legacy tasks "
            "require a JSON config)")
    if "field_scan" in calcs and any(c != "field_scan" for c in calcs):
        raise V040Error(
            "calc = field_scan cannot be combined with other calc tasks ("
            + ", ".join(c for c in calcs if c != "field_scan")
            + "); run field_scan separately instead of silently ignoring "
              "requested tasks")
    pc = PlotConfig.from_config(cfg)
    if pc.mode not in PLOT_MODES:
        raise V040Error(f"plot_mode must be one of {PLOT_MODES}, got {pc.mode!r}")
    ref = str(cfg.get("energy_reference") or "fermi")
    if ref not in ("fermi", "vbm", "absolute", "custom"):
        raise V040Error("energy_reference must be fermi, vbm, absolute or custom")
    model = build_model(cfg)
    files = cfg["_discovery"]
    cfg["_model_fingerprint"] = _model_fingerprint(model, cfg)
    occ_raw = cfg.get("num_occupied_bands")
    if occ_raw is None:
        occ_raw = cfg.get("num_electrons")
    occ = None
    if occ_raw is not None:
        occ = int(occ_raw)
        if occ <= 0 or occ >= int(model.nw):
            raise V040Error(
                f"invalid num_occupied = {occ} for num_wann = {model.nw}: "
                "expected 1 <= num_occupied < num_wann (occupied spinor "
                "bands; do not divide by a spin degeneracy factor)")
        cfg["num_occupied_bands"] = occ
        cfg["num_electrons"] = occ
    if "field_scan" in calcs and occ is None:
        raise V040Error(
            "field_scan requires num_occupied (or num_electrons) for "
            "band-gap evaluation")
    if ref == "vbm" and occ is None:
        raise V040Error(
            "energy_reference = vbm requires num_occupied (or num_electrons)")
    fermi = cfg.get("fermi_ev")
    if ref == "fermi" and fermi is None:
        raise V040Error("energy_reference = fermi requires fermi_ev in floquet.in")
    if ref == "custom" and cfg.get("custom_ef") is None:
        raise V040Error("energy_reference = custom requires custom_ef in floquet.in")
    drive = None
    if cfg.get("drive"):
        # field_scan inputs may supply hw only through scan_hw and define the
        # field per scan point (e.g. fixed_E0 with scalar E0); only build the
        # single-point drive when hw is present.
        if (cfg["drive"].get("hw") is not None
                or "field_scan" not in calcs):
            drive = _drive_from_cfg_checked(cfg, model)
    spinor_model, spinors_source = _spinor_metadata(cfg, model)
    info = dict(
        version=__version__, algorithm_version=ALGORITHM_VERSION,
        input=cfg["_input_path"], name=cfg.get("name"),
        root=files["root"], seedname=files["seedname"],
        model_fingerprint=cfg["_model_fingerprint"],
        num_wann=int(model.nw), num_occupied_bands=occ,
        num_electrons=occ, fermi_ev=fermi,
        spinor_model=spinor_model, spinors=spinor_model,
        spinors_source=spinors_source, spin_degeneracy_factor=1,
        wannier_files=files["files"], warnings=list(files["warnings"]),
        drive=(drive.as_dict() if drive is not None else None),
        lattice_rows_angstrom=np.asarray(model.lattice, float).tolist(),
        tau_source=model.tau_source,
        calc=list(calcs), calc_mode=cfg["calc_mode"],
        output_level=cfg["output_level"],
        energy_reference=ref, ready=True, errors=[])
    if occ is None:
        info["warnings"].append(
            "num_occupied (or legacy num_electrons) not specified: gaps and "
            "VBM referencing cannot be evaluated")
    if fermi is None:
        info["warnings"].append(
            "fermi_ev (static Fermi level) not specified")
    if verbose:
        print(f"floquet-soc check ({__version__})")
        print(f"  input   : {info['input']}")
        print(f"  root    : {info['root']}  seedname={info['seedname']}")
        print("  auto-detected Wannier files:")
        for item in info["wannier_files"]:
            flag = "found   " if item["exists"] else "absent  "
            print(f"    [{flag}] {item['expected']:<28} "
                  f"({item['origin']})"
                  + (f" -> {item['path']}" if item["exists"] else ""))
        for w in info["warnings"]:
            print(f"  WARNING : {w}")
        print(f"  model   : num_wann={info['num_wann']}, "
              f"num_occupied={occ}, fingerprint={info['model_fingerprint']}")
        if info["drive"]:
            d = info["drive"]
            print(f"  drive   : hw={d['hw']:.6g} eV, kA={d['q0']:.6g} 1/Ang, "
                  f"gamma={d['gamma']:.6g}, E0={d['e_peak']:.6g} V/nm, "
                  f"sign={d['sign']}, pol={d['polarization']}")
        print("  status  : OK")
    return info, model


# ---------------------------------------------------------------------- run
def _preflight_run_v040(cfg, model):
    """Validate all parameters and scan combinations before touching output.

    Shared by ``floquet-soc check`` and ``floquet-soc run``: solver settings,
    thread count, scan values/combinations, scan meshes, single-point drive
    construction and the k path are all checked before any output directory
    is created, cleaned or overwritten.
    """
    if cfg.get("threads") is not None:
        th = cfg["threads"]
        try:
            th = int(th)
        except (TypeError, ValueError) as exc:
            raise V040Error(f"threads must be an integer >= 1, got {th!r}") from exc
        if th < 1:
            raise V040Error(f"threads must be an integer >= 1, got {th!r}")
    params = _effective_params(cfg, model)
    calcs = list(cfg.get("calc") or ["bands"])
    out = dict(params=params, calcs=calcs, drive=None, kpts=None,
               labels=None)
    if "field_scan" in calcs:
        fs = dict(cfg.get("field_scan") or {})
        _scan_combinations(cfg, model)
        nk = fs.get("scan_nk")
        if nk is None:
            nk = [24, 24, 1]
        _grid_from_nk(nk, name="scan_nk")
        if fs.get("refine_nk") is not None:
            _grid_from_nk(fs["refine_nk"], name="refine_nk")
        _finite_number(fs.get("candidate_gap_ev", 0.02),
                       "candidate_gap_ev", nonnegative=True)
        return out
    compute_eff = "export_dressed" in calcs or "bands" in calcs
    drive = (_drive_from_cfg_checked(cfg, model)
             if cfg.get("drive") else None)
    if drive is None and compute_eff:
        raise V040Error("no drive block configured: cannot compute "
                        "light-dressed bands or export effective HR")
    kpts, labels = kpath_from_cfg(cfg, nk_seg=params["nk_seg"])
    if kpts is None:
        kpts, labels = kpath_from_cfg(DEFAULT_FALLBACK_KPATH,
                                      nk_seg=params["nk_seg"])
    out["kpts"] = np.asarray(kpts, float)
    out["labels"] = labels
    out["drive"] = drive
    return out


def validate_v040_input(cfg, verbose=True):
    """Single input-validation entry point shared by check and run."""
    info, model = check_v040_input(cfg, verbose=verbose)
    pre = _preflight_run_v040(cfg, model)
    return info, model, pre


def run_v040(cfg, outdir, *, progress_stream=None):
    """Execute ``calc`` from ``floquet.in`` with lean, reproducible outputs."""
    outdir = os.path.abspath(outdir)
    # Complete input/scan/output validation MUST happen before any directory
    # is created, cleaned or overwritten.
    info, model, pre = validate_v040_input(cfg, verbose=False)
    threads = _set_threads(cfg.get("threads"))
    _check_output_dir(outdir, overwrite=bool(cfg.get("overwrite")),
                      resume=bool(cfg.get("resume")), cfg=cfg)
    os.makedirs(outdir, exist_ok=True)
    level = cfg["output_level"]
    log_path = os.path.join(outdir, "run.log")
    params = pre["params"]
    occ = info["num_occupied_bands"]
    energy_reference = str(cfg.get("energy_reference") or "absolute")
    fermi_ev = cfg.get("fermi_ev")
    if energy_reference == "fermi" and fermi_ev is None:
        energy_reference = "vbm"
        info["warnings"].append(
            "fermi_ev not given: using static VBM (band num_occupied) as the "
            "fermi energy reference for both static and light-dressed bands")
    calcs = pre["calcs"]
    drive_for_stages = pre["drive"]
    if "field_scan" in calcs:
        scan_combos = _scan_combinations(cfg, model)[0]
        prog = Progress(len(scan_combos), log_path=log_path,
                        label="scan points", stream=progress_stream)
    else:
        stage_names = []
        if "validate" in calcs:
            stage_names.append("validate")
        if not (set(calcs) <= {"validate"}):
            stage_names += ["static_bands", "effective_bands", "plots"]
            if "export_dressed" in calcs:
                stage_names.append("effective_hr_export")
            if drive_for_stages is not None:
                stage_names.append("physics_validity")
        prog = Progress(len(stage_names), log_path=log_path, label="stages",
                        stream=progress_stream)
    prog.start("model", f"num_wann={model.nw}, "
                        f"fingerprint={info['model_fingerprint']}")
    for w in info["warnings"]:
        prog.log("WARNING: " + w)

    results = dict(version=__version__, release=__release__,
                   algorithm_version=ALGORITHM_VERSION,
                   input=info["input"], input_sha256=cfg["_input_sha256"],
                   name=info["name"], root=info["root"],
                   seedname=info["seedname"],
                   model_fingerprint=info["model_fingerprint"],
                   output_level=level, calc_mode=params["mode"],
                   solver_settings=params, threads=threads,
                   model=dict(kind=cfg.get("kind"), num_wann=int(model.nw),
                              num_occupied_bands=occ, num_electrons=occ,
                              fermi_ev=fermi_ev,
                              energy_reference=energy_reference,
                              lattice_rows_angstrom=info[
                                  "lattice_rows_angstrom"],
                              wannier_centres=np.asarray(model.tau,
                                                         float).tolist(),
                              tau_source=model.tau_source,
                              orbital_order=("Wannier90 .win/.hr basis order; "
                                             "no reordering applied"),
                              spinor_model=info["spinor_model"],
                              spinors=info["spinors"],
                              spinors_source=info["spinors_source"],
                              spin_degeneracy_factor=1),
                   wannier_files=info["wannier_files"],
                   warnings=info["warnings"],
                   drive=info["drive"], calcs=calcs,
                   tasks_executed=[],
                   topology_status="NOT_COMPUTED", status="OK")

    if "field_scan" in calcs:
        scan_out = run_field_scan_v040(cfg, model, outdir, prog, results)
        results["exact_solvers"] = scan_out.get("exact_solvers")
        results["tasks_executed"] = ["field_scan"]
        _dump_json(os.path.join(outdir, "result.json"), results)
        return results

    if "validate" in calcs:
        prog.start("validate", "input/model validation")
        results["validation"] = dict(
            status="PASS", num_wann=info["num_wann"],
            num_occupied_bands=occ, model_fingerprint=info["model_fingerprint"],
            wannier_files=info["wannier_files"], warnings=info["warnings"])
        results["tasks_executed"].append("validate")
        prog.update()
        if set(calcs) <= {"validate"}:
            prog.finish()
            _dump_json(os.path.join(outdir, "result.json"), results)
            prog.log(f"done: {outdir} (level={level}, mode={params['mode']})")
            return results

    compute_eff = "export_dressed" in calcs or "bands" in calcs
    drive = pre["drive"]
    if drive is None and compute_eff:
        raise V040Error("no drive block configured: cannot compute "
                        "light-dressed bands or export effective HR")
    kpts, labels = pre["kpts"], pre["labels"]
    if kpts is None:
        kpts, labels = kpath_from_cfg(DEFAULT_FALLBACK_KPATH,
                                      nk_seg=params["nk_seg"])
    kpts = np.asarray(kpts, float)
    prog.start("static_bands", f"{len(kpts)} k-points x {model.nw} bands")
    e_static = np.asarray(model.static_bands(kpts), float)
    prog.update()

    if energy_reference == "fermi":
        e_ref = float(fermi_ev)
    elif energy_reference == "vbm":
        e_ref = vbm_from_data(
            BandData(x=np.zeros(len(kpts)), energies=e_static,
                     metadata=dict(num_occupied_bands=occ)))
    elif energy_reference == "custom":
        e_ref = float(cfg.get("custom_ef"))
    else:
        e_ref = 0.0
    results["energy_reference"] = dict(name=energy_reference, e_ref_ev=e_ref,
                                       shared_by_static_and_effective=True)

    e_eff = None
    if drive is not None:
        prog.start("effective_bands", f"{len(kpts)} k-points x {model.nw} "
                                      f"bands, hw={drive.hw:.4g} eV, "
                                      f"kA={drive.q0:.4g} 1/Ang, "
                                      f"pmax={params['pmax']}")
        e_eff = np.empty_like(e_static)
        for i, k in enumerate(kpts):
            H = effective_hamiltonian(
                model, drive, k, vv_order=1, n_harm=max(1, params["m_sp"]),
                n_step=params["n_step"], pmax=params["pmax"],
                check_validity="warn")
            e_eff[i] = np.linalg.eigvalsh(0.5 * (H + H.conj().T))
            if (i + 1) % 20 == 0 or i + 1 == len(kpts):
                prog.sample("effective_bands", i + 1, len(kpts),
                            detail=f"hw={drive.hw:.4g}, kA={drive.q0:.4g}")
        prog.update(detail=f"hw={drive.hw:.4g}, kA={drive.q0:.4g}, "
                           f"nw={model.nw}")

    _, _, nodes, static_data, eff_data = _kpath_and_data(
        cfg, model, e_static, e_eff, params, e_ref, energy_reference, occ=occ)
    pc = PlotConfig.from_config(cfg)

    # ---- figures: independent single PNGs, only what the task asked for ---
    prog.start("plots", f"mode={pc.mode}, level={level}")
    plot_mode = pc.mode
    if plot_mode != "static" and eff_data is None:
        plot_mode = "static"
        info["warnings"].append(
            f"plot_mode={pc.mode} requires light-dressed bands; "
            "falling back to static")
    fig_name = mode_filename(plot_mode)
    render(static_data, eff_data, path=os.path.join(outdir, fig_name), pc=pc,
           mode=plot_mode, e_ref=e_ref, n_occ=occ)
    prog.update()
    results["figures"] = [fig_name]
    if "bands" in calcs:
        results["tasks_executed"].append("bands")
    if level == "debug":
        debug_modes = (("static", "effective", "overlay", "zoom")
                       if eff_data is not None else ("static", "zoom"))
        for mode in debug_modes:
            name = mode_filename(mode)
            if name in results["figures"]:
                continue
            render(static_data, eff_data, path=os.path.join(outdir, name),
                   pc=pc, mode=mode, e_ref=e_ref, n_occ=occ)
            results["figures"].append(name)

    # ---- data for independent replot ------------------------------------
    results["output_files"] = list(results["figures"]) + ["result.json", "run.log"]
    if level in ("standard", "debug"):
        static_data.save_dat(os.path.join(outdir, "bands_static.dat"))
        results["output_files"].append("bands_static.dat")
        static_data.save_npz(os.path.join(outdir, "bands_data.npz"))
        results["output_files"].append("bands_data.npz")
        if eff_data is not None:
            eff_data.save_dat(os.path.join(outdir, "bands_effective.dat"))
            results["output_files"].append("bands_effective.dat")
            with np.load(os.path.join(outdir, "bands_data.npz")) as d:
                payload = {k: d[k] for k in d.files}
            payload["energies_effective"] = eff_data.energies
            np.savez_compressed(os.path.join(outdir, "bands_data.npz"),
                                **payload)
        gap_rows = []
        if occ is not None and 0 < occ < e_static.shape[1]:
            gm_s = _gap_metrics(e_static, occ, kpts, "high-symmetry k path")
            gm_e = (_gap_metrics(e_eff, occ, kpts, "high-symmetry k path")
                    if e_eff is not None else None)
            mesh = f"kpath:nk_seg={params['nk_seg']}"
            scope = "high-symmetry k path only (not a global BZ gap)"
            common = dict(hw_ev=(drive.hw if drive else None),
                          kA_inv_ang=(drive.q0 if drive else None),
                          gamma=(drive.gamma if drive else None),
                          E0_v_nm=(drive.e_peak if drive else None),
                          sign=(drive.sign if drive else None),
                          polarization=(drive.polarization if drive else None),
                          ellipticity=(drive.ratio if drive else None),
                          phi_rad=(drive.phi if drive else None))
            gap_rows.append(_gap_row(
                "path_static", scope, mesh, gm_s, occ, common))
            if gm_e is not None:
                gap_rows.append(_gap_row(
                    "path_effective", scope, mesh, gm_e, occ, common))
        # gap_report.csv is written only after the physics validity stage,
        # so CSV status columns match the final result.json.
        results["output_files"].append("gap_report.csv")
        results["gaps"] = gap_rows
        results["gap_scope_note"] = (
            "path gaps are sampled on the high-symmetry k path only and are "
            "not global Brillouin-zone gaps; direct-gap closure is not "
            "evidence of a topological phase transition")

    # ---- effective HR export --------------------------------------------
    eff_arrays = None
    if drive is not None and params["mode"] != "fast":
        try:
            eff_arrays = _effective_hr_arrays(model, drive, params)
        except Exception:                                  # noqa: BLE001
            eff_arrays = None
    if "export_dressed" in calcs:
        prog.start("effective_hr_export", "wannier90_hr.dat + read-back")
        val = _effective_hr_export(cfg, model, drive, params, outdir,
                                   debug=(level == "debug"),
                                   arrays=eff_arrays)
        results["export_validation"] = val
        results["output_files"].append("wannier90_hr.dat")
        if level == "debug":
            results["output_files"].extend(["harmonics.npz", "effective_hr.npz"])
        results["tasks_executed"].append("export_dressed")
        if val["status"] != "PASS":
            results["status"] = "FAIL"
        prog.update(detail=f"readback={val['status']}")

    # ---- physics validity (measured quantities only) --------------------
    if drive is not None:
        prog.start("physics_validity", "independent from format validation")
        kgrid_diff = None
        kgrid_details = None
        kpath_diff = None
        kpath_details = None
        if eff_arrays is not None and occ is not None:
            try:
                diff, details = _kgrid_gap_diff(
                    model, drive, params, kpts, occ, cfg=cfg,
                    eff_arrays=eff_arrays,
                    uniform=(params["mode"] == "rigorous"))
                if str((details or {}).get("source", "")).startswith(
                        "uniform Brillouin-zone"):
                    kgrid_diff, kgrid_details = diff, details
                else:
                    # 1D k-path sampling proxy: kept separate and never
                    # reported as full-Brillouin-zone convergence.
                    kpath_diff, kpath_details = diff, details
            except Exception as exc:                       # noqa: BLE001
                kpath_details = dict(error=str(exc))
        try:
            from ..core.input_validation import inspect_wannier_input
            in_audit = inspect_wannier_input(cfg, model)
            w_notes = [f"{i.get('code')}: {i.get('message')}"
                       for i in in_audit.get("issues", [])
                       if i.get("severity") in ("warn", "warning")]
        except Exception:                                  # noqa: BLE001
            w_notes = []
        # Important candidate k point for the exact-solver cross-check: the
        # minimum direct-gap point found on the requested path/mesh.
        exact_kpoints = None
        for grow in results.get("gaps") or []:
            if grow.get("kind") == "path_effective" and grow.get("min_gap_k_frac"):
                exact_kpoints = [grow["min_gap_k_frac"]]
                break
        if exact_kpoints is None:
            for grow in results.get("gaps") or []:
                if grow.get("min_gap_k_frac"):
                    exact_kpoints = [grow["min_gap_k_frac"]]
                    break
        try:
            vres = evaluate_validity(
                model=model, drive=drive, kpoints=kpts, n_occ=occ,
                params=params, cfg=cfg, mode=params["mode"],
                export_validation=results.get("export_validation"),
                kgrid_gap_diff_ev=kgrid_diff, kgrid_details=kgrid_details,
                wannier_notes=w_notes, exact_kpoints=exact_kpoints)
            rep = vres["report"]
            pstat = rep["physics_status"]
            diag = vres["diagnostics"]
            diag["kpath_gap_diff_ev"] = kpath_diff
            diag["kpath_details"] = kpath_details
            results["validity_diagnostics"] = diag
            results["exact_solvers"] = diag.get("exact_solvers") or dict(
                do_quasi=False, do_exact=False,
                quasi_status="NOT_REQUESTED", exact_status="NOT_REQUESTED",
                n_kpoints=0)
        except DiagnosticsError as exc:
            pstat = "NOT_VALIDATED"
            rep = dict(schema="floquet_soc.physics_validity/1",
                       physics_status=pstat, physics_valid=False,
                       description=f"requested exact solver failed: {exc}",
                       components={}, not_evaluated=[], error=str(exc))
            results["validity_diagnostics"] = dict(error=str(exc))
            results["status"] = "FAIL"
        results["physics_validity"] = dict(status=pstat, report=rep)
        if level == "debug":
            _dump_json(os.path.join(outdir, "physics_validity.json"), rep)
            _dump_json(os.path.join(outdir, "convergence.json"),
                       dict(params=params,
                            diagnostics=results.get("validity_diagnostics"),
                            truncation=rep))
            results["output_files"].extend(
                ["physics_validity.json", "convergence.json"])
        prog.update(detail=f"physics={pstat}")

    # Final CSV write: after all validity/exact-solver stages have completed.
    if results.get("gaps") is not None:
        pv = results.get("physics_validity") or {}
        for grow in results["gaps"]:
            _finalize_gap_status(grow, pv.get("report"),
                                 results.get("exact_solvers"))
        _gap_report_csv(os.path.join(outdir, "gap_report.csv"),
                        results["gaps"])

    prog.finish()
    _dump_json(os.path.join(outdir, "result.json"), results)
    prog.log(f"done: {outdir} (level={level}, mode={params['mode']})")
    return results


# --------------------------------------------------------------------- scan
def _grid_from_nk(nk, name="k mesh"):
    n1, n2, n3 = _validate_nk(nk, name=name)
    return np.array([[i / n1, j / n2, k / n3]
                     for k in range(n3) for j in range(n2)
                     for i in range(n1)], float)


def _canonical_scan_payload(model_fp, cfg, params, drive_dict, kmesh, occ,
                            purpose="coarse"):
    """Complete canonical fingerprint input for one scan point.

    Includes model content, algorithm version, occupied bands, all normalized
    drive parameters (hw, kA/gamma, a_ref, polarization, sign, ellipticity,
    phase, e1/e2, incidence), solver settings, validity thresholds, exact
    solver flags and coarse/refined mesh + candidate criteria.
    """
    th = ValidityThresholds.from_dict(cfg.get("validity")).to_dict()
    fs = dict(cfg.get("field_scan") or {})
    drv = {k: v for k, v in drive_dict.items()
           if not k.startswith("_")}
    for key in ("hw", "q0", "gamma", "a_ref", "polarization", "sign",
                "ratio", "phi", "e1", "e2", "incidence", "e_peak"):
        val = drv.get(key)
        if isinstance(val, np.ndarray):
            drv[key] = [float(x) for x in val.tolist()]
        elif isinstance(val, (np.floating, np.integer)):
            drv[key] = float(val)
    return dict(
        cache_schema=CACHE_SCHEMA,
        model_fingerprint=model_fp,
        algorithm_version=ALGORITHM_VERSION,
        num_occupied_bands=occ,
        drive=drv,
        solver=params,
        validity_thresholds=th,
        exact_solver_options=dict(
            do_quasi=bool(fs.get("do_quasi", False)),
            do_exact=bool(fs.get("do_exact", False)),
            exact_n_harm=int(fs.get("exact_n_harm",
                                   params.get("exact_n_harm", 3)))),
        scan_mode=str(fs.get("scan_mode") or "fixed_kA").lower(),
        kmesh=[int(x) for x in kmesh],
        refine_nk=(None if fs.get("refine_nk") is None
                   else [int(x) for x in fs["refine_nk"]]),
        candidate_gap_ev=(None if fs.get("candidate_gap_ev") is None
                          else float(fs["candidate_gap_ev"])),
        purpose=purpose,
    )


def _point_cache_key(payload):
    raw = json.dumps(_to_jsonable(payload), sort_keys=True,
                     ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()[:20]


def _scan_drive_dict(cfg, model, *, hw, polarization, sign, amplitude=None,
                     e0_v_nm=None, ellipticity=None, phi=None):
    """Build one complete, normalized drive config from all active options."""
    d = dict(cfg.get("drive") or {})
    d.pop("gamma", None)
    d.pop("e0_v_nm", None)
    d["hw"] = float(hw)
    d["polarization"] = str(polarization)
    # For linear/elliptical drives the sign only labels a redundant branch
    # (A(t) is set by ratio and phi), so canonicalize it to +1.
    d["sign"] = int(sign) if str(polarization).lower() == "circular" else 1
    if ellipticity is not None:
        d["ellipticity"] = float(ellipticity)
        d.pop("ratio", None)
    if phi is not None:
        d["phi"] = float(phi)
    if e0_v_nm is not None:
        # E0 [V/nm] = 10 * hw [eV] * kA [1/Ang] (single-axis peak field)
        d["amplitude"] = float(e0_v_nm) / (10.0 * float(hw))
    elif amplitude is not None:
        d["amplitude"] = float(amplitude)
    a_ref = resolve_a_ref(d, model)
    try:
        drv = Drive.from_config(d, a_ref=a_ref)
    except (DriveConfigError, ValueError) as exc:
        raise V040Error(str(exc)) from exc
    out = drv.as_dict()
    out["e0_v_nm"] = float(drv.e_peak)
    out["a_ref"] = float(drv.a_ref)
    # Explicit canonical inputs so Drive.from_config reproduces this drive
    # exactly (as_dict() reports A0/q0/ratio but from_config reads
    # amplitude/ellipticity).
    out["amplitude"] = float(drv.q0)
    out["ellipticity"] = float(drv.ratio)
    return out


def _drive_physical_key(d):
    """Fingerprint of the actual time-dependent drive (not its UI labels).

    ``A(t) = A0 [cos(wt) e1 + r cos(wt + phi) e2]`` is independent of the
    ``sign`` label except through ``phi`` for circular polarization, and
    ``phi`` is irrelevant when ``r = 0`` (linear).  Circular (r=1,
    phi=sign*pi/2) and equivalent elliptical drives therefore share one key.
    """
    ratio = float(d["ratio"])
    phi = 0.0 if ratio < 1e-12 else float(d["phi"]) % (2.0 * np.pi)
    return (round(float(d["hw"]), 10), round(float(d["q0"]), 12),
            round(ratio, 10), round(phi, 9),
            tuple(round(float(x), 10) for x in d["e1"]),
            tuple(round(float(x), 10) for x in d["e2"]))


def _scan_combinations(cfg, model):
    """Cartesian product of requested scan parameters, deduplicated by drive.

    Every scan axis is validated here (non-empty, finite, physical range)
    before any output file or high-cost calculation is touched.  Drives with
    identical physical ``A(t)`` (e.g. linear polarization for both signs,
    or circular/elliptical with the same ratio and phase) are computed once;
    cache keys, progress totals, resume and output lists all use this
    deduplicated task list.
    """
    fs = dict(cfg.get("field_scan") or {})
    drv = dict(cfg.get("drive") or {})
    hws = _as_list(fs.get("scan_hw"), drv.get("hw"), "scan_hw")
    if not hws:
        raise V040Error(
            "field_scan requires photon energy: missing both hw and scan_hw "
            "(e.g. 'hw = 20 eV' or 'scan_hw = 10, 20')")
    hws = [_finite_number(v, "scan_hw / hw", positive=True) for v in hws]

    signs_raw = _as_list(fs.get("scan_sign"), drv.get("sign", 1), "scan_sign")
    if not signs_raw:
        raise V040Error("scan_sign must not be empty")
    signs = []
    for v in signs_raw:
        fv = _finite_number(v, "scan_sign")
        if fv not in (-1.0, 1.0):
            raise V040Error(
                f"scan_sign values must be -1 or +1, got {v!r}")
        signs.append(int(fv))

    pols_raw = _as_list(fs.get("polarizations"),
                        drv.get("polarization", "circular"),
                        "scan_polarization")
    if not pols_raw:
        raise V040Error("scan_polarization must not be empty")
    pols = []
    for p in pols_raw:
        if not isinstance(p, str):
            raise V040Error(
                f"scan_polarization values must be strings, got {p!r}")
        ps = p.strip().lower()
        if ps not in ("circular", "linear", "elliptical"):
            raise V040Error(
                f"unknown polarization {p!r} (linear/circular/elliptical)")
        pols.append(ps)

    ellip_raw = fs.get("scan_ellipticities")
    if ellip_raw is None:
        ellip = []
    else:
        ellip_list = _as_list(ellip_raw, None, "scan_ellipticity")
        if not ellip_list:
            raise V040Error("scan_ellipticity must not be empty")
        ellip = [_finite_number(v, "scan_ellipticity", nonnegative=True)
                 for v in ellip_list]

    phis_raw = fs.get("scan_phis")
    if phis_raw is None:
        phis = []
    else:
        phi_list = _as_list(phis_raw, None, "scan_phi")
        if not phi_list:
            raise V040Error("scan_phi must not be empty")
        phis = [_finite_number(v, "scan_phi") for v in phi_list]

    present_axes = [name for name in ("scan_kA", "scan_E0", "scan_gamma")
                    if fs.get(name) is not None]
    if len(present_axes) > 1:
        raise V040Error(
            "conflicting scan field axes: "
            + ", ".join(present_axes)
            + "; give only one of scan_kA, scan_E0 or scan_gamma")
    mode = str(fs.get("scan_mode") or "fixed_kA").lower()
    if mode not in ("fixed_ka", "fixed_e0"):
        raise V040Error("scan_mode must be fixed_kA or fixed_E0")

    gammas = []
    kas = []
    e0s = []
    aref = None
    if mode == "fixed_e0":
        if fs.get("scan_kA") is not None or fs.get("scan_gamma") is not None:
            raise V040Error(
                "scan_mode = fixed_E0 conflicts with scan_kA/scan_gamma; "
                "give only scan_E0 (or a scalar E0) and scan_hw")
        if fs.get("scan_E0") is not None and drv.get("e0_v_nm") is not None:
            raise V040Error(
                "conflicting E0 definitions: give either scan_E0 or scalar "
                "E0, not both")
        e0_raw = _as_list(fs.get("scan_E0"), drv.get("e0_v_nm"),
                          "scan_E0 / E0")
        if not e0_raw:
            raise V040Error(
                "scan_mode = fixed_E0 needs scan_E0 or scalar E0 in drive")
        e0s = [_finite_number(v, "scan_E0 / E0", nonnegative=True)
               for v in e0_raw]
    elif fs.get("scan_E0") is not None:
        raise V040Error(
            "scan_E0 requires scan_mode = fixed_E0 (otherwise scan_E0 would "
            "be silently ignored)")
    elif fs.get("scan_gamma") is not None:
        g_raw = _as_list(fs.get("scan_gamma"), None, "scan_gamma")
        if not g_raw:
            raise V040Error("scan_gamma must not be empty")
        gammas = [_finite_number(v, "scan_gamma", nonnegative=True)
                  for v in g_raw]
        # gamma = kA * a_ref  ->  kA = gamma / a_ref (independent of hw)
        aref = _finite_number(resolve_a_ref(drv, model), "a_ref", positive=True)
    else:
        ka_raw = _as_list(fs.get("scan_kA"), drv.get("amplitude"), "scan_kA")
        if not ka_raw:
            raise V040Error(
                "field_scan needs a field amplitude: give scan_kA, drive.kA, "
                "or scan_E0 with scan_mode = fixed_E0")
        kas = [_finite_number(v, "scan_kA / kA", nonnegative=True)
               for v in ka_raw]

    combos = []
    for pol in pols:
        for rat in (ellip or [None]):
            for phi in (phis or [None]):
                for sign in signs:
                    for hw in hws:
                        if mode == "fixed_e0":
                            field_cases = [(None, float(e0)) for e0 in e0s]
                        elif fs.get("scan_gamma") is not None:
                            field_cases = [(float(g) / aref, None)
                                           for g in gammas]
                        else:
                            field_cases = [(float(kA), None) for kA in kas]
                        for amp, e0 in field_cases:
                            d = _scan_drive_dict(
                                cfg, model, hw=hw, polarization=pol,
                                sign=sign, amplitude=amp, e0_v_nm=e0,
                                ellipticity=rat, phi=phi)
                            combos.append((float(hw), float(d["q0"]),
                                           float(d["e_peak"]), int(sign),
                                           str(pol), d))
    if not combos:
        raise V040Error(
            "field_scan produced 0 scan points; check the scan axes")
    seen = {}
    unique = []
    for item in combos:
        key = _drive_physical_key(item[-1])
        if key not in seen:
            seen[key] = True
            unique.append(item)
    return unique, mode


def _as_list(value, fallback, name):
    if value is None:
        value = fallback
    if value is None:
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    return [value]


def _scan_point(model, cfg, params, drive_dict, kmesh, occ, n_occ_check=None):
    """Compute uniform-mesh gap metrics and honest validity for one drive."""
    t0 = time.perf_counter()
    try:
        drive = Drive.from_config(
            {k: v for k, v in drive_dict.items()
             if k in ("hw", "polarization", "sign", "a_ref", "ratio",
                      "phi", "e1", "e2", "ellipticity", "amplitude",
                      "incidence")},
            a_ref=resolve_a_ref(drive_dict, model))
    except (DriveConfigError, ValueError) as exc:
        raise V040Error(str(exc)) from exc
    kpts = _grid_from_nk(kmesh)
    e_static = np.asarray(model.static_bands(kpts), float)
    e_eff = np.empty_like(e_static)
    for ik, k in enumerate(kpts):
        H = effective_hamiltonian(model, drive, k, vv_order=1,
                                  n_harm=max(1, params["m_sp"]),
                                  n_step=params["n_step"],
                                  pmax=params["pmax"],
                                  check_validity="warn")
        e_eff[ik] = np.linalg.eigvalsh(0.5 * (H + H.conj().T))
    gm = (_gap_metrics(e_eff, occ, kpts,
                       "uniform Brillouin-zone mesh (effective)")
          if occ is not None else {})
    # Honest validity: reuse v0.3.2 diagnostics; no gamma/pmax heuristic.
    fs = dict(cfg.get("field_scan") or {})
    do_quasi = bool(fs.get("do_quasi", False))
    do_exact = bool(fs.get("do_exact", False))
    # Exact-solver cross-check: evaluate the decisive minimum-direct-gap k
    # point (not an arbitrary sample) once, and pass the result into the
    # validity report so it is never re-executed inside evaluate_validity.
    cand_k = gm.get("direct_gap_k")
    if cand_k is not None:
        exact_ks = np.atleast_2d(np.asarray(cand_k, float))
    else:
        exact_ks = np.atleast_2d(np.asarray(kpts, float))
    exact = None
    if do_quasi or do_exact:
        exact = compute_exact_solvers(
            model, drive, exact_ks, pmax=params["pmax"],
            n_step=int(params["n_step"]), m_sp=int(params["m_sp"]),
            do_quasi=do_quasi, do_exact=do_exact,
            n_harm=int(params["exact_n_harm"]), max_points=1)
    vres = evaluate_validity(
        model=model, drive=drive, kpoints=kpts, n_occ=occ,
        params=params, cfg=cfg, mode=params["mode"],
        export_validation=None, kgrid_gap_diff_ev=None,
        wannier_notes=["scan points use a uniform Brillouin-zone mesh; "
                       "k-grid convergence is evaluated only when "
                       "refine_nk / rigorous convergence is requested"],
        exact_solvers=exact, exact_kpoints=exact_ks)
    rep = vres["report"]
    used_kpoints = ((exact or {}).get("exact_kpoints")
                    or exact_ks.tolist())
    row = dict(
        hw_ev=float(drive.hw), kA_inv_ang=float(drive.q0),
        gamma=float(drive.gamma), E0_v_nm=float(drive.e_peak),
        sign=int(drive.sign), polarization=str(drive.polarization),
        ellipticity=float(drive.ratio), phi_rad=float(drive.phi),
        min_direct_gap_ev=gm.get("direct_gap_ev"),
        indirect_gap_ev=gm.get("indirect_gap_ev"),
        min_gap_k_frac=gm.get("direct_gap_k"),
        vbm_k_frac=gm.get("vbm_k"), cbm_k_frac=gm.get("cbm_k"),
        vbm_ev=gm.get("vbm_ev"), cbm_ev=gm.get("cbm_ev"),
        elapsed_s=time.perf_counter() - t0,
        exact_kpoints=used_kpoints)
    _finalize_gap_status(row, rep, exact)
    if exact:
        row["exact_solvers"] = exact
    return row


def _load_scan_cache(cache_path):
    """Load only schema-compatible scan checkpoints; ignore legacy caches."""
    if not os.path.isfile(cache_path):
        return {}
    try:
        with open(cache_path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict) or doc.get("schema") != CACHE_SCHEMA:
        return {}
    points = doc.get("points")
    return dict(points) if isinstance(points, dict) else {}


def _save_scan_cache(cache_path, points):
    _dump_json(cache_path, dict(schema=CACHE_SCHEMA, version=1,
                                n_points=len(points), points=points))


def _param_tag(value):
    """Compact filename-safe representation of a physical parameter."""
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


def _map_group_key(row):
    """Physical grouping key for a 2D gap map.

    Handedness matters only for circular drive; linear drive ignores both
    sign and phase; elliptical drive is distinguished by ratio and phase.
    """
    pol = str(row.get("polarization") or "").lower()
    sign = int(row.get("sign")) if row.get("sign") is not None else 0
    if pol == "circular":
        return (sign, pol, None, None)
    if pol == "linear":
        return (0, pol, None, None)
    return (0, pol, row.get("ellipticity"), row.get("phi_rad"))


def _curve_group_key(row):
    """Physical grouping key for one gap-vs-field curve."""
    return (row.get("hw_ev"),) + _map_group_key(row)


def _gap_map_filename(gkey, all_keys):
    """Physical gap-map filename; never uses a meaningless numeric index."""
    if len(all_keys) == 1:
        return "gap_map.png"
    sign, pol, rat, phi = gkey
    pol_s = str(pol)
    parts = [pol_s]
    same_pol = [k for k in all_keys if k[1] == pol_s]
    signs = {k[0] for k in same_pol}
    if pol_s == "circular" or len(signs) > 1:
        parts.append("plus" if float(sign) > 0 else "minus")
    if pol_s == "elliptical":
        rats = {round(float(k[2]), 8) for k in same_pol
                if k[2] is not None}
        if len(rats) > 1 and rat is not None:
            parts.append("r" + _param_tag(rat))
        phis = {round(float(k[3]), 8) for k in same_pol
                if k[3] is not None}
        if len(phis) > 1 and phi is not None:
            deg = float(phi) * 180.0 / np.pi
            parts.append("phi" + _param_tag(round(deg, 6)) + "deg")
    return "gap_map_" + "_".join(parts) + ".png"


def _scan_exact_summary(fs, rows):
    """Consistent exact-solver status across cache, JSON and CSV."""
    do_quasi = bool(fs.get("do_quasi"))
    do_exact = bool(fs.get("do_exact"))
    solved = [r.get("exact_solvers") or {} for r in rows
              if r.get("exact_solvers")]
    ex_ok = do_exact and any(x.get("exact_status") == "EXECUTED"
                             for x in solved)
    qu_ok = do_quasi and any(x.get("quasi_status") == "EXECUTED"
                             for x in solved)
    exact_status = ("EXECUTED" if ex_ok else
                    ("NOT_REQUESTED" if not do_exact else "NOT_EVALUATED"))
    quasi_status = ("EXECUTED" if qu_ok else
                    ("NOT_REQUESTED" if not do_quasi else "NOT_EVALUATED"))
    status = ("EXECUTED" if (ex_ok or qu_ok) else
              ("NOT_REQUESTED" if not (do_exact or do_quasi)
               else "NOT_EVALUATED"))
    kpoints = []
    for r in rows:
        for k in r.get("exact_kpoints") or []:
            if k not in kpoints:
                kpoints.append(k)
    return dict(do_quasi=do_quasi, do_exact=do_exact,
                status=status, exact_status=exact_status,
                quasi_status=quasi_status,
                n_points=len(solved), exact_kpoints=kpoints,
                exact_solver_status=(normalize_status(
                    rows[0].get("exact_solver_status"))
                    if rows and status == "EXECUTED" else status),
                note=("listed exact_kpoints only (local verification, not "
                      "whole Brillouin-zone PASS)"))


def run_field_scan_v040(cfg, model, outdir, prog, results=None):
    """Resumable parameter scan with complete canonical parameter keys."""
    fs = dict(cfg.get("field_scan") or {})
    nk_raw = fs.get("scan_nk")
    kmesh = ([24, 24, 1] if nk_raw is None
             else _validate_nk(nk_raw, "scan_nk"))
    ref_raw = fs.get("refine_nk")
    refine_nk = (None if ref_raw is None
                 else _validate_nk(ref_raw, "refine_nk"))
    candidate_gap = _finite_number(fs.get("candidate_gap_ev", 0.02),
                                   "candidate_gap_ev", nonnegative=True)
    params = _effective_params(cfg, model)
    occ_raw = cfg.get("num_occupied_bands")
    if occ_raw is None:
        occ_raw = cfg.get("num_electrons")
    occ = None if occ_raw is None else int(occ_raw)
    if occ is None:
        raise V040Error(
            "field_scan requires num_occupied (or num_electrons) for "
            "band-gap evaluation")
    combos, mode = _scan_combinations(cfg, model)
    if not combos:
        raise V040Error("field_scan produced 0 scan points; check the scan axes")
    model_fp = _model_fingerprint(model, cfg)
    os.makedirs(outdir, exist_ok=True)
    cache_path = os.path.join(outdir, "field_scan_cache.json")
    cache = _load_scan_cache(cache_path) if cfg.get("resume") else {}
    coarse_keys = []
    for _, _, _, _, _, d in combos:
        payload = _canonical_scan_payload(model_fp, cfg, params, d, kmesh,
                                          occ, purpose="coarse")
        coarse_keys.append(_point_cache_key(payload))
    prog.total = len(combos)
    prog.done = 0
    prog.start("field_scan", f"{len(combos)} points, mesh={kmesh}, "
                             f"mode={params['mode']}, scan_mode={mode}")
    rows = []
    cache_hits = 0
    refine_hits = 0
    for idx, (hw, kA, e0, sign, pol, d) in enumerate(combos):
        key = coarse_keys[idx]
        if key in cache:
            row = dict(cache[key])
            cache_hits += 1
            prog.update(cache_hit=True, detail=f"hw={hw}, kA={kA}, E0={e0}")
        else:
            row = _scan_point(model, cfg, params, d, kmesh, occ)
            row["kind"] = "uniform_mesh_effective"
            row["scope"] = "uniform Brillouin-zone k mesh (coarse)"
            row["mesh"] = "x".join(str(int(x)) for x in kmesh)
            row["num_occupied_bands"] = occ
            row["cache_key"] = key
            cache[key] = row
            _save_scan_cache(cache_path, cache)
            prog.update(cache_hit=False,
                        detail=f"hw={hw}, kA={kA}, E0={e0}, sign={sign}, pol={pol}")
        # Candidate refinement on a denser mesh: cached independently.
        if refine_nk and row.get("min_direct_gap_ev") is not None \
                and float(row["min_direct_gap_ev"]) <= candidate_gap:
            r_payload = _canonical_scan_payload(
                model_fp, cfg, params, d, refine_nk, occ, purpose="refined")
            r_key = _point_cache_key(r_payload)
            if r_key in cache:
                ref = dict(cache[r_key])
                refine_hits += 1
            else:
                ref = _scan_point(model, cfg, params, d, refine_nk, occ)
                ref["kind"] = "refined_mesh_effective"
                ref["scope"] = "refined uniform Brillouin-zone k mesh"
                ref["mesh"] = "x".join(str(int(x)) for x in refine_nk)
                ref["num_occupied_bands"] = occ
                ref["cache_key"] = r_key
                cache[r_key] = ref
                _save_scan_cache(cache_path, cache)
            for field in ("min_direct_gap_ev", "indirect_gap_ev",
                          "min_gap_k_frac", "vbm_k_frac", "cbm_k_frac",
                          "vbm_ev", "cbm_ev", "truncation_status",
                          "physics_status", "exact_status",
                          "exact_solver_status", "validity_status",
                          "exact_kpoints", "exact_validation_scope",
                          "exact_solvers"):
                row["refined_" + field] = ref.get(field)
            row["refined_mesh"] = ref["mesh"]
            row["refined_cache_key"] = r_key
            row["refined_cache_hit"] = r_key in cache and refine_hits > 0
        rows.append(row)

    csv_path = os.path.join(outdir, "gap_report.csv")
    csv_rows = []
    for r in rows:
        csv_rows.append(dict(r))
        if r.get("refined_min_direct_gap_ev") is not None:
            ref = dict(r)
            ref["kind"] = "refined_mesh_effective"
            ref["scope"] = "refined uniform Brillouin-zone k mesh"
            ref["mesh"] = r.get("refined_mesh")
            ref["min_direct_gap_ev"] = r.get("refined_min_direct_gap_ev")
            ref["indirect_gap_ev"] = r.get("refined_indirect_gap_ev")
            ref["min_gap_k_frac"] = r.get("refined_min_gap_k_frac")
            ref["vbm_k_frac"] = r.get("refined_vbm_k_frac")
            ref["cbm_k_frac"] = r.get("refined_cbm_k_frac")
            ref["vbm_ev"] = r.get("refined_vbm_ev")
            ref["cbm_ev"] = r.get("refined_cbm_ev")
            for field in ("truncation_status", "physics_status",
                          "exact_status", "exact_solver_status",
                          "validity_status", "exact_kpoints",
                          "exact_validation_scope", "exact_solvers"):
                ref[field] = r.get("refined_" + field)
            ref["cache_key"] = r.get("refined_cache_key")
            csv_rows.append(ref)
    _gap_report_csv(csv_path, csv_rows)

    pc = PlotConfig.from_config(cfg)
    x_field = "E0_v_nm" if mode == "fixed_e0" else "kA_inv_ang"
    x_label = ("Peak electric field E0 (V/nm)" if mode == "fixed_e0"
               else f"Field amplitude kA ({'Å$^{-1}$'})")
    generated = []

    # Curves: bind each curve to its physical key so filtering by
    # polarization/handedness never relies on two containers' order.
    groups = {}
    for r in rows:
        gkey = _curve_group_key(r)
        groups.setdefault(gkey, []).append(r)
    curve_items = []
    for gkey, grp in sorted(groups.items(), key=lambda kv: str(kv[0])):
        hw, sign, pol, rat, phi = gkey
        by_x = {}
        for r in grp:
            val = r.get("min_direct_gap_ev")
            by_x[float(r[x_field])] = (np.nan if val is None
                                       else float(val))
        xs_sorted = sorted(by_x)
        bits = [f"ħω={float(hw):g} eV"]
        if int(sign) != 0:
            bits.append(f"s={int(sign):+d}")
        bits.append(str(pol))
        if pol == "elliptical" and rat is not None:
            bits.append(f"r={float(rat):g}")
        if pol in ("elliptical", "linear") and phi is not None:
            bits.append(f"φ={float(phi):g}")
        curve = ([float(x) for x in xs_sorted],
                 [float(by_x[x]) for x in xs_sorted], ", ".join(bits))
        curve_items.append((gkey, curve))
    curves = [c for _, c in curve_items]
    if len(rows) > 1:
        name = "gap_vs_field.png"
        render(None, None, path=os.path.join(outdir, name),
               pc=pc, mode="gap_vs_field", curves=curves,
               xlabel=x_label)
        generated.append(name)
        pols = sorted({str(gk[2]) for gk, _ in curve_items})
        if len(pols) > 1:
            for pol in pols:
                sub = [c for gk, c in curve_items if gk[2] == pol]
                safe = str(pol).lower().replace(" ", "_")
                name = f"gap_vs_field_{safe}.png"
                render(None, None, path=os.path.join(outdir, name),
                       pc=pc, mode="gap_vs_field", curves=sub,
                       xlabel=x_label)
                generated.append(name)
    # 2D gap map: one per physical (sign, polarization, ellipticity, phase)
    # group, with descriptive filenames for multi-parameter scans.
    hws = sorted({r["hw_ev"] for r in rows})
    xs = sorted({r[x_field] for r in rows})
    if len(hws) > 1 and len(xs) > 1:
        map_groups = {}
        for r in rows:
            gk = _map_group_key(r)
            map_groups.setdefault(gk, []).append(r)
        all_keys = sorted(map_groups, key=lambda k: str(k))
        used_names = set()
        for gk in all_keys:
            grp = map_groups[gk]
            Z = np.full((len(hws), len(xs)), np.nan)
            for r in grp:
                if r.get("min_direct_gap_ev") is not None:
                    Z[hws.index(r["hw_ev"]),
                      xs.index(r[x_field])] = float(r["min_direct_gap_ev"])
            name = _gap_map_filename(gk, all_keys)
            if name in used_names:
                # Defensive fallback: keep physical tags and add a stable
                # parameter suffix rather than a meaningless numeric index.
                sign, pol, rat, phi = gk
                extra = [("plus" if float(sign) > 0 else "minus")]
                if rat is not None:
                    extra.append("r" + _param_tag(rat))
                if phi is not None:
                    extra.append("phi" + _param_tag(
                        round(float(phi) * 180.0 / np.pi, 6)) + "deg")
                name = (f"gap_map_{pol}_" + "_".join(extra) + ".png")
            used_names.add(name)
            render(None, None, path=os.path.join(outdir, name),
                   pc=pc, mode="gap_map", x_curve=hws, y_curve=xs,
                   z_curve=Z, xlabel=x_label,
                   ylabel="Photon energy ħω (eV)")
            generated.append(name)
    summary = dict(
        points=len(rows), cache_hits=cache_hits,
        refined_cache_hits=refine_hits,
        initial_cache_points=(len(cache) - cache_hits) if cfg.get("resume")
        else 0,
        scan_mode=mode, x_field=x_field, mesh=list(kmesh),
        refine_nk=refine_nk, candidate_gap_ev=candidate_gap,
        cache_schema=CACHE_SCHEMA,
        cache_key_scheme=("sha256(cache_schema + model_fingerprint + "
                          "algorithm_version + num_occupied_bands + "
                          "normalized_drive + solver_settings + "
                          "validity_thresholds + mesh + purpose)"),
        exact_solvers=_scan_exact_summary(fs, rows),
        csv=csv_path, cache=cache_path, rows=rows)
    prog.finish()
    if results is not None:
        results["field_scan"] = summary
        results["output_files"] = ["gap_report.csv", "field_scan_cache.json",
                                   "result.json", "run.log"] + generated
        results["figures"] = list(generated)
        results["gap_scope_note"] = (
            "scan gaps are sampled on uniform Brillouin-zone k meshes; "
            "direct-gap closure is not evidence of a topological phase "
            "transition")
    return summary
