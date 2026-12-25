# -*- coding: utf-8 -*-
"""Synthetic-model performance benchmark (Floquet Peierls + effective hr).

Run with::

    python -m floquet_soc.benchmarks.performance

The models are dense random Hermitian hoppings on five lattice vectors, so
the cost is dominated by dense ``nw x nw`` linear algebra.  Reported values:
wall time of the Peierls component construction (``pmax = 3``), the
real-space pairwise-FFT export, one effective Hamiltonian at k = 0, the
analytical memory estimate of the export and the process peak working set.
"""
from __future__ import annotations

import gc
import os
import time

import numpy as np

from ..drives.peierls import Drive, peierls_hr_components
from ..solvers.effective import effective_hamiltonian
from ..solvers.effective_hr import (_grid_arrays, effective_real_space,
                                       estimate_bytes)


class SyntheticModel:
    """Minimal model exposing the attributes used by the Peierls/export code."""

    def __init__(self, nw, seed=0, a=4.0):
        rng = np.random.default_rng(seed)
        self.nw = nw
        self.a = float(a)
        self.lattice = np.diag([a, a, 20.0])
        self.a_ref = a
        R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0],
                      [0, 1, 0], [0, -1, 0]], int)
        self.Rlist = R
        self.ndegen = np.ones(len(R), int)
        tau = rng.random((nw, 3)) * 0.2 * a
        self.tau = tau
        H = np.zeros((len(R), nw, nw), complex)
        for i in range(len(R)):
            A = rng.normal(size=(nw, nw)) + 1j * rng.normal(size=(nw, nw))
            H[i] = 0.5 * (A + A.conj().T)
        # scale so that the hopping/eV magnitudes are physically moderate
        self.HR = H / np.sqrt(nw)
        self.HR_full = None
        self.Rlist_full = None
        self.displacement_tensor = lambda: (
            (R[:, None, None, :] * a)
            + tau[None, None, :, :] - tau[None, :, None, :])


def peak_rss_bytes():
    """Process peak working set (Windows) or ru_maxrss (POSIX), best effort."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD),
                            ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            handle = kernel32.GetCurrentProcess()
            fn = ctypes.windll.psapi.GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE,
                           ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                           wintypes.DWORD]
            fn.restype = wintypes.BOOL
            ok = fn(handle, ctypes.byref(counters), counters.cb)
            if ok:
                return int(counters.PeakWorkingSetSize)
        else:
            import resource
            return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:                                     # noqa: BLE001
        pass
    return None


def benchmark_size(nw, *, pmax=3, hw=2.0, gamma=0.6, seed=0):
    model = SyntheticModel(nw, seed=seed)
    drive = Drive(hw=hw, gamma=gamma, a_ref=model.a_ref, polarization="circular")
    gc.collect()
    t0 = time.perf_counter()
    hr = peierls_hr_components(model, drive, pmax=pmax)
    t_peierls = time.perf_counter() - t0
    R = np.asarray(hr["Rlist"], int)
    comps = {p: hr["Hp_R"][p] / hr["ndegen"][:, None, None]
             for p in hr["Hp_R"]}
    estimate_bytes(R, comps, nw, max_bytes=1 << 62)
    R, rmin, shape, out_shape, n_grid, n_out = _grid_arrays(R, comps, nw)
    per_mat = n_out * nw * nw * 16
    grid_bytes = int(np.prod(shape)) * nw * nw * 16
    est = per_mat * 4 + grid_bytes
    gc.collect()
    t0 = time.perf_counter()
    R_out, T_eff = effective_real_space(R, comps, hw)
    t_export = time.perf_counter() - t0
    del T_eff, R_out
    gc.collect()
    t0 = time.perf_counter()
    sense = effective_hamiltonian(model, drive, np.zeros(3), pmax=pmax,
                                  check_validity="off")
    t_effk = time.perf_counter() - t0
    del sense, comps, hr
    gc.collect()
    return dict(nw=nw, nR=len(R), n_out=int(n_out),
                t_peierls_s=float(t_peierls), t_export_s=float(t_export),
                t_effective_k_s=float(t_effk),
                estimate_export_mb=float(est / 2**20),
                peak_rss_mb=(None if peak_rss_bytes() is None
                             else float(peak_rss_bytes() / 2**20)))


def run(sizes=(26, 104, 156, 488), outdir=None):
    """Benchmark several synthetic models and optionally write a JSON report."""
    import json
    rows = []
    for nw in sizes:
        row = benchmark_size(int(nw))
        rows.append(row)
        print(f"nw={row['nw']:4d}  peierls={row['t_peierls_s']:.3f}s  "
              f"export={row['t_export_s']:.3f}s  "
              f"eff_k={row['t_effective_k_s']:.3f}s  "
              f"estimate={row['estimate_export_mb']:.1f} MB  "
              f"peak_rss={row['peak_rss_mb']:.1f} MB")
    report = dict(sizes=list(sizes), rows=rows,
                  platform=os.name,
                  python=__import__("sys").version.split()[0],
                  numpy=np.__version__)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "performance.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    return report


if __name__ == "__main__":
    run()
