# -*- coding: utf-8 -*-
"""floquet_soc — Wannier-based Floquet and spin-orbit-coupling toolkit."""
import os as _os

# BLAS / OpenMP thread control must happen before numpy is imported (the
# package is always imported before any of its submodules).  Setting the
# standard vendor variables here makes ``FLOQUET_SOC_THREADS=N`` effective for
# numpy/scipy on Linux, macOS and Windows without touching the host shell.
_threads = _os.environ.get("FLOQUET_SOC_THREADS")
if _threads:
    for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        _os.environ.setdefault(_var, _threads)
    del _var

del _os

from .version import __version__  # single source of truth: floquet_soc/version.py

__status__ = f"release {__version__}"
