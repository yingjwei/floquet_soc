# -*- coding: utf-8 -*-
"""Floquet-SOC framework version information."""
__version__ = "0.1.5-rc1"
__release__ = (
    "Benchmarked Wannier-Floquet-SOC research framework - validated "
    "numerical core, material-specific quantitative validation required. "
    "v0.1.5-rc1 is a numerical-core patch: Wannier90 WS supercell R sets for "
    "ODD mp_grid sizes are built correctly, and the Wannier-basis spin "
    "operator now interpolates with the same R/ndegen set as H(k) from "
    "wannier90_hr.dat (hexagonal/monoclinic WS sets are not simple boxes). "
    "Fixes the MoSSe 15x15x1 off-grid spin non-Hermiticity; Pt/PbNV "
    "regressions unchanged.")
