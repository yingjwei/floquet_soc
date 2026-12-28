# -*- coding: utf-8 -*-
"""Floquet-SOC framework version information."""
__version__ = "0.4.6"
#: Bumped whenever the physics/solver algorithm changes.  Cache keys and
#: scan checkpoints include this tag; the v0.3.2 physics core is frozen.
ALGORITHM_VERSION = "vv1-peierls-ndegen-wsvec-0.3.2"
__release__ = (
    "Release 0.4.6: validation and simplification patch on the frozen v0.3.2 "
    "physics core - physical-drive deduplication in field scans (linear "
    "polarization independent of handedness, equivalent circular/elliptical "
    "drives merged consistently across cache, progress, resume and outputs), "
    "CSV/JSON status ordering with one explicit status vocabulary and "
    "local exact-k-point scope, and expanded public example coverage.")
