# -*- coding: utf-8 -*-
"""Floquet-SOC framework version information."""
__version__ = "0.4.0"
#: Bumped whenever the physics/solver algorithm changes.  Cache keys and
#: scan checkpoints include this tag; the v0.3.2 physics core is frozen.
ALGORITHM_VERSION = "vv1-peierls-ndegen-wsvec-0.3.2"
__release__ = (
    "Public release 0.4.0: turnkey Linux workflow built on the frozen v0.3.2 "
    "physics core - one floquet.in, strict physical units, seedname auto-"
    "discovery, structured BandData and unified publication-style PNG "
    "plotting with independent replot, lean output levels, calculation modes, "
    "resumable field scans, and standard wannier90_hr.dat export with "
    "independent read-back validation.")
