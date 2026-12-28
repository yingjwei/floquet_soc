# -*- coding: utf-8 -*-
"""Floquet-SOC framework version information."""
__version__ = "0.4.5"
#: Bumped whenever the physics/solver algorithm changes.  Cache keys and
#: scan checkpoints include this tag; the v0.3.2 physics core is frozen.
ALGORITHM_VERSION = "vv1-peierls-ndegen-wsvec-0.3.2"
__release__ = (
    "Release 0.4.5: final maintenance patch on the frozen v0.3.2 physics core - "
    "correct polarization/handedness grouping and visible single-point markers "
    "in field-scan plots, complete scan/occupancy/mesh preflight shared by "
    "check and run with concise input errors, accurate output_files "
    "bookkeeping with physical gap-map names, bounded stage progress separated "
    "from k-point sampling, and a self-contained server example package.")
