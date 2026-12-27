# -*- coding: utf-8 -*-
"""Floquet-SOC framework version information."""
__version__ = "0.4.3"
#: Bumped whenever the physics/solver algorithm changes.  Cache keys and
#: scan checkpoints include this tag; the v0.3.2 physics core is frozen.
ALGORITHM_VERSION = "vv1-peierls-ndegen-wsvec-0.3.2"
__release__ = (
    "Release 0.4.3: final defect-fix release on the frozen v0.3.2 physics "
    "core - safe non-destructive output handling with input-conflict checks, "
    "correct gamma = kA * a_ref field scans, scalar E0 fixed-field scans, "
    "non-zero energy-reference zoom, honest validity diagnostics (HR "
    "read-back separated from DFT-Wannier fit error, 1D k-path separated from "
    "full-BZ convergence, no automatic PASS for unmeasured checks), corrected "
    "graphene example metadata, and single-figure PNG output throughout.")
