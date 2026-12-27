# -*- coding: utf-8 -*-
"""Floquet-SOC framework version information."""
__version__ = "0.4.2"
#: Bumped whenever the physics/solver algorithm changes.  Cache keys and
#: scan checkpoints include this tag; the v0.3.2 physics core is frozen.
ALGORITHM_VERSION = "vv1-peierls-ndegen-wsvec-0.3.2"
__release__ = (
    "Public release 0.4.2: turnkey Linux workflow built on the frozen v0.3.2 "
    "physics core - one floquet.in, strict physical units, seedname auto-"
    "discovery, structured BandData, unified single-figure publication-style "
    "PNG plotting, lean output levels, calculation modes, resumable field "
    "scans, standard wannier90_hr.dat export with independent read-back "
    "validation, and a public graphene example with standalone WannierTools "
    "verification data.")
