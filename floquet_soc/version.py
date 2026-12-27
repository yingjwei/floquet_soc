# -*- coding: utf-8 -*-
"""Floquet-SOC framework version information."""
__version__ = "0.4.4"
#: Bumped whenever the physics/solver algorithm changes.  Cache keys and
#: scan checkpoints include this tag; the v0.3.2 physics core is frozen.
ALGORITHM_VERSION = "vv1-peierls-ndegen-wsvec-0.3.2"
__release__ = (
    "Release 0.4.4: final stability patch on the frozen v0.3.2 physics core - "
    "unified user a_ref priority in single-point and scan drives, complete "
    "input/scan/output preflight before any old result is cleaned with "
    "symlink checks on overwrite and resume, and one-to-one periodic / "
    "physical-branch exact quasienergy spectrum matching that marks "
    "unreliable matches as unverified.")
