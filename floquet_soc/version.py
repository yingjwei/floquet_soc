# -*- coding: utf-8 -*-
"""Floquet-SOC framework version information."""
__version__ = "0.4.7"
#: Bumped whenever the physics/solver algorithm changes.  Cache keys and
#: scan checkpoints include this tag; the frozen v0.3.2 Peierls/van Vleck/
#: real-space convolution core is unchanged apart from decoupling the explicit
#: Fourier truncation ``pmax`` from the Sambe photon window ``m_sp``.
ALGORITHM_VERSION = "vv1-peierls-ndegen-wsvec-0.4.7"
__release__ = (
    "Release 0.4.7: scientific-correctness patch decoupling the explicit "
    "Fourier/Bessel truncation pmax from the Sambe photon window m_sp across "
    "all first-order van Vleck paths (bands, field scans, HR export, read-back, "
    "convergence and diagnostics), restoring HR export consistency on real "
    "materials, with reproducible example roots, unified handedness "
    "definition, resource estimates and explicit wsvec configuration.")
