# -*- coding: utf-8 -*-
"""Floquet-SOC framework version information."""
__version__ = "0.4.9"
#: Bumped whenever the physics/solver algorithm changes.  Cache keys and
#: scan checkpoints include this tag; the frozen v0.3.2 Peierls/van Vleck/
#: real-space convolution core is unchanged apart from decoupling the explicit
#: Fourier truncation ``pmax`` from the Sambe photon window ``m_sp`` in 0.4.7.
#: The 0.4.8 and 0.4.9 releases keep this algorithm tag deliberately
#: unchanged: the verified core formulas are frozen. 0.4.9 is a verification
#: and release-integration patch: it preserves the magnetic-model regression
#: established by an external independent re-computation, keeps all topology
#: and WannierTools cross-checks outside the main program, and publishes the
#: six-layer acceptance report without modifying any physics formula.
ALGORITHM_VERSION = "vv1-peierls-ndegen-wsvec-0.4.7"
__release__ = (
    "Release 0.4.9: verification-integration and release-stability patch on "
    "the frozen 0.4.7 physics core. Keeps the six exchange_rashba magnetic "
    "regression cases, the two-dimensional BZ gap/node diagnostics and the "
    "external WannierTools cross-check in the independent test bundle, "
    "documents the BiSb time-reversal spectral-difference diagnosis and the "
    "limits of the high-frequency approximation, and publishes a layered "
    "acceptance report that never substitutes one verification layer for "
    "another.")
