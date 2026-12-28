# -*- coding: utf-8 -*-
"""Floquet-SOC framework version information."""
__version__ = "0.4.8"
#: Bumped whenever the physics/solver algorithm changes.  Cache keys and
#: scan checkpoints include this tag; the frozen v0.3.2 Peierls/van Vleck/
#: real-space convolution core is unchanged apart from decoupling the explicit
#: Fourier truncation ``pmax`` from the Sambe photon window ``m_sp`` in 0.4.7.
#: The 0.4.8 release keeps this algorithm tag deliberately unchanged: the
#: verified core formulas are frozen, and 0.4.8 only adds material validation,
#: Wannier-centre provenance, example integration and release polish.
ALGORITHM_VERSION = "vv1-peierls-ndegen-wsvec-0.4.7"
__release__ = (
    "Release 0.4.8: material-validation and release-stability patch on the "
    "frozen 0.4.7 physics core. Integrates the MoS2, WS2 and exchange_rashba "
    "reference models with their true Wannier centres, recovers real Wannier "
    "centres where original wannier90.wout data exist, makes missing-centre "
    "Bravais-only geometry explicit, completes dressed-HR export/read-back "
    "checks on real semiconductors, clarifies high-frequency validity limits "
    "and publishes the final layered verification report.")
