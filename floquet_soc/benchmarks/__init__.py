# -*- coding: utf-8 -*-
"""Analytic benchmark registry (all models are self-contained, no external data)."""
from __future__ import annotations

from . import (
    floquet_rashba,
    kane_mele,
    magnetic_soc,
    rashba,
    rashba_dresselhaus,
    spin_degenerate,
)

BENCHMARKS = {
    "rashba": rashba.run,
    "rashba_dresselhaus": rashba_dresselhaus.run,
    "floquet_rashba": floquet_rashba.run,
    "spin_degenerate": spin_degenerate.run,
    "magnetic_soc": magnetic_soc.run,
    "kane_mele": kane_mele.run,
}


def run_all(outdir=None):
    results = []
    for name, fn in BENCHMARKS.items():
        sub = None if outdir is None else f"{outdir}/{name}"
        results.append((name, fn(outdir=sub)))
    return results
