# -*- coding: utf-8 -*-
"""Per-run output directories: ``outputs/<material>/<run_id>/``.

Every user-facing calculation writes into a fresh directory; an existing
non-empty directory is never overwritten (historical results are evidence).
"""
from __future__ import annotations

import os
import time


class RunDirError(RuntimeError):
    pass


def make_run_dir(material: str, run_id: str | None = None,
                 outroot: str | None = None) -> str:
    """Create and return ``<outroot>/<material>/<run_id>``.

    ``outroot`` defaults to ``$FLOQUET_SOC_OUT`` or ``<repo>/outputs``.
    ``run_id`` defaults to a UTC timestamp.  A non-empty target raises
    :class:`RunDirError`.
    """
    if outroot is None:
        outroot = os.environ.get("FLOQUET_SOC_OUT")
    if outroot is None:
        outroot = os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))), "outputs")
    if run_id is None:
        run_id = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    path = os.path.abspath(os.path.join(outroot, material, run_id))
    if os.path.isdir(path) and os.listdir(path):
        raise RunDirError(f"refusing to overwrite non-empty run dir: {path}")
    os.makedirs(path, exist_ok=True)
    return path
