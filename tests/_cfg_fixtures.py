# -*- coding: utf-8 -*-
"""Small analytic configuration helpers shared by the CLI tests.

The public package does not ship a ``configs/`` directory; the example inputs
live in ``tests/cases/``.  The CLI tests still need a small analytic model
configuration file, so they build one in a temporary directory from the
dictionaries below (two-band Rashba and Rashba+ Dresselhaus models).
"""
from __future__ import annotations

import json
import os

RASHBA = {
    "name": "Rashba",
    "kind": "analytic",
    "model": {
        "type": "rashba",
        "hbar2_over_2m": 0.5,
        "alpha": 0.1,
    },
    "kmesh": {"n": 11, "kmax": 0.15},
    "spin": {"source": "pauli"},
    "drive": {
        "hw": 1.0,
        "gamma": 0.05,
        "polarization": "circular",
        "sign": -1,
        "a_ref": 1.0,
    },
}

RASHBA_DRESSELHAUS = {
    "name": "RashbaDresselhaus",
    "kind": "analytic",
    "model": {
        "type": "rashba_dresselhaus",
        "hbar2_over_2m": 0.5,
        "alpha": 0.1,
        "beta": 0.1,
    },
    "kmesh": {"n": 11, "kmax": 0.15},
    "spin": {"source": "pauli"},
    "drive": {
        "hw": 1.0,
        "gamma": 0.05,
        "polarization": "circular",
        "sign": -1,
        "a_ref": 1.0,
    },
}


def write_cfg(path, base, **overrides):
    """Write a copy of ``base`` (optionally overridden) as JSON and return path."""
    cfg = json.loads(json.dumps(base))
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **value}
        else:
            cfg[key] = value
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)
    return path
