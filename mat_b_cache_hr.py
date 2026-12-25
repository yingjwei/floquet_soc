#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Cache a Wannier90 ``_hr.dat`` into npz through the package reader.

Rewritten 2026-12-24: uses :func:`floquet_soc.core.wannier.read_hr` (the
single package parser) instead of an external ``orbital_hotspots`` copy, and
writes a NEW file (``outputs/MAT_B/_cache/mat_b_hr_v2.npz``) with ndegen and
provenance metadata instead of overwriting the historical ``mat_b_hr.npz``
(which stored only R/HR and carried no ndegen/centres/lattice).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

from floquet_soc.core.model_factory import load_config
from floquet_soc.core.wannier import read_hr


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mat_b.json")
    ap.add_argument("--out", default="outputs/MAT_B/_cache/mat_b_hr_v2.npz")
    args = ap.parse_args(argv)
    cfg = load_config(os.path.abspath(args.config))
    hr_path = cfg["files"]["hr"]
    out = os.path.abspath(args.out)
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite existing cache: {out}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print("reading", hr_path)
    hr = read_hr(hr_path)
    meta = dict(hr_path=hr_path, hr_sha256=_sha256(hr_path),
                num_wann=int(hr["num_wann"]), nrpts=int(hr["nrpts"]),
                convention="H is raw H(R) (not divided by ndegen); divide "
                           "by ndegen when forming H(k), or build a "
                           "WannierModel via core.model_factory.build_model")
    np.savez_compressed(out, R=hr["R"], HR=hr["H"], ndegen=hr["ndegen"],
                        meta=np.array(json.dumps(meta)))
    print("saved", out, "R", hr["R"].shape, "HR", hr["H"].shape,
          "size MB %.1f" % (os.path.getsize(out) / 1e6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
