# -*- coding: utf-8 -*-
"""Content fingerprints for model-level cache keys.

The real-space effective-Hamiltonian pipeline depends on every array that
enters the Wannier interpolation and the Peierls displacement

    d_ij(R) = R_cart + tau_j - tau_i:

the folded ``(R, ndegen, H)`` triple, the Wannier90 ``use_ws_distance``
expanded ``(Rlist_full, HR_full)`` pair when present, the lattice and the
Wannier centres ``tau``.  Sampling a subset of these arrays can collide
between a wsvec-on / wsvec-off model or between two centre geometries, so
the fingerprint hashes the complete contents with SHA-256.

The digest is recomputed from the current arrays on every call.  It is
deliberately **not** memoised on the model instance: in-place edits to
``HR``/``HR_full``, ``Rlist``/``Rlist_full`` or ``tau`` after a first
fingerprint would otherwise silently reuse a stale digest and hit a disk
cache built for the old model.  The arrays are small compared with the
solver work, so hashing once per cache-key construction is cheap.
"""
from __future__ import annotations

import hashlib

import numpy as np

#: Bumped whenever the data entering the effective-Hamiltonian kernel
#: (Peierls Fourier components + real-space convolution) changes.
ALGORITHM_VERSION = "floquet_soc.effective_hr.sha256.v2"


def _update_array(hasher, label: str, arr, dtype) -> None:
    a = np.ascontiguousarray(np.asarray(arr, dtype=dtype))
    hasher.update(label.encode("ascii"))
    hasher.update(f":{a.shape}:".encode("ascii"))
    hasher.update(a.tobytes())


def model_content_key(model) -> str:
    """Full-content SHA-256 fingerprint of a tight-binding / Wannier model.

    Recomputed on every call so any in-place change of the Hamiltonian
    matrices, R vectors, lattice or Wannier centres yields a new digest.
    """
    h = hashlib.sha256()
    h.update(ALGORITHM_VERSION.encode("ascii"))
    h.update(f"kind={getattr(model, 'kind', '')};".encode("utf-8"))
    h.update(f"nw={int(getattr(model, 'nw', 0))};".encode("ascii"))
    lattice = np.asarray(getattr(model, "lattice", np.eye(3)), float)
    _update_array(h, "lattice", lattice, np.float64)
    R = getattr(model, "Rlist", None)
    H = getattr(model, "HR", None)
    if R is not None and H is not None:
        deg = getattr(model, "ndegen", None)
        if deg is None:
            deg = np.ones(len(R), int)
        _update_array(h, "Rlist", R, np.int64)
        _update_array(h, "ndegen", deg, np.int64)
        _update_array(h, "HR", H, np.complex128)
    else:
        h.update(b"folded:absent;")
    Rf = getattr(model, "Rlist_full", None)
    Hf = getattr(model, "HR_full", None)
    if Rf is not None and Hf is not None:
        h.update(b"expanded:present;")
        _update_array(h, "Rlist_full", Rf, np.int64)
        _update_array(h, "HR_full", Hf, np.complex128)
    else:
        h.update(b"expanded:absent;")
    tau = getattr(model, "tau", None)
    if tau is not None:
        _update_array(h, "tau", tau, np.float64)
    else:
        h.update(b"tau:absent;")
    return h.hexdigest()
