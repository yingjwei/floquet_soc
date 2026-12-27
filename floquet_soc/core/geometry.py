# -*- coding: utf-8 -*-
"""Unified reciprocal-space geometry for k-paths (v0.4.0).

All k-path distances in the package are cumulative norms of Cartesian
reciprocal vectors in Å⁻¹::

    A = lattice rows (Å)
    B = 2*pi * inverse(A).T          # rows b1, b2, b3
    k_cart = k_frac @ B
    distance = cumulative_norm(diff(k_cart, axis=0))

The full three-dimensional vector is used; kz is never silently dropped.
High-symmetry tick positions come from the actual path nodes, never from an
equally spaced division of the horizontal axis.
"""
from __future__ import annotations

import numpy as np


def reciprocal_matrix(lattice):
    """Reciprocal lattice rows ``B = 2*pi * inv(A).T`` in Å⁻¹."""
    A = np.asarray(lattice, float)
    if A.shape != (3, 3):
        raise ValueError(f"lattice must be a 3x3 matrix, got {A.shape}")
    if abs(np.linalg.det(A)) < 1e-14:
        raise ValueError("lattice is singular (zero cell volume)")
    return 2.0 * np.pi * np.linalg.inv(A).T


def kpath_distance(kpts, lattice=None):
    """Cumulative Cartesian k-path distance in Å⁻¹ from fractional k-points.

    ``lattice`` is the 3x3 real-space lattice (rows in Å).  When it is None
    (analytic continuum models without a lattice), a unit index axis is
    returned so those figures remain usable.
    """
    k = np.atleast_2d(np.asarray(kpts, float))
    if k.shape[1] != 3:
        raise ValueError(f"k-points must have 3 components, got {k.shape}")
    if lattice is None:
        return np.arange(len(k), dtype=float)
    B = reciprocal_matrix(lattice)
    kcart = k @ B
    d = np.linalg.norm(np.diff(kcart, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def kpath_distance_from_cart(kcart):
    """Cumulative distance in Å⁻¹ from already Cartesian k-points."""
    kc = np.atleast_2d(np.asarray(kcart, float))
    d = np.linalg.norm(np.diff(kc, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def match_kpath_nodes(kpts, node_kpts, tol=1e-8):
    """Indices in ``kpts`` where each actual path node occurs.

    Nodes are matched by their fractional coordinates (including kz).  No
    equal-spacing assumption is made.  Raises ValueError when a declared node
    cannot be found on the sampled path.
    """
    k = np.asarray(kpts, float)
    nodes = np.asarray(node_kpts, float)
    out = []
    for j, node in enumerate(nodes):
        dist = np.linalg.norm(k - node, axis=1)
        hit = int(np.argmin(dist))
        if dist[hit] > tol:
            raise ValueError(
                f"k-path node {j} {node.tolist()} is not present in the "
                f"sampled k-points (nearest distance {dist[hit]:.3e})")
        out.append(hit)
    return out


def sym_node_indices(nk, labels, nk_seg=None, kpts=None, node_kpts=None):
    """Indices of high-symmetry nodes along a generated k-path.

    When the actual ``node_kpts`` are given, they are matched against
    ``kpts``; when ``nk_seg`` is supplied and matches the generated length,
    nodes are exactly ``j * nk_seg``.  Equal division of the horizontal axis
    is never used to infer high-symmetry positions.
    """
    n_labels = len(labels or [])
    if n_labels <= 1:
        return [0]
    if node_kpts is not None and kpts is not None:
        return match_kpath_nodes(kpts, node_kpts)
    if nk_seg is not None and (n_labels - 1) * int(nk_seg) + 1 == nk:
        return [j * int(nk_seg) for j in range(n_labels)]
    raise ValueError(
        "cannot locate high-symmetry nodes: provide node_kpts or nk_seg "
        "matching the generated path length")


def sym_positions_from_nodes(x, nodes):
    """x coordinates of high-symmetry nodes for the given distance array."""
    x = np.asarray(x, float)
    idx = np.clip(np.asarray(nodes, int), 0, len(x) - 1)
    return x[idx]
