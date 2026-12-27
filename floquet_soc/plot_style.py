# -*- coding: utf-8 -*-
"""Compatibility helpers on top of :mod:`floquet_soc.plotting`.

All figures in the package share the single publication-style baseline in
:mod:`floquet_soc.plotting` (white background, black axes, inward ticks,
600 dpi PNG output, Times New Roman with Liberation/DejaVu fallback).  This
module exposes the older helper API used by the CLI and benchmarks
(``apply_style``, ``enforce_style``, colourbar / k-path / reference-line
helpers and PNG-only ``save_figure``) without defining a second style.

``save_figure`` only writes PNG; any other suffix raises ``ValueError``.
"""
from __future__ import annotations

from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402

from . import plotting as _plotting                 # noqa: E402

#: Unified rc baseline (single source of truth: plotting.BASE_RC).
STYLE = dict(_plotting.BASE_RC)
STYLE.update({
    "axes.titlesize": 10,
    "figure.titlesize": 10,
})

#: Type scale for callers that set font sizes explicitly.
FONTS = dict(label=11, tick=10, title=10, suptitle=10, legend=9, sym=10,
             cbar=11, cbar_tick=10, cbar_spin=11, cbar_spin_tick=11)

# Wong (2011) colour-blind-safe palette.
COLOR_SINGLE = "#333333"
COLOR_REF = "#0072B2"
COLOR_CMP = "#D55E00"
COLOR_FERMI = "#333333"
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
           "#E69F00", "#56B4E9", "#F0E442", "#000000"]

FIG_SINGLE = (8.0 / 2.54, 8.0 / 2.54)
FIG_2PANEL = (13.0 / 2.54, 5.2 / 2.54)
FIG_3PANEL = (16.0 / 2.54, 5.0 / 2.54)


@contextmanager
def apply_style():
    """Context manager applying the unified rc baseline."""
    with plt.rc_context(STYLE):
        yield


def enforce_style():
    """Apply the unified rc baseline to the current matplotlib rcParams."""
    plt.rcParams.update(STYLE)


def add_colorbar(fig, mappable, ax, label="", label_fontsize=None,
                 tick_fontsize=None, **kw):
    """Create a colorbar with the global label/tick font sizes."""
    cbar = fig.colorbar(mappable, ax=ax, **kw)
    if label:
        cbar.set_label(label, fontsize=label_fontsize or FONTS["cbar"])
    cbar.ax.tick_params(labelsize=tick_fontsize or FONTS["cbar_tick"])
    return cbar


def kpath_distance(kpts, lattice=None):
    """Cumulative Cartesian k-distance in Å⁻¹ (single implementation).

    Delegates to :func:`floquet_soc.core.geometry.kpath_distance`, which uses
    the full 3D reciprocal metric ``B = 2*pi*inv(A).T`` and keeps kz.
    """
    from .core.geometry import kpath_distance as _kpath_distance
    return _kpath_distance(kpts, lattice)


def sym_positions(kd, labels, node_indices=None):
    """Positions of high-symmetry labels from actual path nodes."""
    from .core.geometry import sym_positions_from_nodes
    if node_indices is not None:
        return sym_positions_from_nodes(kd, node_indices)
    n = len(kd)
    nl = len(labels) if labels else 0
    if nl <= 1:
        return np.array([kd[0]])
    nseg = (n - 1) // (nl - 1)
    pos = np.array([min(i * nseg, n - 1) for i in range(nl)], dtype=int)
    return sym_positions_from_nodes(kd, pos)


def add_sym_labels(ax, kd, labels, fontsize=None, node_indices=None):
    """Light-grey thin high-symmetry lines + LaTeX Gamma labels."""
    if fontsize is None:
        fontsize = FONTS["sym"]
    pos = sym_positions(kd, labels, node_indices=node_indices)
    ticklabels = [r"$\Gamma$" if str(l).upper() in ("G", "GAMMA", "Γ")
                  else str(l) for l in (labels or [])]
    ax.set_xticks(pos)
    ax.set_xticklabels(ticklabels, fontsize=fontsize)
    for p in pos:
        ax.axvline(p, color="#c8c8c8", ls="-", lw=0.6, alpha=0.9, zorder=0)
    ax.set_xlim(kd[0], kd[-1])


def add_reference_line(ax, y=0.0, lw=0.5, alpha=0.5):
    ax.axhline(y, color="gray", ls="--", lw=lw, alpha=alpha)


def save_figure(fig, path, dpi=None):
    """Save PNG at 600 dpi by default (delegates to plotting.save_png)."""
    return _plotting.save_png(fig, path, dpi=dpi)
