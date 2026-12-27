# -*- coding: utf-8 -*-
"""Publication-style plotting presets for ``floquet_soc``.

The module is the single in-package source of figure styling.  It has two
layers:

* ``BASE_RC`` -- white background, black frame, inward ticks, PNG-only output
  at 600 dpi, Linux-safe sans-serif font stack (Arial when installed,
  otherwise Liberation Sans / Nimbus Sans / DejaVu Sans);
* ``PRESETS`` -- per figure-kind overrides (rc parameters *and* layout tokens)
  for ``band`` (bands / spectra), ``scan`` (1D parameter scans), ``map``
  (2D colour maps), ``strip`` (multi-panel strips) and ``compare``.

Usage::

    from floquet_soc import plotting as P

    with P.apply("band"):
        T = P.tokens("band")
        fig, ax = plt.subplots(figsize=(T["fig_w"], T["fig_h"]))
        ...
        P.save_png(fig, "bands_static.png")
    P.save_data("bands.npz", x=x, e=e)       # data for independent replot

``apply`` is a :func:`matplotlib.pyplot.rc_context` wrapper, so the global
matplotlib state is restored on exit.  ``save_png`` only writes ``.png``
files; ``save_data`` stores the raw arrays (``.npz``) so a figure can be
redrawn without repeating the physics calculation.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")
import numpy as np

import matplotlib.pyplot as plt  # noqa: E402  (after matplotlib import)

#: Base rc parameters shared by every figure kind.
BASE_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Nimbus Sans",
                        "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 600,
    "figure.dpi": 150,
    "axes.linewidth": 1.2,
    "axes.edgecolor": "black",
    "axes.grid": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "xtick.major.size": 4.5,
    "ytick.major.size": 4.5,
    "xtick.minor.size": 2.5,
    "ytick.minor.size": 2.5,
    "xtick.minor.width": 0.9,
    "ytick.minor.width": 0.9,
    "legend.frameon": False,
    "font.size": 12.0,
    "axes.labelsize": 14.0,
    "xtick.labelsize": 12.0,
    "ytick.labelsize": 12.0,
    "legend.fontsize": 11.0,
}

#: Per figure-kind rc / token overrides.
PRESETS = {
    "band": dict(
        rc=dict(font_size=12.0, axes_lw=1.2, tick_w=1.2, tick_s=4.5,
                tick_minor=2.5, label_fs=14.0, tick_fs=12.0, legend_fs=11.0),
        tok=dict(fig_w=3.5, fig_h=3.5, dpi=600),
    ),
    "scan": dict(
        rc=dict(font_size=10.0, axes_lw=1.15, tick_w=1.15, tick_s=4.5,
                tick_minor=2.5, label_fs=11.5, tick_fs=10.5, legend_fs=9.5),
        tok=dict(fig_w=4.6, fig_h=3.3, dpi=600),
    ),
    "map": dict(
        rc=dict(font_size=10.0, axes_lw=1.1, tick_w=1.1, tick_s=4.0,
                tick_minor=2.2, label_fs=11.0, tick_fs=9.5, legend_fs=9.0),
        tok=dict(fig_w=4.2, fig_h=3.5, dpi=600),
    ),
    "strip": dict(
        rc=dict(font_size=10.0, axes_lw=1.0, tick_w=1.0, tick_s=3.5,
                tick_minor=2.0, label_fs=11.5, tick_fs=10.0, legend_fs=9.0),
        tok=dict(fig_w=4.2, fig_h=3.3, dpi=600),
    ),
    "compare": dict(
        rc=dict(font_size=10.0, axes_lw=1.0, tick_w=1.0, tick_s=4.0,
                tick_minor=2.5, label_fs=11.0, tick_fs=10.0, legend_fs=9.0),
        tok=dict(fig_w=4.2, fig_h=3.3, dpi=600),
    ),
}

#: Curve / annotation colours (colour-blind-safe red / blue / orange / grey).
COLORS = dict(
    red="#c40f0f", blue="#0d3b9f", orange="#e08a1e", gray="#707070",
    light="#bfbfbf", ef="#4d4d4d",
    black="#000000", green="#009E73", pink="#CC79A7", sky="#56B4E9",
)


def _preset(kind: str) -> dict:
    if kind not in PRESETS:
        raise KeyError(
            f"unknown plot preset {kind!r} (known: {', '.join(PRESETS)})")
    return PRESETS[kind]


def tokens(kind: str = "band", **over) -> dict:
    """Layout / style tokens for a figure kind (plain dict, safe to mutate)."""
    p = _preset(kind)
    t = dict(fig_w=p["tok"]["fig_w"], fig_h=p["tok"]["fig_h"],
             dpi=p["tok"]["dpi"],
             font_family="sans-serif", font_size=p["rc"]["font_size"],
             axes_lw=p["rc"]["axes_lw"], tick_w=p["rc"]["tick_w"],
             tick_s=p["rc"]["tick_s"], tick_minor=p["rc"]["tick_minor"],
             label_fs=p["rc"]["label_fs"], tick_fs=p["rc"]["tick_fs"],
             legend_fs=p["rc"]["legend_fs"], sym_fs=13.0,
             # band / curve defaults
             band_lw=1.1, band_alpha=1.0, band_color="black",
             effective_color="#C62828", ef_color="#808080",
             kgrid_color="#d0d0d0", kgrid_ls="-", kgrid_lw=0.6,
             kgrid_alpha=1.0)
    t.update(COLORS)
    t.update(over)
    return t


#: Translate shorthand preset token names to matplotlib rcParams.
_RC_ALIAS = {
    "font_size": ("font.size",),
    "axes_lw": ("axes.linewidth",),
    "tick_w": ("xtick.major.width", "ytick.major.width"),
    "tick_s": ("xtick.major.size", "ytick.major.size"),
    "tick_minor": ("xtick.minor.size", "ytick.minor.size"),
    "label_fs": ("axes.labelsize",),
    "tick_fs": ("xtick.labelsize", "ytick.labelsize"),
    "legend_fs": ("legend.fontsize",),
    "savefig_dpi": ("savefig.dpi",),
    "axes_grid": ("axes.grid",),
}


def build_rc(kind: str = "band", **overrides) -> dict:
    """Complete rc dict (``BASE_RC`` + preset + caller overrides)."""
    p = _preset(kind)
    rc = dict(BASE_RC)
    rc.update({
        "font.size": p["rc"]["font_size"],
        "axes.linewidth": p["rc"]["axes_lw"],
        "xtick.major.width": p["rc"]["tick_w"],
        "ytick.major.width": p["rc"]["tick_w"],
        "xtick.major.size": p["rc"]["tick_s"],
        "ytick.major.size": p["rc"]["tick_s"],
        "xtick.minor.size": p["rc"]["tick_minor"],
        "ytick.minor.size": p["rc"]["tick_minor"],
        "axes.labelsize": p["rc"]["label_fs"],
        "xtick.labelsize": p["rc"]["tick_fs"],
        "ytick.labelsize": p["rc"]["tick_fs"],
        "legend.fontsize": p["rc"]["legend_fs"],
    })
    for key, value in overrides.items():
        for rc_key in _RC_ALIAS.get(key, (key,)):
            rc[rc_key] = value
    return rc


@contextmanager
def apply(kind: str = "band", **overrides):
    """Context manager applying the preset's rc parameters.

    Example::

        with plotting.apply("band", font_size=11):
            ...
    """
    rc = build_rc(kind, **overrides)
    with plt.rc_context(rc):
        yield rc


def save_png(fig, path, dpi=None, **kw) -> str:
    """Save ``fig`` as PNG (the only supported format), close it.

    The suffix is forced to ``.png``; a non-PNG suffix raises ``ValueError``.
    """
    path = os.fspath(path)
    root, ext = os.path.splitext(path)
    if ext.lower() in ("", ".png"):
        path = root + ".png"
    elif ext.lower() != ".png":
        raise ValueError(f"save_png only writes PNG, got {path!r}")
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    opts = dict(dpi=dpi or 600, bbox_inches="tight", facecolor="white")
    opts.update(kw)
    fig.savefig(path, **opts)
    plt.close(fig)
    return path


def save_data(path, **arrays) -> str:
    """Save raw plot arrays to a ``.npz`` file for an independent replot."""
    path = os.fspath(path)
    root, ext = os.path.splitext(path)
    if ext.lower() != ".npz":
        path = root + ".npz"
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


__all__ = ["BASE_RC", "PRESETS", "COLORS", "apply", "tokens", "build_rc",
           "save_png", "save_data", "plt", "matplotlib"]
