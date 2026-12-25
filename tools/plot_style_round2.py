# -*- coding: utf-8 -*-
"""Round-2 publication plotting presets (layered on the read-only baseline).

The baseline ``plot_style.py`` (user-level, never modified) fixes white
backgrounds, inward ticks, frame style and PNG-only output.  Round 2 restores
the older, denser publication look the user preferred and gives each figure
kind its own small overrides:

  * ``band``  : Sz-coloured or line bands, 600 dpi, Times New Roman, frame 1.15
  * ``scan``  : gap / Chern scans, larger markers, legend frame off
  * ``map``   : 2D colour maps, equal aspect, tight colour bars
  * ``slide`` : multi-panel comparison strips

Only PNG is written (``save_png`` enforces the extension).
"""
from __future__ import annotations

import os
import sys

BASELINE_DIR = ("C:/Users/15756/WorkBuddy/2026-12-14-00-35-54/plot_style")
if BASELINE_DIR not in sys.path:
    sys.path.insert(0, BASELINE_DIR)

import plot_style as _ps  # noqa: E402  (read-only baseline)

_PRESETS = {
    "band": dict(
        rc=dict(font_family="serif", font_serif=["Times New Roman"],
                mathtext="stix", font_size=10.0, axes_linewidth=1.15,
                tick_width=1.15, tick_size=4.5, tick_minor=2.5,
                legend_fs=9.0, label_fs=11.0, tick_fs=10.0),
        tok=dict(fig_w=4.35, fig_h=3.35, dpi=600, pad_inches=0.04)),
    "scan": dict(
        rc=dict(font_family="serif", font_serif=["Times New Roman"],
                mathtext="stix", font_size=10.0, axes_linewidth=1.15,
                tick_width=1.15, tick_size=4.5, tick_minor=2.5,
                legend_fs=9.5, label_fs=11.5, tick_fs=10.5),
        tok=dict(fig_w=4.6, fig_h=3.3, dpi=600, pad_inches=0.04)),
    "map": dict(
        rc=dict(font_family="serif", font_serif=["Times New Roman"],
                mathtext="stix", font_size=10.0, axes_linewidth=1.1,
                tick_width=1.1, tick_size=4.0, tick_minor=2.2,
                legend_fs=9.0, label_fs=11.0, tick_fs=9.5),
        tok=dict(fig_w=4.2, fig_h=3.5, dpi=600, pad_inches=0.04)),
    "strip": dict(
        rc=dict(font_family="serif", font_serif=["Times New Roman"],
                mathtext="stix", font_size=10.0, axes_linewidth=1.0,
                tick_width=1.0, tick_size=3.5, tick_minor=2.0,
                legend_fs=9.0, label_fs=11.5, tick_fs=10.0),
        tok=dict(fig_w=4.2, fig_h=3.3, dpi=400, pad_inches=0.03)),
    "compare": dict(
        rc=dict(font_family="sans-serif", font_sans=["Arial"],
                font_size=10.0, axes_linewidth=1.0),
        tok=dict(fig_w=4.2, fig_h=3.3, dpi=300, pad_inches=0.02)),
}

_SERIF = {
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
}
_COLORS = dict(red="#c40f0f", blue="#0d3b9f", orange="#e08a1e",
               gray="#707070", light="#bfbfbf", ef="#4d4d4d")


def apply(kind="band", **rc_over):
    """Apply the baseline plus this figure kind's rc overrides."""
    p = _PRESETS[kind]
    rc = dict(_SERIF if kind != "compare" else {})
    rc.update(
        {"font.size": p["rc"]["font_size"],
         "axes.linewidth": p["rc"]["axes_linewidth"],
         "xtick.direction": "in", "ytick.direction": "in",
         "xtick.top": True, "ytick.right": True,
         "xtick.major.width": p["rc"]["tick_width"],
         "ytick.major.width": p["rc"]["tick_width"],
         "xtick.major.size": p["rc"]["tick_size"],
         "ytick.major.size": p["rc"]["tick_size"],
         "xtick.minor.size": p["rc"]["tick_minor"],
         "ytick.minor.size": p["rc"]["tick_minor"],
         "xtick.minor.width": 0.9, "ytick.minor.width": 0.9,
         "figure.facecolor": "white", "axes.facecolor": "white",
         "savefig.facecolor": "white", "legend.frameon": False})
    rc.update(rc_over)
    return _ps.apply_style(overrides=rc)


def tok(kind="band", **over):
    p = _PRESETS[kind]
    t = dict(_ps.tokens(**p["tok"]))
    t.update(_COLORS)
    t.update(over)
    return t


def save(fig, path, dpi=None, **kw):
    return _ps.save_png(fig, path, dpi=dpi, **kw)


plt = _ps.plt
