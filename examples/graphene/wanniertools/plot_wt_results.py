#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Regenerate the three WannierTools verification figures.

The script only reads the raw WannierTools outputs kept in this directory
(``bulkek.dat``, ``slabek.dat``, ``berry_curvature.npz``) and the Floquet-SOC
band file ``../results/bands_effective.dat``.  It uses the same single-figure
publication style as the main package (``floquet_soc.plot_style`` /
``PlotConfig``), writes PNG only, and produces one independent figure per run:

    bands.png            bulk bands: Floquet-SOC vs WannierTools
    berry_curvature.png  Berry curvature around K (WannierTools)
    edge_states.png      slab edge states of the 200-cell slab (WannierTools)

Usage (from this directory)::

    python plot_wt_results.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if os.path.isdir(os.path.join(REPO, "floquet_soc")) and REPO not in sys.path:
    sys.path.insert(0, REPO)

import matplotlib                                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                        # noqa: E402
from matplotlib.ticker import MultipleLocator          # noqa: E402

from floquet_soc import plotting as P                  # noqa: E402
from floquet_soc.core.plot_config import PlotConfig    # noqa: E402

PC = PlotConfig()
RES = os.path.abspath(os.path.join(HERE, "..", "results"))


def _read_bulkek(path):
    """Read WT bulkek.dat (band-major blocks, two columns klen, E)."""
    blocks, cur = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                if cur:
                    blocks.append(np.asarray(cur))
                    cur = []
                continue
            if s.startswith("#"):
                continue
            p = s.split()
            cur.append((float(p[0]), float(p[1])))
    if cur:
        blocks.append(np.asarray(cur))
    return blocks


def _finish(ax, xlabel, ylabel):
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=PC.fontsize)
    else:
        ax.set_xlabel("")
    ax.set_ylabel(ylabel, fontsize=PC.fontsize)
    ax.tick_params(axis="both", which="major", direction="in", top=True,
                   right=True, labelsize=PC.ticksize, width=PC.framewidth)
    for sp in ax.spines.values():
        sp.set_linewidth(PC.framewidth)
        sp.set_color("black")
    ax.grid(False)


def plot_bands():
    """Floquet-SOC light-dressed bands vs WannierTools bulk bands."""
    fl = np.loadtxt(os.path.join(RES, "bands_effective.dat"))
    x, kf, eps = fl[:, 1], fl[:, 2:4], fl[:, 5:7]
    i_k = int(np.argmin((kf[:, 0] - 1.0 / 3.0) ** 2
                        + (kf[:, 1] + 1.0 / 3.0) ** 2))
    nodes = [0, i_k, len(x) - 1]
    labels = ["A", "K", "B"]
    wt = _read_bulkek(os.path.join(HERE, "bulkek.dat"))

    fig, ax = plt.subplots(figsize=(PC.width, PC.height))
    ax.plot(x, eps[:, 0], color=PC.effective_color, lw=PC.linewidth,
            label="Floquet-SOC", zorder=2)
    ax.plot(x, eps[:, 1], color=PC.effective_color, lw=PC.linewidth,
            label="_nolegend_", zorder=2)
    for ib, blk in enumerate(wt):
        ax.plot(blk[::8, 0], blk[::8, 1], ls="none", marker="o", ms=3.2,
                mfc="none", mec="black", mew=0.8, zorder=3,
                label="WannierTools" if ib == 0 else "_nolegend_")
    pos = x[nodes]
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, fontsize=PC.symsize)
    for p in pos:
        ax.axvline(p, color=PC.tokens()["kgrid_color"], ls="-", lw=0.6,
                   zorder=0)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-0.6, 0.6)
    ax.yaxis.set_major_locator(MultipleLocator(0.25))
    ax.axhline(0.0, color=PC.tokens()["ef_color"], ls="--", lw=0.8, zorder=1)
    _finish(ax, "", r"Energy − $E_F$ (eV)")
    ax.legend(frameon=False, fontsize=PC.legend_size, loc="lower center",
              bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=1.4,
              handlelength=2.2)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    return P.save_png(fig, os.path.join(HERE, "bands.png"), dpi=PC.dpi)


def plot_berry_curvature():
    """Berry curvature of the occupied band on the K-patch."""
    dat = np.load(os.path.join(HERE, "berry_curvature.npz"))
    kx = dat["kx_patch"]
    ky = dat["ky_patch"]
    oz = dat["omega_z_patch"]

    fig, ax = plt.subplots(figsize=(PC.width, PC.height))
    im = ax.pcolormesh(kx, ky, oz, shading="auto", cmap="viridis",
                       rasterized=True)
    ax.set_xlim(float(kx.min()), float(kx.max()))
    ax.set_ylim(float(ky.min()), float(ky.max()))
    # Equal-scale reciprocal-space axes (kx and ky are both in 1/Angstrom):
    # both axes share one length scale.  The colour bar is attached to the
    # actual axes box so it matches the aspect-constrained plot height.
    ax.set_aspect("equal", adjustable="box")
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.06)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r"$\Omega_z$ (Å$^2$)", fontsize=PC.ticksize)
    cbar.ax.tick_params(labelsize=PC.ticksize)
    cbar.outline.set_linewidth(PC.framewidth)
    _finish(ax, r"$k_x$ (Å$^{-1}$)", r"$k_y$ (Å$^{-1}$)")
    fig.tight_layout()
    return P.save_png(fig, os.path.join(HERE, "berry_curvature.png"),
                      dpi=PC.dpi)


def plot_edge_states():
    """Slab bands (200 cells) around the bulk gap.

    States with zero surface weight are drawn as thin black bulk bands.
    Surface-localized states are coloured separately by their bottom-surface
    (BS) vs top-surface (TS) weight columns of ``slabek.dat``.
    """
    raw = np.loadtxt(os.path.join(HERE, "slabek.dat"), comments="#")
    n_k = int(np.unique(raw[:, 0]).size)
    arr = raw.reshape(-1, n_k, 4)
    k = arr[0, :, 0]
    e = arr[:, :, 1]
    w_bs = arr[:, :, 2]
    w_ts = arr[:, :, 3]

    fig, ax = plt.subplots(figsize=(PC.width, PC.height))
    c_bs, c_ts = "#C62828", "#0d3b9f"
    labelled = set()
    for b in range(e.shape[0]):
        bs, ts = w_bs[b], w_ts[b]
        if float(np.max(bs + ts)) < 0.05:
            ax.plot(k, e[b], color="black", lw=0.55, alpha=0.85, zorder=1)
            continue
        # Colour each surface branch by its dominant BS/TS weight.
        for idx, (weight, color, name) in enumerate((
                (bs, c_bs, "bottom surface (BS)"),
                (ts, c_ts, "top surface (TS)"))):
            mask = weight >= 0.5
            if not np.any(mask):
                continue
            label = name if name not in labelled else "_nolegend_"
            ax.plot(k[mask], e[b][mask], ls="none", marker="o", ms=1.6,
                    mew=0.0, color=color, zorder=3, label=label)
            labelled.add(name)
    ax.axhline(0.0, color=PC.tokens()["ef_color"], ls="--", lw=0.8, zorder=2)
    ax.set_xlim(float(k[0]), float(k[-1]))
    ax.set_ylim(-0.05, 0.05)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    _finish(ax, r"k (Å$^{-1}$)", r"Energy − $E_F$ (eV)")
    if labelled:
        ax.legend(frameon=False, fontsize=PC.legend_size, loc="lower center",
                  bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=1.2,
                  handletextpad=0.3)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    else:
        fig.tight_layout()
    return P.save_png(fig, os.path.join(HERE, "edge_states.png"), dpi=PC.dpi)


def main():
    with P.apply("band", **PC.rc_overrides()):
        for path in (plot_bands(), plot_berry_curvature(),
                     plot_edge_states()):
            print(f"figure: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
