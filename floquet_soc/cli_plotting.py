# -*- coding: utf-8 -*-
"""Plotting helpers for the legacy CLI commands.

Every helper writes **one independent PNG per physical quantity** in the
shared publication style (see :mod:`floquet_soc.plotting` and
:class:`floquet_soc.core.plot_config.PlotConfig`): 3.5 x 3.5 inch, 600 dpi,
Arial, inward ticks, white background.  There are no multi-panel figures, no
(a)/(b) labels and no numbered file names; a command that reports two
quantities writes two files with descriptive suffixes.
"""
from __future__ import annotations

import os

import numpy as np

from . import plot_style as ps
from .observables.spin_plot import plot_spin_texture_2d
from .workflows.scan import observable_map


def _split(path, suffix):
    root, ext = os.path.splitext(path)
    return root + suffix + (ext or ".png")


def _single_axes():
    import matplotlib.pyplot as plt
    return plt.subplots(figsize=ps.FIG_SINGLE)


def _finish_axes(ax, xlabel="", ylabel=""):
    ax.grid(False)
    ax.tick_params(axis="both", direction="in", top=True, right=True,
                   labelsize=ps.FONTS["tick"], width=1.2)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=ps.FONTS["label"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=ps.FONTS["label"])


# ------------------------------------------------------------------ bands
def plot_bands(kpts, e, labels, path, window=None, lattice=None,
               e_zero=0.0, ylabel="Energy (eV)", ne=None):
    """Static band structure (single panel, one PNG)."""
    import matplotlib.pyplot as plt
    kd = ps.kpath_distance(kpts, lattice)
    lo, hi = (window if window else (e.min(), e.max()))
    ylo, yhi = lo - e_zero, hi - e_zero
    pad = 0.25 * (yhi - ylo)
    with ps.apply_style():
        fig, ax = _single_axes()
        for ib in range(e.shape[1]):
            band = e[:, ib] - e_zero
            if not ((band >= ylo - pad) & (band <= yhi + pad)).any():
                continue
            ax.plot(kd, band, color=ps.COLOR_SINGLE, lw=1.1)
        ps.add_reference_line(ax, 0.0)
        if labels:
            ps.add_sym_labels(ax, kd, labels)
        else:
            ax.set_xlim(kd[0], kd[-1])
            ax.set_xticks([])
            ax.tick_params(axis="x", which="both", bottom=False, top=False)
        ax.set_ylim(ylo, yhi)
        _finish_axes(ax, "", ylabel)
        fig.tight_layout()
        ps.save_figure(fig, path)
    print(f"figure: {path}")


# ------------------------------------------------------------------ spin texture
def plot_spin_texture(kpts, spins, path, title="", iband=0, lattice=None,
                      kplane=None):
    plot_spin_texture_2d(kpts, np.asarray(spins)[:, iband, :], path,
                         title=title, lattice=lattice, kplane=kplane,
                         figsize=ps.FIG_SINGLE)
    print(f"figure: {path}")


# ------------------------------------------------------------------ spectrum
def plot_spectrum(kpts, E_grid, spec, labels, ref, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ps.enforce_style()
    fig, ax = _single_axes()
    im = ax.imshow(spec.T, origin="lower", aspect="auto",
                   extent=[-0.5, len(kpts) - 0.5,
                           E_grid[0] - ref, E_grid[-1] - ref],
                   cmap="inferno", vmin=0,
                   vmax=np.percentile(spec, 99.5),
                   interpolation="nearest")
    if labels:
        nseg = (len(kpts) - 1) // (len(labels) - 1)
        ax.set_xticks([i * nseg for i in range(len(labels))])
        ax.set_xticklabels(labels)
    _finish_axes(ax, "k index",
                 r"$E - E_{\rm ref}$ (eV)")
    ps.add_colorbar(fig, im, ax, label="A(k,E) [1/eV]")
    fig.tight_layout()
    ps.save_figure(fig, path)
    print(f"  figure: {path}")


# ------------------------------------------------------------------ spin floquet
def plot_spin_floquet(kpts, Sb, stat, path, iband=0,
                      lattice=None, kplane=None):
    """Three independent spin-texture PNGs: static, Floquet, difference."""
    d = np.linalg.norm(Sb[:, iband, :] - stat[:, iband, :], axis=1)
    for suffix, spins, kw in (
        ("_static", stat[:, iband, :],
         dict(colorbar_label=r"$S_z$")),
        ("_floquet", Sb[:, iband, :],
         dict(colorbar_label=r"$S_z$")),
        ("_delta", np.stack([np.zeros_like(d), np.zeros_like(d), d], axis=1),
         dict(vmin=0.0, vmax=max(float(d.max()), 1e-6),
              colorbar_label=r"$|\bar S - S_{\rm static}|$")),
    ):
        out = _split(path, suffix)
        plot_spin_texture_2d(kpts, spins, out, lattice=lattice,
                             kplane=kplane, figsize=ps.FIG_SINGLE, **kw)
        print(f"  figure: {out}")


# ------------------------------------------------------------------ soc spin pairs
def plot_spin_pairs(kpts, rows, labels, path, lattice=None):
    """Spin splitting of the gap-edge pairs (single PNG)."""
    import matplotlib.pyplot as plt
    kd = ps.kpath_distance(kpts, lattice)
    F = ps.FONTS
    with ps.apply_style():
        fig, ax = _single_axes()
        for n, r in enumerate(rows):
            lab = (f"{r['i']}-{r['j']}  (max {r['max'] * 1000:.1f}, "
                   f"med {r['median'] * 1000:.2f})")
            ax.plot(kd, r["gap"] * 1000.0, "-o", ms=2.5, lw=1.1, alpha=0.9,
                    color=ps.PALETTE[n % len(ps.PALETTE)], label=lab)
        ps.add_reference_line(ax, 0.0)
        if labels:
            ps.add_sym_labels(ax, kd, labels)
        else:
            ax.set_xlim(kd[0], kd[-1])
        ax.legend(frameon=False, loc="best", fontsize=F["legend"])
        _finish_axes(ax, "k-path (1/$\\AA$)", "edge-pair splitting (meV)")
        fig.tight_layout()
        ps.save_figure(fig, path)
    print(f"  figure: {path}")


# ------------------------------------------------------------------ soc
def plot_soc(kpts, E, labels, window, path, lattice=None,
             edge_pairs=(), edge_rows=()):
    """Gap-edge SOC figures: one PNG for the bands, one for the splittings."""
    import matplotlib.pyplot as plt
    kd = ps.kpath_distance(kpts, lattice)
    colors = [ps.COLOR_REF, ps.COLOR_CMP]
    pair_names = ["valence pair", "conduction pair"]
    F = ps.FONTS
    vbm = (float(E[:, edge_pairs[0][1]].max()) if edge_pairs else 0.0)
    ylo = window[0] - vbm
    yhi = window[1] - vbm
    if edge_pairs:
        idx = [ib for p in edge_pairs for ib in p]
        vals = E[:, idx] - vbm
        ylo = min(ylo, float(vals.min()))
        yhi = max(yhi, float(vals.max()))
    pad = 0.05 * max(yhi - ylo, 1e-6)
    ylo, yhi = ylo - pad, yhi + pad
    with ps.apply_style():
        fig, ax = _single_axes()
        for ib in range(E.shape[1]):
            band = E[:, ib] - vbm
            if not ((band >= ylo) & (band <= yhi)).any():
                continue
            ax.plot(kd, band, color=ps.COLOR_SINGLE, lw=1.1, alpha=0.45)
        for n, (i, j) in enumerate(edge_pairs):
            color = colors[n % len(colors)]
            for ib in (i, j):
                ax.plot(kd, E[:, ib] - vbm, color=color, lw=1.1,
                        label=(pair_names[n] if ib == i and n < len(pair_names)
                               else None))
        ax.set_ylim(ylo, yhi)
        if edge_pairs:
            ax.legend(fontsize=F["legend"], frameon=False, loc="best")
        if labels:
            ps.add_sym_labels(ax, kd, labels)
        else:
            ax.set_xlim(kd[0], kd[-1])
        _finish_axes(ax, "k-path (1/$\\AA$)",
                     "Energy $-$ $E_{\\rm VBM}$ (eV)")
        fig.tight_layout()
        out_bands = _split(path, "_bands")
        ps.save_figure(fig, out_bands)
        print(f"  figure: {out_bands}")

        fig, ax = _single_axes()
        for n, r in enumerate(edge_rows):
            lab = (f"{r['i']}-{r['j']}  (max {r['max'] * 1000:.1f}, "
                   f"med {r['median'] * 1000:.2f})")
            ax.plot(kd, r["gap"] * 1000.0, "-", lw=1.1,
                    color=colors[n % len(colors)], label=lab)
        ps.add_reference_line(ax, 0.0)
        if edge_rows:
            ax.legend(fontsize=F["legend"], frameon=False, loc="best")
        if labels:
            ps.add_sym_labels(ax, kd, labels)
        else:
            ax.set_xlim(kd[0], kd[-1])
        _finish_axes(ax, "k-path (1/$\\AA$)", "$\\Delta E$ (meV)")
        fig.tight_layout()
        out_split = _split(path, "_splitting")
        ps.save_figure(fig, out_split)
        print(f"  figure: {out_split}")


# ---------------------------------------------------------------- rashba fit
def ps_model(popt, k):
    """Local helper: E(k)=a k^2 + E0 + alpha|k| for plotting."""
    a, e0, alpha = popt
    k = np.asarray(k, float)
    return a * k * k + e0 + alpha * np.abs(k)


def plot_rashba_fit(results, anchor_label, dir_label, path):
    """Rashba fits: one independent PNG per band pair (no stacked panels)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter

    F = ps.FONTS
    suffixes = {0: "_cbm", 1: "_vbm"} if len(results) == 2 else {0: ""}
    with ps.apply_style():
        for idx, r in enumerate(results):
            k = np.asarray(r["k"], float)
            kmax = (float(r["kmax"]) if r.get("kmax")
                    else float(np.max(np.abs(k))))
            pos = k >= 0
            kpos = k[pos]
            k_new = np.linspace(0.0, kmax, 25)
            fig, ax = _single_axes()
            for branch in ("lower", "upper"):
                e = np.asarray(r[branch], float)[pos]
                e_new = np.interp(k_new, kpos, e)
                ax.scatter(k_new, e_new, s=28.0, facecolors="none",
                           edgecolors="#C62828", linewidth=1.2, zorder=3)
                m = k_new > 1e-9
                ax.scatter(-k_new[m], e_new[m], s=28.0, facecolors="none",
                           edgecolors="#C62828", linewidth=1.2, zorder=3)
            if r["status"] in ("LINEAR", "FALLBACK"):
                kd = np.linspace(-kmax, kmax, 400)
                for key in ("popt_lower", "popt_upper"):
                    ax.plot(kd, ps_model(r[key], kd), color="#0d3b9f",
                            lw=1.1, zorder=2)
            ax.axvline(0.0, color="black", ls="--", lw=0.6, alpha=0.5)
            xlim_half = kmax / 0.75
            ax.set_xlim(-xlim_half, xlim_half)
            ax.set_xticks([-xlim_half, 0.0, xlim_half])
            ax.set_xticklabels(["-" + dir_label, anchor_label, dir_label])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
            e_win = np.concatenate(
                [np.asarray(r[b], float)[np.abs(k) <= kmax]
                 for b in ("lower", "upper")])
            lo, hi = float(e_win.min()), float(e_win.max())
            span = hi - lo if hi > lo else 1.0
            margin = 0.15 * span
            ax.set_ylim(lo - margin, hi + margin)
            h_data = Line2D([], [], marker="o", markerfacecolor="none",
                            markeredgecolor="#C62828", markeredgewidth=1.2,
                            color="none", label="DFT")
            h_fit = Line2D([], [], color="#0d3b9f", lw=1.1,
                           label="k\u00b7p model")
            handles = [h_data, h_fit] if r["status"] == "LINEAR" else [h_data]
            ax.legend(handles=handles, loc="best", frameon=False,
                      fontsize=F["legend"])
            if r["status"] in ("LINEAR", "FALLBACK"):
                ax.text(0.03, 0.03,
                        f"$\\alpha_R$ = {r['alpha_r'] * 1000:.1f} meV\u00b7\u00c5",
                        ha="left", va="bottom", transform=ax.transAxes,
                        fontsize=F["legend"])
            _finish_axes(ax, f"k along {dir_label}", "Energy (eV)")
            fig.tight_layout()
            out = _split(path, suffixes.get(idx, ""))
            ps.save_figure(fig, out)
            print(f"  figure: {out}")


# ------------------------------------------------------------------ scan
def _plot_scan_quantity(rows, path, quantity, label, hws, gammas, is_grid):
    import matplotlib.pyplot as plt
    fig, ax = _single_axes()
    if is_grid:
        _, _, Z = observable_map(rows, quantity, ik=0)
        pcm = ax.pcolormesh(hws, gammas, Z, cmap="viridis", shading="auto")
        ps.add_colorbar(fig, pcm, ax, label=label)
        _finish_axes(ax, r"$\hbar\omega$ (eV)", r"$\gamma = A_0 a_{ref}$")
    else:
        plot_scan_1d(ax, rows, quantity, label, hws, gammas)
    fig.tight_layout()
    ps.save_figure(fig, path)
    print(f"  figure: {path}")


def plot_scan(rows, path):
    """One PNG per scanned quantity (no side-by-side panels)."""
    ps.enforce_style()
    hws = np.array(sorted({r["hw"] for r in rows}), float)
    gammas = np.array(sorted({r["gamma"] for r in rows}), float)
    is_grid = len(hws) >= 2 and len(gammas) >= 2
    _plot_scan_quantity(rows, _split(path, "_mean_pol"), "mean_pol",
                        r"mean $|\bar S|$", hws, gammas, is_grid)
    _plot_scan_quantity(rows, _split(path, "_wsum_err"), "wsum_err",
                        r"max $|\sum_m w - 1|$", hws, gammas, is_grid)


def plot_scan_1d(ax, rows, quantity, label, hws, gammas):
    """Marker plot for scans that vary one parameter (or none)."""
    rows = [r for r in rows if r.get("ik", 0) == 0]
    if len(hws) >= 2:
        x = np.array([r["hw"] for r in rows], float)
        xlabel = r"$\hbar\omega$ (eV)"
    elif len(gammas) >= 2:
        x = np.array([r["gamma"] for r in rows], float)
        xlabel = r"$\gamma = A_0 a_{ref}$"
    else:
        x = np.zeros(len(rows))
        xlabel = "scan point"
    y = np.array([r[quantity] for r in rows], float)
    ok = np.isfinite(y)
    ax.plot(x[ok], y[ok], "o-", color=ps.COLOR_REF, lw=1.1, ms=4)
    _finish_axes(ax, xlabel, label)


# ------------------------------------------------------------------ converge
def plot_converge(res, path):
    """One PNG for the n_step convergence and one for m_sp."""
    import matplotlib.pyplot as plt
    ps.enforce_style()
    for suffix, key, xlabel in (("_n_step", "n_step_rows", "n_step"),
                                ("_m_sp", "m_sp_rows", "m_sp")):
        rows = res[key]
        fig, ax = _single_axes()
        ax.loglog([r[xlabel] for r in rows],
                  [max(r["dev_ebar"], 1e-18) for r in rows],
                  "o-", lw=1.1, ms=4, label=r"$\Delta\bar E$ (eV)")
        ax.loglog([r[xlabel] for r in rows],
                  [max(r["dev_spin"], 1e-18) for r in rows],
                  "s-", lw=1.1, ms=4, label=r"$\Delta\bar S$")
        ax.legend(fontsize=ps.FONTS["legend"], frameon=False)
        _finish_axes(ax, xlabel, "")
        fig.tight_layout()
        out = _split(path, suffix)
        ps.save_figure(fig, out)
        print(f"  figure: {out}")
