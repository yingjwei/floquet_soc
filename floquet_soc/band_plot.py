# -*- coding: utf-8 -*-
"""Unified band-figure engine (v0.4.0).

Every plotting entry point (run, export, replot, CLI) calls
:func:`render` / :func:`render_many` with :class:`BandData` objects and one
:class:`PlotConfig`.  Figure styling lives in :mod:`floquet_soc.plotting` and
:mod:`floquet_soc.core.plot_config` only -- no module defines its own font,
line width, colour or canvas size.
"""
from __future__ import annotations

import os

import numpy as np

from . import plotting as P
from .core.band_data import BandData
from .core.plot_config import PlotConfig

#: Every figure is a single, independent axes (no panels, no (a)/(b) labels,
#: no numeric file prefixes).
PLOT_MODES = ("static", "effective", "overlay", "zoom",
              "field_compare", "gap_vs_field", "gap_map")

#: Canonical PNG file name for each mode.
MODE_FILENAMES = {
    "static": "bands_static.png",
    "effective": "bands_dressed.png",
    "overlay": "bands_comparison.png",
    "zoom": "bands_zoom.png",
    "field_compare": "bands_field_compare.png",
}

#: Superscript via mathtext: Arial has no U+207B glyph.
INV_ANG = r"Å$^{-1}$"


def mode_filename(mode: str) -> str:
    """Canonical PNG name for ``mode`` (single figure, no numbering)."""
    mode = (mode or "").lower()
    if mode not in PLOT_MODES:
        raise ValueError(f"unknown plot mode {mode!r}; known: {PLOT_MODES}")
    return MODE_FILENAMES.get(mode, f"{mode}.png")


def _gamma_label(label):
    txt = str(label)
    return (r"$\Gamma$" if txt.upper() in ("G", "GAMMA", "Γ") else txt)


def _style_axis(ax, data: BandData, pc: PlotConfig, *, show_legend=False,
                outside_legend=True, show_xlabel=False, tick_left=True):
    """Apply the shared publication style to one band axis.

    The k axis shows only high-symmetry point labels: no numeric k ticks and
    no axis title.  ``show_xlabel`` is kept for API compatibility but ignored.
    """
    pos = data.node_positions
    if data.labels and len(data.labels) == len(pos):
        ax.set_xticks(pos)
        ax.set_xticklabels([_gamma_label(l) for l in data.labels],
                           fontsize=pc.symsize)
        for p in pos:
            ax.axvline(p, color=pc.tokens()["kgrid_color"], ls="-",
                       lw=pc.tokens()["kgrid_lw"], zorder=0)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    else:
        ax.set_xticks([])
        ax.tick_params(axis="x", which="both", bottom=False, top=False,
                       labelbottom=False)
    ax.set_xlabel("")
    ax.set_xlim(data.x[0], data.x[-1])
    ax.grid(False)
    ax.tick_params(axis="both", direction="in", top=True, right=True,
                   labelsize=pc.ticksize, width=pc.framewidth)
    for spine in ax.spines.values():
        spine.set_linewidth(pc.framewidth)
        spine.set_color("black")
    if pc.ytick_step is not None:
        from matplotlib.ticker import MultipleLocator
        ax.yaxis.set_major_locator(MultipleLocator(float(pc.ytick_step)))
    if not tick_left:
        ax.tick_params(axis="y", labelleft=False)
    ref_label = {
        "fermi": "Energy − E$_F$ (eV)",
        "vbm": "Energy − E$_{\\rm VBM}$ (eV)",
        "custom": "Energy − E$_{\\rm ref}$ (eV)",
        "absolute": "Energy (eV)",
    }.get(data.energy_reference, "Energy (eV)")
    ax.set_ylabel(ref_label, fontsize=pc.fontsize)
    ax.axhline(0.0, color=pc.tokens()["ef_color"], ls="--", lw=0.8,
               alpha=0.9, zorder=1)
    if pc.window is not None:
        ax.set_ylim(*pc.window)
    if show_legend and pc.legend:
        if outside_legend:
            ax.legend(frameon=False, fontsize=pc.legend_size,
                      loc="lower center", bbox_to_anchor=(0.5, 1.01),
                      ncol=2, columnspacing=1.4, handlelength=2.2)
        else:
            ax.legend(frameon=True, facecolor="white", edgecolor="none",
                      framealpha=0.92, fontsize=pc.legend_size,
                      loc="upper right")


def _draw_bands(ax, data: BandData, pc: PlotConfig, *, color,
                lw=None, ls="-", alpha=1.0, label=None, zorder=2):
    """Draw every band column of ``data`` with the shared reference."""
    e = data.shifted()
    for ib in range(e.shape[1]):
        ax.plot(data.x, e[:, ib], color=color, lw=lw or pc.linewidth,
                ls=ls, alpha=alpha, zorder=zorder,
                label=label if (label and ib == 0) else None)


def _new_figure(pc: PlotConfig):
    """Single-axes figure sized by the shared ``PlotConfig`` tokens."""
    T = pc.tokens()
    with P.apply("band", **pc.rc_overrides()):
        return P.plt.subplots(figsize=(T["fig_w"], T["fig_h"]))


def _align_static_effective(static: BandData, effective: BandData,
                            energy_reference=None, e_ref=None,
                            fermi_ev=None, custom_ev=None, n_occ=None):
    """Put both datasets on one shared energy reference (never re-zero).

    VBM is defined by the highest occupied band ``n_occ`` (1-based), taken
    from the static dataset metadata or an explicit argument; band 1 is never
    used as a proxy for the valence-band maximum.
    """
    mode = energy_reference or static.energy_reference
    if e_ref is None:
        if mode == static.energy_reference:
            e_ref = static.e_ref
        else:
            from .core.band_data import resolve_energy_reference
            _, e_ref = resolve_energy_reference(
                mode, fermi_ev=fermi_ev, custom_ev=custom_ev, data=static,
                n_occ=n_occ)
    s = static.with_reference(mode, e_ref=e_ref, n_occ=n_occ)
    e = effective.with_reference(mode, e_ref=e_ref, n_occ=n_occ)
    return s, e


def render(static: BandData, effective: BandData | None = None, *,
           path: str, pc: PlotConfig | None = None,
           mode: str = "overlay", datasets: list[BandData] | None = None,
           x_curve=None, y_curve=None, z_curve=None, curves=None,
           xlabel="", ylabel="", energy_reference=None, e_ref=None,
           fermi_ev=None, custom_ev=None, title=None, n_occ=None) -> str:
    """Create one single-axes PNG figure in one of the supported modes."""
    pc = pc or PlotConfig.from_config()
    mode = (mode or pc.mode).lower()
    if mode not in PLOT_MODES:
        raise ValueError(f"unknown plot mode {mode!r}; known: {PLOT_MODES}")
    if (static is None and effective is None and not datasets
            and mode not in ("gap_vs_field", "gap_map")):
        raise ValueError("render needs at least one BandData")

    base = (static or effective or (datasets[0] if datasets else None))
    with P.apply("band", **pc.rc_overrides()):
        T = pc.tokens()

        if mode == "gap_vs_field":
            if curves is None and (x_curve is None or y_curve is None):
                raise ValueError("gap_vs_field needs x_curve/y_curve or curves")
            series = (list(curves) if curves is not None
                      else [(x_curve, y_curve, None)])
            palette = ["#C62828", "#0d3b9f", "#00897B", "#EF6C00", "#6A1B9A",
                       "#455A64"]
            fig, ax = P.plt.subplots(figsize=(T["fig_w"], T["fig_h"]))
            for i, (xs, ys, label) in enumerate(series):
                # A curve with a single field strength has no visible line
                # segment; draw a marker so the point is not invisible.
                single = len(xs) == 1
                ax.plot(xs, ys, color=palette[i % len(palette)],
                        lw=pc.linewidth, label=label,
                        marker="o" if single else None,
                        markersize=5.0 if single else None)
            ax.set_xlabel(xlabel or f"Field amplitude kA ({INV_ANG})",
                          fontsize=pc.fontsize)
            ax.set_ylabel(ylabel or "Band gap (eV)", fontsize=pc.fontsize)
            ax.grid(False)
            ax.tick_params(axis="both", direction="in", top=True, right=True,
                           labelsize=pc.ticksize, width=pc.framewidth)
            for sp in ax.spines.values():
                sp.set_linewidth(pc.framewidth)
            if pc.legend and any(lbl for _, _, lbl in series):
                handles, labels = ax.get_legend_handles_labels()
                ncols = min(len(series), 2)
                nrows = (len(series) + ncols - 1) // ncols
                fig.legend(handles, labels, frameon=False,
                           fontsize=pc.legend_size, loc="upper center",
                           bbox_to_anchor=(0.5, 0.99), ncol=ncols,
                           columnspacing=1.4)
                fig.subplots_adjust(left=0.14, right=0.96, bottom=0.16,
                                    top=0.82 if nrows == 1 else 0.74)
            else:
                fig.tight_layout()
            return P.save_png(fig, path, dpi=pc.dpi)

        if mode == "gap_map":
            if z_curve is None:
                raise ValueError("gap_map needs z_curve with shape (nhw, nkA)")
            Z = np.asarray(z_curve, float)
            hw_vals = (np.asarray(x_curve, float) if x_curve is not None
                       else np.arange(Z.shape[0]))
            ka_vals = (np.asarray(y_curve, float) if y_curve is not None
                       else np.arange(Z.shape[1]))
            fig, ax = P.plt.subplots(figsize=(T["fig_w"], T["fig_h"]))
            im = ax.pcolormesh(ka_vals, hw_vals, Z, shading="nearest",
                               cmap="viridis", edgecolors="white",
                               linewidth=0.7)
            dx = float(ka_vals[1] - ka_vals[0]) if len(ka_vals) > 1 else 1.0
            dy = float(hw_vals[1] - hw_vals[0]) if len(hw_vals) > 1 else 1.0
            ax.set_xticks(ka_vals)
            ax.set_yticks(hw_vals)
            ax.set_xlim(ka_vals[0] - dx / 2, ka_vals[-1] + dx / 2)
            ax.set_ylim(hw_vals[0] - dy / 2, hw_vals[-1] + dy / 2)
            ax.set_xlabel(xlabel or f"Field amplitude kA ({INV_ANG})",
                          fontsize=pc.fontsize)
            ax.set_ylabel(ylabel or "Photon energy ħω (eV)",
                          fontsize=pc.fontsize)
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label("Direct gap (eV)", fontsize=pc.legend_size)
            ax.grid(False)
            ax.tick_params(axis="both", direction="in", top=True, right=True,
                           labelsize=pc.ticksize, width=pc.framewidth)
            for sp in ax.spines.values():
                sp.set_linewidth(pc.framewidth)
            return P.save_png(fig, path, dpi=pc.dpi)

        fig, ax = P.plt.subplots(figsize=(T["fig_w"], T["fig_h"]))

        if mode == "static":
            d = base.with_reference(
                energy_reference or base.energy_reference,
                e_ref=e_ref, fermi_ev=fermi_ev, custom_ev=custom_ev,
                n_occ=n_occ)
            _draw_bands(ax, d, pc, color=pc.static_color)
            _style_axis(ax, d, pc)

        elif mode == "effective":
            d = (effective or base).with_reference(
                energy_reference or (effective or base).energy_reference,
                e_ref=e_ref, fermi_ev=fermi_ev, custom_ev=custom_ev,
                n_occ=n_occ)
            _draw_bands(ax, d, pc, color=pc.effective_color)
            _style_axis(ax, d, pc)

        elif mode in ("overlay", "zoom"):
            if static is None or effective is None:
                raise ValueError(f"{mode} needs both static and effective")
            s, e = _align_static_effective(
                static, effective, energy_reference, e_ref, fermi_ev,
                custom_ev, n_occ=n_occ)
            _draw_bands(ax, s, pc, color=pc.static_color, ls="--",
                        alpha=0.85, label="Static")
            _draw_bands(ax, e, pc, color=pc.effective_color,
                        label="Light-dressed")
            _style_axis(ax, s, pc, show_legend=True)
            if mode == "zoom" and pc.window is None:
                # Energies are already shifted by the shared e_ref (plotted
                # relative to 0), so the zoom window must be centred on the
                # shifted reference 0, never on the raw absolute e_ref.
                lo = min(float(np.min(s.shifted())), float(np.min(e.shifted())))
                hi = max(float(np.max(s.shifted())), float(np.max(e.shifted())))
                span = max(0.25, 0.25 * (hi - lo))
                lo_lim, hi_lim = max(lo, -span), min(hi, span)
                if lo_lim >= hi_lim:
                    # Data do not overlap the reference-centred zoom window:
                    # fall back to the symmetric window around the shifted
                    # reference (0), never an inverted axis.
                    lo_lim, hi_lim = -span, span
                ax.set_ylim(lo_lim, hi_lim)

        elif mode == "field_compare":
            items = datasets or [d for d in (static, effective) if d is not None]
            palette = ["#C62828", "#0d3b9f", "#00897B", "#EF6C00", "#6A1B9A",
                       "#455A64"]
            first = None
            for i, d in enumerate(items):
                d = d.with_reference(
                    energy_reference or d.energy_reference,
                    e_ref=e_ref, fermi_ev=fermi_ev, custom_ev=custom_ev,
                    n_occ=n_occ)
                if first is None:
                    first = d
                _draw_bands(ax, d, pc, color=palette[i % len(palette)],
                            label=(d.note or f"kA={d.metadata.get('kA', i)}"))
            _style_axis(ax, first, pc)
            if pc.legend:
                ax.legend(frameon=False, fontsize=pc.legend_size,
                          loc="lower center", bbox_to_anchor=(0.5, 1.01),
                          ncol=min(len(items), 3), columnspacing=1.4)

        if title or pc.title:
            ax.set_title(title or "", fontsize=pc.fontsize)
        if pc.legend and mode in ("overlay", "zoom", "field_compare"):
            rows = 1
            if mode == "field_compare":
                rows = (len(datasets or []) + 2) // 3
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88 if rows <= 1 else 0.80))
        else:
            fig.tight_layout()
        return P.save_png(fig, path, dpi=pc.dpi)


def render_many(static: BandData, effective: BandData | None,
                outdir: str, pc: PlotConfig | None = None, *,
                modes=("static", "effective", "overlay", "zoom"),
                energy_reference=None, e_ref=None, fermi_ev=None,
                custom_ev=None, prefix=None, n_occ=None) -> list[str]:
    """Write one independent PNG per requested mode into ``outdir``.

    Only the modes asked for are produced: a two-band model with no drive
    yields ``bands_static.png`` alone; a driven calculation yields
    ``bands_static.png``, ``bands_dressed.png``, ``bands_comparison.png`` and
    (optionally) ``bands_zoom.png``.  No composite or numbered figures.
    """
    pc = pc or PlotConfig.from_config()
    os.makedirs(outdir, exist_ok=True)
    made = []
    for mode in modes:
        if mode in ("effective", "overlay", "zoom") and effective is None:
            continue
        name = mode_filename(mode)
        if prefix and prefix != "bands":
            name = prefix + name[len("bands"):]
        made.append(render(
            static, effective, path=os.path.join(outdir, name),
            pc=pc, mode=mode, energy_reference=energy_reference,
            n_occ=n_occ,
            e_ref=e_ref, fermi_ev=fermi_ev, custom_ev=custom_ev))
    return made
