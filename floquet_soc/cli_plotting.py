# -*- coding: utf-8 -*-
"""Plotting helpers for the CLI commands.

Extracted from ``cli.py`` so the command layer stays focused on argument
parsing, model/drive construction and I/O.  Every function here takes plain
data (arrays, config dicts, output paths) and writes a figure; none of them
touch the CLI parser or the Wannier/Floquet models directly.

matplotlib is imported inside each function so that importing this module
(and the CLI) does not require a display backend -- ``Agg`` is forced where
the backend matters.
"""
from __future__ import annotations

import numpy as np

from . import plot_style as ps
from .observables.spin_plot import (plot_spin_texture_2d,
                                    plot_spin_texture_panels)
from .workflows.scan import observable_map


# ------------------------------------------------------------------ bands
def plot_bands(kpts, e, labels, path, window=None, lattice=None,
               e_zero=0.0, ylabel="Energy (eV)", ne=None):
    """Static band structure in the phonkit PRL style (v0.1.2-rc1+).

    Bands are drawn as continuous lines over the full k path (no NaN masking
    inside the path, which used to make the curves look broken); the visible
    energy window only sets the y limits.
    """
    import matplotlib.pyplot as plt
    kd = ps.kpath_distance(kpts, lattice)
    lo, hi = (window if window else (e.min(), e.max()))
    ylo, yhi = lo - e_zero, hi - e_zero
    pad = 0.25 * (yhi - ylo)
    with ps.apply_style():
        fig, ax = plt.subplots(figsize=ps.FIG_SINGLE, constrained_layout=True)
        for ib in range(e.shape[1]):
            band = e[:, ib] - e_zero
            if not ((band >= ylo - pad) & (band <= yhi + pad)).any():
                continue
            ax.plot(kd, band, color=ps.COLOR_SINGLE, lw=0.6, alpha=0.75)
        if ne:
            pair_lo = [int(ne) - 2, int(ne) - 1]
            pair_hi = [int(ne), int(ne) + 1]
            for ib in pair_lo:
                if 0 <= ib < e.shape[1]:
                    ax.plot(kd, e[:, ib] - e_zero, color="#0072B2", lw=1.4,
                            label="valence pair" if ib == pair_lo[0] else None)
            for ib in pair_hi:
                if 0 <= ib < e.shape[1]:
                    ax.plot(kd, e[:, ib] - e_zero, color="#D55E00", lw=1.4,
                            label="conduction pair" if ib == pair_hi[0] else None)
        ps.add_reference_line(ax, 0.0)
        if labels:
            ps.add_sym_labels(ax, kd, labels)
        else:
            ax.set_xlim(kd[0], kd[-1])
            ax.set_xlabel("k distance (1/$\\AA$)")
        ax.set_ylabel(ylabel, fontsize=ps.FONTS["label"])
        ax.set_ylim(ylo, yhi)
        if ne:
            ax.legend(frameon=False, fontsize=ps.FONTS["legend"],
                      loc="best")
        ps.save_figure(fig, path)
    print(f"figure: {path}")


# ------------------------------------------------------------------ spin texture
def plot_spin_texture(kpts, spins, path, title="", iband=0, lattice=None,
                      kplane=None):
    plot_spin_texture_2d(kpts, np.asarray(spins)[:, iband, :], path,
                         title=title, lattice=lattice, kplane=kplane)
    print(f"figure: {path}")


# ------------------------------------------------------------------ spectrum
def plot_spectrum(kpts, E_grid, spec, labels, ref, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ps.enforce_style()
    fig, ax = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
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
    else:
        ax.set_xlabel("k index", fontsize=ps.FONTS["label"])
    ax.set_ylabel(r"$E - E_{\rm ref}$ (eV)", fontsize=ps.FONTS["label"])
    ps.add_colorbar(fig, im, ax, label="A(k,E) [1/eV]")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  figure: {path}")


# ------------------------------------------------------------------ spin floquet
def plot_spin_floquet(kpts, Sb, stat, path, iband=0,
                      lattice=None, kplane=None):
    panels = [
        dict(kpts=kpts, spins=stat[:, iband, :], lattice=lattice,
             kplane=kplane,
             label=f"(a) static spin texture (band {iband})",
             colorbar_label=r"$S_z$"),
        dict(kpts=kpts, spins=Sb[:, iband, :], lattice=lattice,
             kplane=kplane,
             label=f"(b) Floquet periodic-average spin (band {iband})",
             colorbar_label=r"$S_z$"),
    ]
    d = np.linalg.norm(Sb[:, iband, :] - stat[:, iband, :], axis=1)
    panels.append(dict(kpts=kpts,
                       spins=np.stack([np.zeros_like(d), np.zeros_like(d), d],
                                      axis=1),
                       lattice=lattice, kplane=kplane, cmap="bwr",
                       vmin=0.0,
                       vmax=max(float(d.max()), 1e-6),
                       label="(c) drive-induced |S_bar - S_static|",
                       colorbar_label=r"$|\Delta S|$"))
    plot_spin_texture_panels(panels, path)
    print(f"  figure: {path}")


# ------------------------------------------------------------------ soc spin pairs
def plot_spin_pairs(kpts, rows, labels, path, lattice=None):
    """Spin splitting of the two gap-edge pairs (VBM-1/VBM, CBM/CBM+1)."""
    import matplotlib.pyplot as plt
    kd = ps.kpath_distance(kpts, lattice)
    F = ps.FONTS
    with ps.apply_style():
        fig, ax = plt.subplots(figsize=(10.0 / 2.54, 5.8 / 2.54),
                               constrained_layout=True)
        for n, r in enumerate(rows):
            lab = (f"{r['i']}-{r['j']}  (max {r['max'] * 1000:.1f}, "
                   f"med {r['median'] * 1000:.2f})")
            ax.plot(kd, r["gap"] * 1000.0, "-o", ms=2.5, lw=0.7, alpha=0.9,
                    color=ps.PALETTE[n % len(ps.PALETTE)], label=lab)
        ps.add_reference_line(ax, 0.0)
        ax.set_ylabel("edge-pair splitting (meV)", fontsize=F["label"])
        if labels:
            ps.add_sym_labels(ax, kd, labels)
        else:
            ax.set_xlim(kd[0], kd[-1])
            ax.set_xlabel("k distance (1/$\\AA$)", fontsize=F["label"])
        ax.legend(frameon=True, edgecolor="black", loc="upper left",
                  fontsize=F["legend"])
        ps.save_figure(fig, path)
    print(f"  figure: {path}")


# ------------------------------------------------------------------ soc
def plot_soc(kpts, E, labels, window, path, lattice=None,
             edge_pairs=(), edge_rows=()):
    """Gap-edge SOC figures in the phonkit PRL style.

    Only the two gap-edge pairs are shown.  Bands are drawn as CONTINUOUS
    lines over the whole k path: the visible energy window only sets the y
    limits (no NaN masking, which used to make the curves look broken).
    """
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
        fig, axes = plt.subplots(1, 2, figsize=ps.FIG_2PANEL,
                                 constrained_layout=True)
        ax = axes[0]
        for ib in range(E.shape[1]):
            band = E[:, ib] - vbm            # full continuous curve
            if not ((band >= ylo) & (band <= yhi)).any():
                continue
            ax.plot(kd, band, color=ps.COLOR_SINGLE, lw=0.5, alpha=0.45)
        for n, (i, j) in enumerate(edge_pairs):
            color = colors[n % len(colors)]
            for ib in (i, j):
                ax.plot(kd, E[:, ib] - vbm, color=color, lw=0.9,
                        label=(pair_names[n] if ib == i and n < len(pair_names)
                               else None))
        if len(edge_pairs) >= 2:
            gap_curve = (E[:, edge_pairs[1][0]] - E[:, edge_pairs[0][1]])
            ax.annotate(f"min direct gap {gap_curve.min():.3f} eV",
                        xy=(0.03, 0.52), xycoords="axes fraction",
                        fontsize=F["legend"])
        ax.set_ylim(ylo, yhi)
        ax.set_ylabel("Energy $-$ $E_{\\rm VBM}$ (eV)", fontsize=F["label"])
        if edge_pairs:
            ax.legend(fontsize=F["legend"], frameon=True, edgecolor="black",
                      loc="lower right")
        ax = axes[1]
        for n, r in enumerate(edge_rows):
            lab = (f"{r['i']}-{r['j']}  (max {r['max'] * 1000:.1f}, "
                   f"med {r['median'] * 1000:.2f})")
            ax.plot(kd, r["gap"] * 1000.0, "-", lw=0.8,
                    color=colors[n % len(colors)], label=lab)
        ps.add_reference_line(ax, 0.0)
        ax.set_ylabel("$\\Delta E$ (meV)", fontsize=F["label"])
        if edge_rows:
            ax.legend(fontsize=F["legend"], frameon=True, edgecolor="black",
                      loc="upper left")
        for ax in axes:
            if labels:
                ps.add_sym_labels(ax, kd, labels)
            else:
                ax.set_xlim(kd[0], kd[-1])
        ps.save_figure(fig, path)
    print(f"  figure: {path}")


# ---------------------------------------------------------------- rashba fit
def ps_model(popt, k):
    """Local helper: E(k)=a k^2 + E0 + alpha|k| for plotting."""
    a, e0, alpha = popt
    k = np.asarray(k, float)
    return a * k * k + e0 + alpha * np.abs(k)


def plot_rashba_fit(results, anchor_label, dir_label, path):
    """Rashba fit figure following the user's rashba_refined_fitting.py style.

    * two stacked panels: CBM pair on top, VBM pair at the bottom (when both);
    * data: hollow red circles, N_BRANCH points per branch, mirrored to -k;
    * k.p model: pure blue lines; alpha_R annotation inside the parabola opening;
    * symmetric -k..+k x axis with anchor/direction labels, y in eV (%.3f);
    * direction arrows below the axis; saved at 300 dpi like the original.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter

    COLOR_DATA, COLOR_FIT, EDGE = "none", "#0000FF", "#CC0000"
    N_BRANCH, S_POINT = 25, 28.0

    order = list(range(len(results)))
    openings = ["up"] * len(results)
    if len(results) == 2:            # results = [valence, conduction] -> CBM top
        order = [1, 0]
        openings = ["up", "down"]
    with plt.rc_context(ps.STYLE):
        fig, axes = plt.subplots(len(order), 1,
                                 figsize=(10.5 / 2.54, 10.0 / 2.54),
                                 constrained_layout=True, squeeze=False)
        axes = axes[:, 0]
        for ax, idx, opening in zip(axes, order, openings):
            r = results[idx]
            k = np.asarray(r["k"], float)
            kmax = (float(r["kmax"]) if r.get("kmax")
                    else float(np.max(np.abs(k))))
            pos = k >= 0
            kpos = k[pos]
            k_new = np.linspace(0.0, kmax, N_BRANCH)
            for branch in ("lower", "upper"):
                e = np.asarray(r[branch], float)[pos]
                e_new = np.interp(k_new, kpos, e)
                ax.scatter(k_new, e_new, s=S_POINT, facecolors=COLOR_DATA,
                           edgecolors=EDGE, linewidth=1.2, zorder=3)
                m = k_new > 1e-9
                ax.scatter(-k_new[m], e_new[m], s=S_POINT,
                           facecolors=COLOR_DATA, edgecolors=EDGE,
                           linewidth=1.2, zorder=3)
            if r["status"] in ("LINEAR", "FALLBACK"):
                kd = np.linspace(-kmax, kmax, 400)
                for key in ("popt_lower", "popt_upper"):
                    ax.plot(kd, ps_model(r[key], kd), color=COLOR_FIT,
                            lw=1.2, zorder=2)
            ax.axvline(0.0, color="black", ls="--", lw=0.4, alpha=0.4)
            xlim_half = kmax / 0.75
            ax.set_xlim(-xlim_half, xlim_half)
            ax.set_xticks([-xlim_half, 0.0, xlim_half])
            ax.set_xticklabels(["-" + dir_label, anchor_label, dir_label])
            ax.set_ylabel("Energy (eV)", fontsize=ps.FONTS["label"])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
            e_win = np.concatenate(
                [np.asarray(r[b], float)[np.abs(k) <= kmax]
                 for b in ("lower", "upper")])
            lo, hi = float(e_win.min()), float(e_win.max())
            span = hi - lo if hi > lo else 1.0
            margin = span / 0.60 - span
            if opening == "up":
                m_top, m_bot = 0.7 * margin, 0.3 * margin
                leg_anchor = (0.5, 0.78)
            else:
                m_top, m_bot = 0.3 * margin, 0.7 * margin
                leg_anchor = (0.5, 0.22)
            ax.set_ylim(lo - m_bot, hi + m_top)
            h_data = Line2D([], [], marker="o", markerfacecolor="none",
                            markeredgecolor=EDGE, markeredgewidth=1.2,
                            color="none", label="DFT")
            h_fit = Line2D([], [], color=COLOR_FIT, lw=1.2,
                           label="k\u00b7p model")
            handles = [h_data, h_fit] if r["status"] == "LINEAR" else [h_data]
            leg = ax.legend(handles=handles, loc="center",
                            bbox_to_anchor=leg_anchor, frameon=False,
                            fontsize=11)
            if r["status"] in ("LINEAR", "FALLBACK"):
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                bb = leg.get_window_extent(renderer)
                lines = leg.get_lines()
                mx = (min(l.get_window_extent(renderer).x0 for l in lines)
                      if lines else bb.x0)
                inv = ax.transAxes.inverted()
                tx, ty = inv.transform((mx, bb.y0))
                ax.text(tx, ty - 0.018,
                        f"$\\alpha_R$ = {r['alpha_r'] * 1000:.1f} meV\u00b7\u00c5",
                        ha="left", va="top", transform=ax.transAxes,
                        fontsize=ps.FONTS["legend"], clip_on=False)
            from matplotlib.transforms import blended_transform_factory
            trans = blended_transform_factory(ax.transData, ax.transAxes)
            xh = xlim_half
            for sgn in (-1.0, 1.0):
                ax.annotate("", xy=(sgn * 0.70 * xh, -0.08),
                            xytext=(sgn * 0.30 * xh, -0.08),
                            xycoords=trans, textcoords=trans,
                            annotation_clip=False,
                            arrowprops=dict(arrowstyle="->", color="black",
                                            lw=1.2, mutation_scale=14))
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"  figure: {path}")


# ------------------------------------------------------------------ scan
def plot_scan(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ps.enforce_style()
    hws = np.array(sorted({r["hw"] for r in rows}), float)
    gammas = np.array(sorted({r["gamma"] for r in rows}), float)
    is_grid = len(hws) >= 2 and len(gammas) >= 2
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2),
                             constrained_layout=True)
    for ax, q, lab in ((axes[0], "mean_pol", r"mean $|\bar S|$"),
                       (axes[1], "wsum_err", r"max $|\sum_m w - 1|$")):
        if is_grid:
            _, _, Z = observable_map(rows, q, ik=0)
            pcm = ax.pcolormesh(hws, gammas, Z, cmap="viridis",
                                shading="auto")
            ps.add_colorbar(fig, pcm, ax, label=lab)
            ax.set_ylabel(r"$\gamma = A_0 a_{ref}$",
                          fontsize=ps.FONTS["label"])
            ax.set_xlabel(r"$\hbar\omega$ (eV)", fontsize=ps.FONTS["label"])
        else:
            plot_scan_1d(ax, rows, q, lab, hws, gammas)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  figure: {path}")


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
    ax.plot(x[ok], y[ok], "o-", color="#0072B2", lw=1.2, ms=5)
    if ok.sum() == 1:
        ax.annotate(f"{y[ok][0]:.4g}", (x[ok][0], y[ok][0]),
                    textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel(xlabel, fontsize=ps.FONTS["label"])
    ax.set_ylabel(label, fontsize=ps.FONTS["label"])


# ------------------------------------------------------------------ converge
def plot_converge(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ps.enforce_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0),
                             constrained_layout=True)
    ax = axes[0]
    ax.loglog([r["n_step"] for r in res["n_step_rows"]],
              [max(r["dev_ebar"], 1e-18) for r in res["n_step_rows"]],
              "o-", label=r"$\Delta\bar E$ (eV)")
    ax.loglog([r["n_step"] for r in res["n_step_rows"]],
              [max(r["dev_spin"], 1e-18) for r in res["n_step_rows"]],
              "s-", label=r"$\Delta\bar S$")
    ax.set_xlabel("n_step", fontsize=ps.FONTS["label"])
    ax.legend(fontsize=ps.FONTS["legend"], frameon=False)
    ax = axes[1]
    ax.loglog([r["m_sp"] for r in res["m_sp_rows"]],
              [max(r["dev_ebar"], 1e-18) for r in res["m_sp_rows"]],
              "o-", label=r"$\Delta\bar E$ (eV)")
    ax.loglog([r["m_sp"] for r in res["m_sp_rows"]],
              [max(r["dev_spin"], 1e-18) for r in res["m_sp_rows"]],
              "s-", label=r"$\Delta\bar S$")
    ax.set_xlabel("m_sp", fontsize=ps.FONTS["label"])
    ax.legend(fontsize=ps.FONTS["legend"], frameon=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  figure: {path}")


# --------------------------------------------------------- topology / edge
def plot_berry_map(res, outdir, n_occ=None, stem="berry"):
    """2D map of the occupied-band Berry curvature Omega(k)."""
    import matplotlib.pyplot as plt
    n1, n2 = res["nk"]
    if n_occ is None:
        n_occ = res["omegas"].shape[1]
    sel = np.argsort(res["energies"], axis=1)[:, :n_occ]
    rows = np.take_along_axis(res["omegas"], sel, axis=1)
    total = rows.sum(axis=1).reshape(n2, n1)
    with ps.apply_style():
        fig, ax = plt.subplots(figsize=ps.FIG_SINGLE,
                               constrained_layout=True)
        lim = float(np.max(np.abs(total)))
        im = ax.imshow(total, origin="lower", cmap="RdBu_r", vmin=-lim,
                       vmax=lim, extent=[0, 1, 0, 1], aspect="equal")
        fig.colorbar(im, ax=ax, label=r"$\sum_{\rm occ}\Omega(k)$")
        ax.set_xlabel(r"$k_x$ (2$\pi$/a)")
        ax.set_ylabel(r"$k_y$ (2$\pi$/a)")
        ax.set_title("occupied-band Berry curvature")
        ps.save_figure(fig, f"{outdir}/{stem}.png")
    print(f"  figure: {outdir}/{stem}.png")


def plot_conductivity(e_grid, sigma, outdir, label, stem="ahc"):
    """Conductivity curve sigma(E) in its quantized plateau convention."""
    import matplotlib.pyplot as plt
    with ps.apply_style():
        fig, ax = plt.subplots(figsize=ps.FIG_SINGLE,
                               constrained_layout=True)
        ax.plot(e_grid, sigma, color=ps.COLOR_SINGLE, lw=1.2)
        ps.add_reference_line(ax, 0.0)
        ax.set_xlabel("E (eV)")
        ax.set_ylabel(label)
        ax.set_title(label.split(" ")[0] + "(E)")
        ps.save_figure(fig, f"{outdir}/{stem}.png")
    print(f"  figure: {outdir}/{stem}.png")


def plot_edge_spectrum(res, outdir, stem="edge_spectrum"):
    """Edge spectral function A(k1, E) of the semi-infinite nanoribbon."""
    import matplotlib.pyplot as plt
    with ps.apply_style():
        fig, ax = plt.subplots(figsize=ps.FIG_SINGLE,
                               constrained_layout=True)
        im = ax.imshow(res["A"].T, origin="lower", aspect="auto",
                       cmap="magma",
                       extent=[0, 1, res["e"][0], res["e"][-1]])
        fig.colorbar(im, ax=ax, label="A(k, E)")
        ax.set_xlabel(r"$k_\parallel$ (2$\pi$/a)")
        ax.set_ylabel("E (eV)")
        ax.set_title(f"edge states (solver={res['solver']}, "
                     f"along={res['along']})")
        ps.save_figure(fig, f"{outdir}/{stem}.png")
    print(f"  figure: {outdir}/{stem}.png")


def plot_chern_scan(res, outdir, stem="chern_scan"):
    """Chern number vs the scanned drive parameter."""
    import matplotlib.pyplot as plt
    with ps.apply_style():
        fig, ax = plt.subplots(figsize=ps.FIG_SINGLE,
                               constrained_layout=True)
        ax.plot(res["values"], res["chern"], "o-", color=ps.COLOR_SINGLE,
                ms=3, lw=1.0)
        ps.add_reference_line(ax, 0.0)
        ax.set_xlabel(res["param"])
        ax.set_ylabel("Chern number C")
        ax.set_title(f"C({res['param']}) phase diagram")
        ps.save_figure(fig, f"{outdir}/{stem}.png")
    print(f"  figure: {outdir}/{stem}.png")
