# -*- coding: utf-8 -*-
"""Round-3 figures (PNG only, round-2 publication style).

  fig1 round3_bands_wt_vs_python.png : WT bulk bands vs Python (3 fields)
  fig2 round3_berry_wt_vs_python.png : WT vs Python Kubo Berry curvature maps
  fig3 round3_edge_states.png        : WT slab edge states (BS/TS weights)
  fig4 round3_band_inversion_zoom.png: zoom through the closure k* at k*
  fig5 round3_mechanism_summary.png  : gap closure, Chern step, mass sign flip
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
if os.path.join(REPO, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "tools"))
import plot_style_round2 as st  # noqa: E402

plt = st.plt
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.join(REPO, "outputs", "BiSb", "round3_2026-12-25")
FIG = os.path.join(ROOT, "figs")
MECH = os.path.join(ROOT, "mechanism")
os.makedirs(FIG, exist_ok=True)
AFS = (0.0, 0.56, 0.60)
EF = -1.5697


def _panel(ax, text, x=-0.16, y=1.03):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="bottom")


def _label(af):
    return ("$A_F$ = 0" if af == 0 else "$A_F$ = %.2f $\\AA^{-1}$" % af)


# ------------------------------------------------------------------ fig 1
def fig_bands():
    st.apply("band")
    t = st.tok("band")
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), sharey=True)
    for ax, af, lab in zip(axes, AFS, ("(a)", "(b)", "(c)")):
        d = np.load(os.path.join(ROOT, "AF%.2f_right" % af,
                                 "wt_compare_data.npz"))
        klen = d["klen_wt"]
        e_py = d["E_py"] - EF                 # absolute -> E - E_F
        e_wt = d["E_wt"]                      # WT printed E - E_F
        kk = np.asarray(d["kfrac"], float)
        B = np.array([[1.48608376, 0.85799086], [0.0, 1.71598172]])
        # path length for Python k grid: use klen_wt directly as x
        for ib in range(26):
            if ib in (9, 10):
                continue
            ax.plot(klen, e_py[:, ib], lw=0.75, color="#9a9a9a", zorder=1)
            ax.plot(klen, e_wt[:, ib], ls="none", marker="o", ms=1.15,
                    mfc="none", mec="#c40f0f", mew=0.45, zorder=2)
        for ib in (9, 10):
            ax.plot(klen, e_py[:, ib], lw=1.25, color="#123a8c", zorder=3)
            ax.plot(klen, e_wt[:, ib], ls="none", marker="o", ms=1.7,
                    mfc="none", mec="#c40f0f", mew=0.6, zorder=4)
        ax.axhline(EF, color="#4d4d4d", ls="--", lw=0.7)
        knots = [klen[0], klen[60], klen[121], klen[182]]
        for kx in knots:
            ax.axvline(kx, color="#bdbdbd", lw=0.5, zorder=0)
        ax.set_xticks(knots)
        ax.set_xticklabels(["K", "M", "$\\Gamma$", "K"])
        ax.set_xlim(klen[0], klen[-1])
        ax.set_ylim(-2.55, -0.55)
        ax.set_title(_label(af), loc="left", fontsize=10.0, pad=3)
        ax.tick_params(labelsize=9.0)
        _panel(ax, lab)
        mx = np.abs(d["E_wt"] - (d["E_py"] - EF)).max()
        ax.text(0.97, 0.05, "max $|\\Delta E|$ = %.1f neV" % (mx * 1e9),
                transform=ax.transAxes, ha="right", fontsize=7.6,
                color="#333333")
    axes[0].set_ylabel("$E - E_F$ (eV)", fontsize=10.5)
    axes[1].set_xlabel("$k$-path", fontsize=10.5)
    handles = [
        Line2D([], [], color="#123a8c", lw=1.3, label="Python (package)"),
        Line2D([], [], ls="none", marker="o", ms=3.2, mfc="none",
               mec="#c40f0f", mew=0.7, label="WannierTools $wt.x$"),
        Line2D([], [], color="#9a9a9a", lw=0.9, label="other 24 bands"),
        Line2D([], [], color="#4d4d4d", ls="--", lw=0.8, label="$E_F$")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               fontsize=8.0, bbox_to_anchor=(0.52, 1.005), handlelength=1.6,
               columnspacing=1.2)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.14,
                        wspace=0.08)
    out = os.path.join(FIG, "round3_bands_wt_vs_python.png")
    st.save(fig, out)
    plt.close(fig)
    print("saved", out)


# ------------------------------------------------------------------ fig 2
def fig_berry():
    st.apply("map")
    t = st.tok("map")
    nk = 61
    ax = -0.5 + np.arange(nk) / (nk - 1)
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.6))
    for col, af in enumerate(AFS):
        d = np.load(os.path.join(ROOT, "AF%.2f_right" % af,
                                 "wt_compare_data.npz"))
        cj = json.load(open(os.path.join(ROOT, "AF%.2f_right" % af,
                                         "comparison.json"),
                            encoding="utf-8"))
        omega_wt = d["berry_wt"].reshape(nk, nk).T        # -> (ky, kx)
        omega_py = d["berry_py"].reshape(nk, nk).T
        kcart = d["berry_kcart"].reshape(nk, nk, 2)
        KX = kcart[..., 0]                                # row=kx
        KY = kcart[..., 1]
        vlim = float(np.percentile(np.abs(omega_wt), 99.0))
        vlim = max(vlim, 1.0)
        for row, (om, name) in enumerate(((omega_wt, "WannierTools"),
                                          (omega_py, "Python Kubo"))):
            a = axes[row, col]
            pm = a.pcolormesh(KX, KY, om, cmap="RdBu_r", vmin=-vlim,
                              vmax=vlim, shading="auto", rasterized=True)
            a.set_aspect("equal")
            a.set_xlim(-0.78, 0.78)
            a.set_ylim(-1.33, 1.33)
            a.tick_params(labelsize=8.0)
            if row == 1:
                a.set_xlabel("$k_x$ ($\\AA^{-1}$)", fontsize=9.5)
            if col == 0:
                a.set_ylabel("$k_y$ ($\\AA^{-1}$)", fontsize=9.5)
            if row == 0:
                a.set_title("%s, %s\n$C$ = %+d" % (
                    _label(af), name,
                    int(round(cj["wcc"]["chern_from_wcc"]))),
                    loc="left", fontsize=9.0, pad=3)
            else:
                a.set_title("%s, %s" % (_label(af), name), loc="left",
                            fontsize=9.0, pad=3)
            if col == 2:
                cb = fig.colorbar(pm, ax=a, fraction=0.046, pad=0.03)
                cb.set_label("$\\Omega_z$ ($\\AA^2$)", fontsize=8.5)
                cb.ax.tick_params(labelsize=7.5)
    fig.subplots_adjust(left=0.07, right=0.955, top=0.93, bottom=0.075,
                        wspace=0.22, hspace=0.38)
    out = os.path.join(FIG, "round3_berry_wt_vs_python.png")
    st.save(fig, out)
    plt.close(fig)
    print("saved", out)


# ------------------------------------------------------------------ fig 3
def fig_edge():
    from floquet_soc.core.wannier import read_hr
    from floquet_soc.core.model_factory import build_model, load_config
    cfg = load_config(os.path.join(REPO, "configs", "bisb_prb109.json"))
    model = build_model(cfg)
    st.apply("band")
    t = st.tok("band")
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5), sharey=True)
    for ax, af, lab in zip(axes, AFS, ("(a)", "(b)", "(c)")):
        d = np.load(os.path.join(ROOT, "AF%.2f_right" % af,
                                 "wt_compare_data.npz"))
        ks = d["slab_k"]
        k1 = d["slab_k1"]
        E = d["slab_E"]
        BS = d["slab_BS"]
        TS = d["slab_TS"]
        # bulk projected bands along the slab k direction
        hr = read_hr(os.path.join(ROOT, "AF%.2f_right" % af,
                                  "effective_hr.dat"))
        R = hr["R"].astype(float)
        H = hr["H"] / hr["ndegen"][:, None, None]
        kq = np.linspace(0, 1, 121)
        pref = np.exp(2j * np.pi * (np.stack([kq, 0 * kq], axis=1)
                                    @ R[:, :2].T))
        Hb = (pref @ H.reshape(len(R), -1)).reshape(-1, 26, 26)
        ev = np.linalg.eigvalsh(Hb) - EF
        for ib in range(26):
            if ib in (9, 10):
                continue
            ax.plot(kq, ev[:, ib], ls="none", marker=".", ms=0.5,
                    color="#d9d9d9", zorder=0)
        ax.plot(kq, ev[:, 9], lw=1.0, color="#111111", zorder=1)
        ax.plot(kq, ev[:, 10], lw=1.0, color="#111111", zorder=1)
        sel_b = BS > 0.25
        sel_t = TS > 0.25
        ax.scatter(np.broadcast_to(k1[None, :], E.shape)[sel_b], E[sel_b],
                   s=2.0, c="#c40f0f", alpha=0.75, lw=0, zorder=3)
        ax.scatter(np.broadcast_to(k1[None, :], E.shape)[sel_t], E[sel_t],
                   s=2.0, c="#0d3b9f", alpha=0.75, lw=0, zorder=2)
        ax.axhline(0.0, color="#4d4d4d", ls="--", lw=0.7)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.75, 0.65)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_title(_label(af), loc="left", fontsize=10.0, pad=3)
        ax.tick_params(labelsize=9.0)
        _panel(ax, lab)
        gmin = float(np.min(ev[:, 10] - ev[:, 9]))
        ax.text(0.03, 0.04, "projected gap$_{\\min}$ = %.0f meV"
                % (gmin * 1000), transform=ax.transAxes, fontsize=7.4,
                color="#333333")
    axes[0].set_ylabel("$E - E_F$ (eV)", fontsize=10.5)
    axes[1].set_xlabel("$k_\\parallel$ along $a_1$ (fractional)", fontsize=10.5)
    handles = [
        Line2D([], [], color="#111111", lw=1.0, label="bulk (projected)"),
        Line2D([], [], ls="none", marker="o", ms=3.2, color="#c40f0f",
               label="WT BS weight $>0.25$ (layer 1)"),
        Line2D([], [], ls="none", marker="o", ms=3.2, color="#0d3b9f",
               label="WT TS weight $>0.25$ (layer 30)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               fontsize=7.8, bbox_to_anchor=(0.52, 1.005), handlelength=1.4,
               columnspacing=1.2)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.875, bottom=0.145,
                        wspace=0.08)
    out = os.path.join(FIG, "round3_edge_states.png")
    st.save(fig, out)
    plt.close(fig)
    print("saved", out)


# ------------------------------------------------------------------ fig 4
def fig_inversion():
    d = np.load(os.path.join(MECH, "band_zoom.npz"))
    dlen = d["dlen"]
    afs = d["afs"]
    evs = d["evs"]
    szs = d["szs"]
    bands = d["bands"]
    st.apply("band")
    t = st.tok("band")
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), sharey=True)
    i0 = int(np.argmin(np.abs(dlen)))
    for ax, ia, lab in zip(axes, range(3), ("(a)", "(b)", "(c)")):
        e0 = evs[ia, i0, 3]                 # band 10 at k*
        E = evs[ia] - e0
        SZ = szs[ia]
        norm = TwoSlopeNorm(vmin=-0.25, vcenter=0.0, vmax=0.25)
        for ib in range(7):
            ax.scatter(dlen, E[:, ib], c=SZ[:, ib], cmap="RdBu_r", norm=norm,
                       s=7.0 if bands[ib] in (10, 11) else 3.0, lw=0,
                       zorder=3 if bands[ib] in (10, 11) else 2)
        ax.axvline(0.0, color="#9a9a9a", ls=":", lw=0.7)
        ax.axhline(0.0, color="#9a9a9a", ls=":", lw=0.7)
        ax.set_xlim(-0.22, 0.22)
        ax.set_ylim(-0.16, 0.16)
        ax.tick_params(labelsize=9.0)
        title = ("$A_F$ = 0.560 (open, $C=1$)" if ia == 0 else
                 "$A_F$ = %.4f (closure)" % afs[ia] if ia == 1 else
                 "$A_F$ = 0.600 (reopened, $C=2$)")
        ax.set_title(title, loc="left", fontsize=9.0, pad=3)
        _panel(ax, lab)
        if ia == 1:
            gap = E[i0, 4] - E[i0, 3]
            ax.text(0.03, 0.9, "gap(k*) = %.2f meV" % (gap * 1000),
                    transform=ax.transAxes, fontsize=7.6)
    axes[1].set_xlabel("$k - k^*$ ($\\AA^{-1}$)", fontsize=10.5)
    axes[0].set_ylabel("$E - E_{10}(k^*)$ (eV)", fontsize=10.5)
    sm = plt.cm.ScalarMappable(cmap="RdBu_r",
                               norm=TwoSlopeNorm(vmin=-0.25, vcenter=0.0,
                                                 vmax=0.25))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.015)
    cb.set_label("$\\langle S_z\\rangle$ (per band)", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)
    out = os.path.join(FIG, "round3_band_inversion_zoom.png")
    st.save(fig, out)
    plt.close(fig)
    print("saved", out)


# ------------------------------------------------------------------ fig 5
def fig_mechanism():
    st.apply("scan")
    t = st.tok("scan")
    mech = json.load(open(os.path.join(MECH, "mechanism.json"),
                          encoding="utf-8"))
    af_star = mech["closure"]["af_star"]
    rows = list(csv.DictReader(open(os.path.join(
        MECH, "gapfine_closure.csv"), encoding="utf-8")))
    af = np.array([float(r["AF"]) for r in rows])
    gp = np.array([float(r["gap_mev"]) for r in rows])
    mp = mech["mass_signature"]["points"]
    afm = np.array([p["AF"] for p in mp])
    og = np.array([p["omega_times_gap2"] for p in mp])
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.35))
    ax = axes[0]
    ax.plot(af, gp, "-o", ms=2.8, lw=1.2, color=t["red"], mfc="white",
            mew=0.8)
    ax.axvline(af_star, color="#444444", ls="--", lw=0.8)
    ax.text(af_star + 0.0002, 4.4, "$A_F^*$ = %.4f" % af_star, fontsize=7.6,
            rotation=90, va="top")
    ax.set_xlabel("$A_F$ ($\\AA^{-1}$)", fontsize=10)
    ax.set_ylabel("min direct gap (meV)", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    _panel(ax, "(a)")
    ax = axes[1]
    # FHS Chern numbers verified on the 121x121 mesh (same value on 61x61).
    # No interpolated step line: the 0.53-0.55 region is a narrow-gap
    # transition (gap <= 10 meV at 0.54) where the mesh is not converged.
    af_c = [0.55, 0.56, 0.58, 0.59, 0.60, 0.62]
    C = [1, 1, 1, 2, 2, 2]
    ax.plot(af_c, C, "o", ms=5.0, mfc="white", mew=1.1, color=t["blue"])
    for xa, ca in zip(af_c, C):
        ax.plot([xa - 0.006, xa + 0.006], [ca, ca], "-", lw=1.0,
                color=t["blue"], alpha=0.45)
    ax.axvline(af_star, color="#444444", ls="--", lw=0.8)
    ax.set_xlim(0.545, 0.625)
    ax.set_ylim(-0.3, 2.5)
    ax.set_yticks([0, 1, 2])
    ax.set_xlabel("$A_F$ ($\\AA^{-1}$)", fontsize=10)
    ax.set_ylabel("Chern number $C$", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    _panel(ax, "(b)")
    ax = axes[2]
    pos = og > 0
    ax.plot(afm[~pos], og[~pos], "o", ms=4.2, color=t["blue"],
            label="$\\Omega_z(k^*)<0$")
    ax.plot(afm[pos], og[pos], "o", ms=4.2, color=t["red"],
            label="$\\Omega_z(k^*)>0$")
    ax.axhline(0, color="#666666", lw=0.6)
    ax.axvline(af_star, color="#444444", ls="--", lw=0.8)
    ax.set_xlabel("$A_F$ ($\\AA^{-1}$)", fontsize=10)
    ax.set_ylabel("$\\Omega_z(k^*)\\,\\Delta(k^*)^2$ (eV$^2\\AA^2$)",
                  fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    ax.legend(fontsize=7.2, loc="lower right", handlelength=1.0,
              labelspacing=0.25, borderaxespad=0.2)
    _panel(ax, "(c)")
    fig.subplots_adjust(left=0.068, right=0.99, top=0.91, bottom=0.17,
                        wspace=0.34)
    out = os.path.join(FIG, "round3_mechanism_summary.png")
    st.save(fig, out)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    fig_bands()
    fig_berry()
    fig_edge()
    fig_inversion()
    fig_mechanism()
