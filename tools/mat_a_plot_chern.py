"""Publication-style summary figure: light-induced Chern phases in MAT_A (MAT_A).

Panels:
 (a) direct gap map of the van Vleck H_eff at hw=8 eV, A_F=0.39 (C=+1)
 (b) hw=8 eV: min direct gap vs A_F (right axis) + FHS Chern (left axis)
 (c) hw=1.5 eV: same
 (d) hw=0.6 eV: same
PNG only.
"""
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize, LogNorm  # noqa: E402
import plot_style_round2 as st  # noqa: E402

OUT = os.path.join(REPO, "outputs", "MAT_A", "round4_2026-12-25")
FIG = os.path.join(OUT, "figs")


def _load(fn):
    p = os.path.join(OUT, fn)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def _chern_map(files):
    """af -> best (highest nk) C row, sign=+1."""
    best = {}
    for fn in files:
        d = _load(fn)
        if not d:
            continue
        for r in d["rows"]:
            if r.get("sign", 1) != 1:
                continue
            af = round(r["af"], 4)
            if af not in best or (r["nk"], -r["max_plaq_deg"]) > \
                    (best[af]["nk"], -best[af]["max_plaq_deg"]):
                best[af] = r
    return best


def main():
    os.makedirs(FIG, exist_ok=True)
    st.apply("band")
    t = st.tok("band")
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.4))
    ax = axes[0, 0]

    # ---------------- (a) gap map
    d = np.load(os.path.join(OUT, "gapmap_hw8_af0.39_nk61.npz"))
    g = d["gap"] * 1000.0            # [ky, kx], ky = row index
    nk = int(d["nk"])
    kx = (np.arange(nk) + 0.5) / nk
    X, Y = np.meshgrid(kx, kx)
    norm = LogNorm(vmin=4, vmax=300)
    pm = ax.pcolormesh(X, Y, np.clip(g, 4, 300), cmap="viridis",
                       norm=norm, shading="auto", rasterized=True)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("$k_x$ ($2\\pi/a$)", fontsize=9.5)
    ax.set_ylabel("$k_y$ ($2\\pi/b$)", fontsize=9.5)
    ax.set_xticks([0, 0.5]); ax.set_yticks([0, 0.5])
    ax.tick_params(labelsize=8.5)
    for x, y, s in [(0.0, 0.0, "$\\Gamma$"), (0.5, 0.0, "X"),
                    (0.5, 0.5, "S"), (0.0, 0.5, "Y")]:
        ax.plot(x % 1.0, y % 1.0, ".", ms=3, color="white")
    ax.text(0.015, 0.02, "$\\Gamma$", color="white", fontsize=8.5)
    ax.text(0.485, 0.02, "X", color="white", fontsize=8.5)
    ax.text(0.485, 0.475, "S", color="white", fontsize=8.5)
    ax.text(0.015, 0.475, "Y", color="white", fontsize=8.5)
    cb = fig.colorbar(pm, ax=ax, fraction=0.046, pad=0.03,
                      ticks=[5, 10, 20, 50, 100, 200])
    cb.set_label("$\\Delta_{112,113}(k)$ (meV)", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)
    ax.set_title("(a)  $\\hbar\\omega=8$ eV, $A_F=0.39$ $\\AA^{-1}$, $C=+1$",
                 loc="left", fontsize=9.5, pad=4)

    # ---------------- Chern marker legend helper
    def cstyle(c):
        c = round(float(c))
        if c == 0:
            return dict(marker="o", mfc="white", mec="#555555", ms=5.0, mew=1.0)
        if c > 0:
            return dict(marker="s", mfc=t["red"], mec="none", ms=6.5)
        return dict(marker="v", mfc=t["blue"], mec="none", ms=6.5)

    def chern_panel(ax, best, gap_rows, xlim, title, ylim_gap=(0, 90)):
        ax2 = ax.twinx()
        if gap_rows:
            afs = sorted(r["af"] for r in gap_rows)
            gs = {round(r["af"], 4): r["min_gap_meV"] for r in gap_rows}
            ax2.plot(afs, [gs[round(a, 4)] for a in afs], "-",
                     color="#8a8a8a", lw=1.1, zorder=1)
            ax2.plot(afs, [gs[round(a, 4)] for a in afs], ".", color="#8a8a8a",
                     ms=2.5, zorder=1)
        ax2.set_ylabel("min direct gap (meV)", fontsize=8.5, color="#555555")
        ax2.tick_params(axis="y", labelsize=8, colors="#555555")
        ax2.set_ylim(*ylim_gap)
        ax2.axhline(0, color="#bbbbbb", lw=0.6)
        for af, r in sorted(best.items()):
            if not (xlim[0] - 1e-9 <= af <= xlim[1] + 1e-9):
                continue
            stl = cstyle(r["chern"])
            ax.plot([af], [round(r["chern"])], ls="none", zorder=5, **stl)
        ax.axhline(0, color="#bbbbbb", lw=0.6, zorder=0)
        ax.set_xlim(*xlim)
        ax.set_ylim(-1.35, 2.35)
        ax.set_yticks([-1, 0, 1, 2])
        ax.tick_params(labelsize=8.5)
        ax.set_xlabel("$A_F$ ($\\AA^{-1}$)", fontsize=9)
        ax.set_ylabel("Chern number $C$", fontsize=9)
        ax.set_title(title, loc="left", fontsize=9.5, pad=4)
        return ax2

    files = [
        "topology_fhs_hw8_fine_nk31.json",
        "topology_fhs_hw8_fine_nk21.json",
        "topology_fhs_hw8_af0.40_conv.json",
        "topology_fhs_hw8_af0.37_0.39_nk41.json",
        "topology_fhs_hw8_af0.36_nk41.json",
        "topology_fhs_hw1.5_fine_nk21.json",
        "topology_fhs_hw1.5_af0.20_conv.json",
        "topology_fhs_hw1.5_af0.19_nk31.json",
        "topology_fhs_hw1.5_af0.30_nk31.json",
        "topology_fhs_hw0.6_nk21.json",
        "topology_fhs_hw0.6_af0.14_0.15_nk31.json",
        "topology_fhs_hw0.6_af0.14_nk41.json",
        "topology_fhs_hw0.6_af0.16_0.18_nk21.json",
        "topology_fhs_hw0.6_af0.15_0.20_nk31.json",
        "topology_fhs_hw0.6_af0.16_0.18_nk41.json",
    ]
    allbest = _chern_map(files)

    # (b) hw=8
    scan8 = _load("scan_hw8_fine/floquet_vv_scan.json")["rows"]
    scan8 += [r for r in _load("floquet_vv_scan.json")["rows"]
              if abs(r["hw"] - 8.0) < 1e-6]
    best8 = {a: r for a, r in allbest.items()
             if abs(r["hw"] - 8.0) < 1e-6 and a <= 0.50}
    ax = axes[0, 1]
    chern_panel(ax, best8, scan8, (0.30, 0.50),
                "(b)  $\\hbar\\omega=8$ eV", (0, 80))
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="none", label="$C=0$",
                      marker="o", mfc="white", mec="#555555", ms=5, mew=1),
               Line2D([], [], ls="none", label="$C>0$ (+1, +2)",
                      marker="s", mfc=t["red"], mec="none", ms=6),
               Line2D([], [], ls="none", label="$C<0$ (-1)",
                      marker="v", mfc=t["blue"], mec="none", ms=6),
               Line2D([], [], color="#8a8a8a", lw=1.1,
                      label="min gap (right)")]
    ax.legend(handles=handles, loc="upper right", fontsize=7.4,
              ncol=2, handletextpad=0.3, columnspacing=1.0,
              borderpad=0.25, labelspacing=0.25)

    # (c) hw=1.5
    scan15 = [r for r in _load("floquet_vv_scan.json")["rows"]
              if abs(r["hw"] - 1.5) < 1e-6]
    best15 = {a: r for a, r in allbest.items()
              if abs(r["hw"] - 1.5) < 1e-6 and a <= 0.30}
    ax = axes[1, 0]
    chern_panel(ax, best15, scan15, (0.05, 0.30),
                "(c)  $\\hbar\\omega=1.5$ eV", (0, 100))

    # (d) hw=0.6
    scan06 = _load("scan_hw0.6_fine/floquet_vv_scan.json")["rows"]
    scan06 += [r for r in _load("floquet_vv_scan.json")["rows"]
               if abs(r["hw"] - 0.60) < 1e-6 and r["af"] <= 0.22]
    best06 = {a: r for a, r in allbest.items()
              if abs(r["hw"] - 0.6) < 1e-6 and a <= 0.24}
    ax = axes[1, 1]
    chern_panel(ax, best06, scan06, (0.08, 0.22),
                "(d)  $\\hbar\\omega=0.6$ eV", (0, 45))

    fig.subplots_adjust(left=0.065, right=0.955, top=0.955, bottom=0.075,
                        wspace=0.33, hspace=0.30)
    out = os.path.join(FIG, "mat_a_floquet_chern_summary.png")
    st.save(fig, out, dpi=600)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
