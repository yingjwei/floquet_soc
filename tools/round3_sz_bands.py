"""⟨S_z⟩-projected quasi-energy bands of BiSb for the three Round-3 fields.

Publishes the *best* (dense k-path, 600 dpi, clean diverging colormap) spin
projection figure for A_F = 0, 0.56, 0.60 (right-handed circular, hw = 8 eV).
Colour = ⟨psi_k,n | S_z(k) | psi_k,n⟩ per band, same operator as
tools/plot_style_round2 / round3 zoom panels.

Output: outputs/BiSb/round3_2026-12-25/figs/round3_sz_projected_bands.png
PNG only.
"""
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import plot_style_round2 as st  # noqa: E402
from mpl_toolkits.axes_grid1 import make_axes_locatable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

from floquet_soc.core.model_factory import build_model, load_config  # noqa: E402
from floquet_soc.core.spin_operator import load_spin_for_model  # noqa: E402
from floquet_soc.drives.peierls import Drive  # noqa: E402
from floquet_soc.mnosp.van_vleck import cached_van_vleck_hamiltonian  # noqa: E402

plt = st.plt
OUT = os.path.join(REPO, "outputs", "BiSb", "round3_2026-12-25", "figs")
CFG = load_config(os.path.join(REPO, "configs", "bisb_prb109.json"))
MODEL = build_model(CFG)
EF = float(CFG.get("fermi_ev", -1.5697))
LAT = np.asarray(MODEL.lattice, float)
Bmat = 2 * np.pi * np.linalg.inv(LAT).T
AFS = (0.0, 0.56, 0.60)
HW = 8.0
N_PER = 220


def kpath(nodes, n_per):
    pts = np.asarray([p[1] for p in nodes], float)
    labels = ["$\\Gamma$" if p[0] == "G" else p[0] for p in nodes]
    ks = []
    for a, b in zip(pts[:-1], pts[1:]):
        ks.extend(a + t * (b - a) for t in np.linspace(0, 1, n_per, endpoint=False))
    ks.append(pts[-1].copy())
    ks = np.asarray(ks, float)
    d = np.linalg.norm(np.diff(ks @ Bmat, axis=0), axis=1)
    x = np.concatenate([[0.0], np.cumsum(d)])
    knots = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        knots.append(knots[-1] + np.linalg.norm((b - a) @ Bmat))
    return ks, np.asarray(knots), labels


def bands_sz(kpts, H, S):
    nw = MODEL.nw
    E = np.zeros((len(kpts), nw))
    Sz = np.zeros((len(kpts), nw))
    for i, k in enumerate(kpts):
        ev, vec = np.linalg.eigh(H(k))
        E[i] = ev
        Sz[i] = np.einsum("in,ij,jn->n", vec.conj(), S.at(k)[2], vec).real
    return E, Sz


def main():
    S = load_spin_for_model(CFG, MODEL)["spin_operator"]
    kp, knots, labels = kpath(CFG["kpath"], N_PER)
    d = np.linalg.norm(np.diff(kp @ Bmat, axis=0), axis=1)
    x = np.concatenate([[0.0], np.cumsum(d)])

    st.apply("band")
    t = st.tok("band")
    norm = Normalize(-0.5, 0.5)
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7), sharey=True)
    sc = None
    for i, (ax, af) in enumerate(zip(axes, AFS)):
        dr = Drive(hw=HW, gamma=0.0, a_ref=1.0, amplitude=af,
                   polarization="circular", sign=+1)
        H = cached_van_vleck_hamiltonian(MODEL, dr, nq=2, n_step=400)
        E, Sz = bands_sz(kp, H, S)
        sc = ax.scatter(np.repeat(x, MODEL.nw), (E - EF).ravel(),
                        c=Sz.ravel(), cmap="RdBu_r", norm=norm,
                        s=1.1, lw=0, rasterized=True)
        for kx in knots[1:-1]:
            ax.axvline(kx, color="#8c8c8c", lw=0.55, zorder=0)
        ax.axhline(0.0, color=t["ef"], ls="--", lw=0.75, zorder=1)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(-2.2, 1.15)
        ax.set_xticks(knots)
        ax.set_xticklabels(labels, fontsize=10)
        ax.tick_params(axis="y", labelsize=9.5)
        if i == 0:
            ax.set_ylabel("$E - E_{\\mathrm{F}}$ (eV)", fontsize=10.5)
        tag = "(a)" if i == 0 else ("(b)" if i == 1 else "(c)")
        sub = "$A_F$ = 0" if af == 0 else f"$A_F$ = {af:.2f} $\\AA^{{-1}}$"
        ax.set_title(f"{tag}  {sub}", loc="left", fontsize=10.2, pad=3.5)

    div = make_axes_locatable(axes[-1])
    cax = div.append_axes("right", "4.5%", pad=0.055)
    cb = fig.colorbar(sc, cax=cax, ticks=[-0.5, -0.25, 0.0, 0.25, 0.5])
    cb.set_label("$\\langle S_z\\rangle$", fontsize=10)
    cb.ax.tick_params(labelsize=8.5)

    fig.subplots_adjust(left=0.075, right=0.895, top=0.915, bottom=0.115,
                        wspace=0.10)
    out = os.path.join(OUT, "round3_sz_projected_bands.png")
    st.save(fig, out, dpi=600)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
