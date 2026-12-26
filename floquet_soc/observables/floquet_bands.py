# -*- coding: utf-8 -*-
"""Floquet band comparison along a k path.

The physically unambiguous "after" object is the spectral function A(k,E):
quasienergies are defined modulo hbar*omega and cannot be drawn as ordinary
bands without folding/continuation.  We therefore show

  (a) static bands E(k)                      (before)
  (b) Floquet spectral weight A(k,E) with the static bands overlaid
      (after; photon replicas appear at E = eps_F + m*hbar*omega)

Quasienergies/mean energies are still stored in the NPZ for analysis, but are
not used as band labels.
"""
from __future__ import annotations

import json
import os

import numpy as np

from ..solvers.continuity import track_states
from ..solvers.evolution import floquet_modes
from .spectral import spectral_function

# plotted energy window relative to the reference energy (VBM or band max)
YLO, YHI = -2.0, 3.0


def compute_path(model, drive, kpts, n_step=150, m_sp=16, sigma=0.01,
                 ne=None):
    """Static bands + Floquet spectral function along a k path.

    Quasienergies are state-tracked by eigenvector overlap and unfolded
    (:mod:`floquet_soc.solvers.continuity`); never sort by quasienergy across
    k, which swaps state identity at a crossing while every diagnostic stays
    green.
    """
    kpts = np.atleast_2d(np.asarray(kpts, float))
    nk, nw = len(kpts), int(model.nw)
    E = np.empty((nk, nw))
    for i, k in enumerate(kpts):
        E[i] = np.linalg.eigvalsh(model.Hk(k))
    ref = float(E[:, ne - 1].max()) if ne else float(E.max())
    # energy grid must cover the whole plotted window (-2, +3) eV around the
    # reference, otherwise the "after" panel is silently empty above ref+1.8
    E_grid = np.linspace(ref + YLO, ref + YHI, 1000)
    modes = [floquet_modes(model, drive, k, n_step=n_step, want_wspec=True,
                           m_sp=m_sp) for k in kpts]
    tr = track_states(modes, drive.hw)
    wsum = np.empty((nk, nw))
    A = np.empty((nk, len(E_grid)))
    A0 = np.empty((nk, len(E_grid)))
    for i, fl in enumerate(modes):
        wsum[i] = np.asarray(fl["wspec"]["w_sum"])[tr["perm"][i]]
        A[i] = spectral_function(fl["eps_u"], fl["wspec"]["ms"],
                                 fl["wspec"]["wm"], E_grid, sigma,
                                 drive.hw)
        ms = np.asarray(fl["wspec"]["ms"])
        im0 = int(np.where(ms == 0)[0][0])
        A0[i] = spectral_function(fl["eps_u"], [0],
                                  fl["wspec"]["wm"][:, im0:im0 + 1],
                                  E_grid, sigma, drive.hw)
    return dict(kpts=kpts, E=E, eps=tr["eps"],
                eps_unwrapped=tr["eps_unwrapped"], Ebar=tr["Ebar"],
                w_sum=wsum, A=A, A0=A0, E_grid=E_grid, sigma=sigma,
                hw=float(drive.hw), gamma=float(drive.gamma),
                polarization=drive.polarization,
                mode_overlap=tr["overlap"],
                tracking_status=tr["status"],
                tracking_min_overlap=tr["min_overlap"],
                tracking_ambiguous=tr["ambiguous"])


def save_and_plot(res, labels, outdir, prefix="floquet_bands"):
    os.makedirs(outdir, exist_ok=True)
    npz = os.path.join(outdir, prefix + ".npz")
    np.savez(npz, **res)
    with open(os.path.join(outdir, prefix + ".json"), "w",
              encoding="utf-8") as f:
        json.dump(dict(hw=res["hw"], gamma=res["gamma"],
                       polarization=res["polarization"], labels=labels,
                       sigma=res["sigma"], n_k=len(res["kpts"]),
                       n_step=res.get("n_step"), m_sp=res.get("m_sp")), f,
                  indent=2, ensure_ascii=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .. import plot_style as ps
    ps.enforce_style()
    E, A, Eg = res["E"], res["A"], res["E_grid"]
    ne = res.get("ne")
    ref = float(E[:, ne - 1].max()) if ne else float(E.max())
    nk, nw = E.shape
    x = np.arange(nk)
    ylo, yhi = YLO, YHI
    sel = (Eg - ref >= ylo) & (Eg - ref <= yhi)
    Egw = Eg[sel] - ref
    Aw = A[:, sel]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharex=True,
                             sharey=True, constrained_layout=True)
    ax0, ax1 = axes
    # (a) all static bands (clipped by the common y window)
    for b in range(nw):
        ax0.plot(x, E[:, b] - ref, color="#777777", lw=0.8)
    ax0.set_ylabel("$E-E_{\\rm VBM}$ (eV)")
    ax0.set_xlabel("k path")
    # (b) spectral function + all static bands
    vmax = float(np.percentile(Aw, 99.5)) if Aw.max() > 0 else 1.0
    cf = ax1.pcolormesh(x, Egw, Aw.T, shading="auto", cmap="inferno",
                        vmin=0.0, vmax=vmax)
    for b in range(nw):
        ax1.plot(x, E[:, b] - ref, color="#9ecae1", lw=0.6, alpha=0.7)
    ax1.set_xlabel("k path")
    cb = fig.colorbar(cf, ax=ax1, fraction=0.05, pad=0.02)
    cb.set_label("$A(k,E)$  (1/eV)", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    # high-symmetry positions: exactly the segment boundaries, no margins
    pos = []
    if labels:
        nseg = max(1, (nk - 1) // max(1, len(labels) - 1))
        pos = [min(i * nseg, nk - 1) for i in range(len(labels))]
    else:
        pos = [0, nk - 1]
    for ax in axes:
        ax.set_xlim(0, nk - 1)
        ax.set_ylim(ylo, yhi)
        for p in pos[1:-1]:
            ax.axvline(p, color="#999999", lw=0.6, ls="--", zorder=0)
        ax.set_xticks(pos)
        ax.set_xticklabels(labels if labels else [""] * len(pos))
    fig.savefig(os.path.join(outdir, prefix + ".png"), dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return dict(npz=npz, figure=os.path.join(outdir, prefix + ".png"))
