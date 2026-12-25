# -*- coding: utf-8 -*-
"""ARPES-like spectral function (port of ``BandEnk2Spectrum.m``).

The MATLAB routine turns discrete Wannier bands into a Lorentzian-broadened
spectrum and plots it with ``cbrewer``/Times New Roman.  Here the numerical
part is separated from the plotting, and the plot is written as **PNG only**
(project rule: no PDF/SVG output from any plotting script).
"""
from __future__ import annotations

import os

import numpy as np

from .kinematics import delta_funct


def band_enk_to_spectrum(Enk, Znk=None, e_step=0.001, e_smear=0.05,
                         e_exd=0.5):
    """Lorentzian-broadened spectrum ``(nk, ne)`` and the energy grid.

    ``Enk`` is ``(nk, nband)``; optional ``Znk`` is a spectral weight of the
    same shape (``None`` = uniform weight).  The broadening of each band is
    scaled by its own weight, exactly as in ``BandEnk2Spectrum.m``.
    """
    E = np.asarray(Enk, float)
    if E.ndim != 2:
        raise ValueError("Enk must be (nk, nband)")
    nk, nb = E.shape
    if Znk is None:
        Z = np.ones_like(E)
    else:
        Z = np.asarray(Znk, float)
        if Z.shape != E.shape:
            raise ValueError("Znk must have the same shape as Enk")
    zmax = float(np.max(np.abs(Z)))
    if zmax < 1e-3:
        zmax = 1e-3
    Z = Z / zmax
    emin, emax = float(E.min()), float(E.max())
    ne = int(np.floor((emax - emin + 2 * e_exd) / float(e_step)))
    ne = max(ne, 2)
    egrid = emin - e_exd + float(e_step) * np.arange(ne)
    spec = np.zeros((nk, ne), float)
    for ib in range(nb):
        smear = np.maximum(float(e_smear) * np.abs(Z[:, ib]), 0.01)
        delta = E[:, ib][:, None] - egrid[None, :]
        spec += Z[:, ib][:, None] * delta_funct(delta, smear[:, None])
    return spec, egrid


def plot_spectrum(Enk, path, Znk=None, e_step=0.001, e_smear=0.05,
                  e_exd=0.5, ef=None, title=None, cmap="YlGnBu_r"):
    """Render the spectrum to a **PNG** file (publication style).

    Raises ``ValueError`` if ``path`` does not end in ``.png`` -- this is a
    hard rule of the project, not a suggestion.
    """
    if not str(path).lower().endswith(".png"):
        raise ValueError("plot_spectrum only writes .png files (PDF/SVG "
                         "output is disabled by project rule)")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec, egrid = band_enk_to_spectrum(Enk, Znk=Znk, e_step=e_step,
                                       e_smear=e_smear, e_exd=e_exd)
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 14,
        "axes.linewidth": 1.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })
    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    extent = [0.5, Enk.shape[0] + 0.5, egrid[0], egrid[-1]]
    im = ax.imshow(spec.T, origin="lower", aspect="auto", extent=extent,
                   cmap=cmap, interpolation="bilinear")
    if ef is not None:
        ax.axhline(float(ef), color="w", linestyle="--", linewidth=1.4)
    ax.set_xlabel(r"$k$-path")
    ax.set_ylabel("Energy (eV)")
    ax.set_xticks([])
    if title:
        ax.set_title(title)
    for spine in ax.spines.values():
        spine.set_linewidth(1.6)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.ax.tick_params(direction="in")
    fig.tight_layout()
    fig.savefig(path, dpi=200, format="png")
    plt.close(fig)
    return os.path.abspath(path)
