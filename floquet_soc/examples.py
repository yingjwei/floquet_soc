# -*- coding: utf-8 -*-
"""Self-contained public examples (no external data needed).

``write_haldane_example(outdir)`` generates a complete two-band tight-binding
model on a square lattice (complex nearest-neighbour hopping plus a
mass term, i.e. a Qi-Wu-Zhang / quantum-anomalous-Hall-type Wannier90 model)
as a Wannier90 ``.win`` + ``_hr.dat`` + ``_centres.xyz`` trio plus a
``floquet.in`` input file that runs ``validate``, ``bands`` and
``export_dressed`` on it.  The model is analytic, exactly Hermitian and small
enough to finish in seconds, so it is the smoke test for the whole pipeline:
input parsing -> light-dressed Wannier Hamiltonian -> independent read-back.

Real-space convention: ``H(k) = sum_R H(R) exp(2 pi i k.R)`` with
``H_0 = m sigma_z``, nearest-neighbour terms carrying both the ``sigma_z``
mass modulation and the ``sigma_x/sigma_y`` hopping.
"""
from __future__ import annotations

import os

import numpy as np

from .core.wannier import write_hr

HALDANE_NAME = "haldane_qwz"

#: Minimal v0.4.7 template written by ``floquet-soc init``.
V040_MINIMAL_TEMPLATE = """# Floquet-SOC minimal input (one file: floquet.in)
# Replace REQUIRED values with your model's real occupation and static Fermi level.
# Run: floquet-soc check   (fast input/model check)
#      floquet-soc run     (full calculation)
#      floquet-soc plot results/ --emin -0.5 --emax 0.5   (replot only)

# 1. Calculation tasks
calc = bands export_dressed

# 2. Wannier files (auto-detected from seedname)
name = material
seedname = wannier90
root = .

# 3. System parameters and occupancy (spinor Wannier model: no /2 factor)
num_occupied = REQUIRED
fermi_ev = REQUIRED

# 4. Light field (use kA in 1/Ang, gamma dimensionless, or E0 in V/nm)
polarization = circular
hw = 3.0 eV
kA = 0.05 1/Ang
# A(t)=A0[e1 cos(omega t)+e2 cos(omega t+phi)], phi=sign*pi/2;
# propagation +k_hat (e1 x e2 = k_hat), viewed facing the beam: +1 right-handed, -1 left-handed
sign = 1

# 5. k-path and k mesh
kpath = G 0 0 0 ; X 0.5 0 0 ; S 0.5 0.5 0 ; Y 0 0.5 0 ; G 0 0 0
nk_seg = 40

# 6. Numerics
calc_mode = standard
n_step = 150
m_sp = 8
pmax = 4
do_quasi = false
do_exact = false

# 7. Plotting
energy_reference = fermi
plot_emin = -1.0 eV
plot_emax = 1.0 eV
plot_width = 3.5
plot_height = 3.5
plot_static_color = black
plot_effective_color = "#C62828"

# 8. Output
output_level = standard
"""

#: Complete v0.4.7 template with English descriptions for every group.
V040_FULL_TEMPLATE = """# =====================================================================
# Floquet-SOC 0.4.7 complete input reference (all comments in English)
# =====================================================================
# Units: energies eV (meV accepted), kA in 1/Angstrom, E0 in V/nm,
#        gamma dimensionless, lengths Angstrom, plot size inches.
# Hex colours may be quoted to avoid the '#' comment character.

# 1. Calculation tasks
#    calc: validate, bands, export_dressed, or field_scan alone
calc = bands export_dressed
calc_mode = standard        # fast | standard | rigorous
output_level = standard     # minimal | standard | debug
overwrite = false           # never overwrite existing results by default
resume = false              # reuse matching scan cache checkpoints
threads = 1                 # BLAS/OpenMP thread cap

# 2. Wannier files (auto-detected from seedname; explicit names override)
name = material
seedname = wannier90        # detects .win, _hr.dat, _centres.xyz,
                            # _wsvec.dat, .chk, .eig, .wout, .spn
root = .
# win = wannier90.win
# hr = wannier90_hr.dat
# centres = wannier90_centres.xyz
# wsvec = wannier90_wsvec.dat
# wout = wannier90.wout

# 3. System parameters and occupancy
num_occupied = REQUIRED     # occupied spinor bands in the Wannier model
fermi_ev = REQUIRED         # static Fermi level (eV), shared by all plots
# num_electrons = REQUIRED  # legacy alias for total cell electrons;
                            # for a spinor model, 1 electron = 1 band (no /2)

# 4. Light field: choose ONE of kA, gamma or E0 (consistency is checked)
polarization = circular     # linear | circular | elliptical
hw = 3.0 eV                 # photon energy hbar*omega (eV or meV)
kA = 0.05 1/Ang             # e*A0/hbar (single-axis peak)
# gamma = 0.15              # dimensionless: gamma = kA * a_ref
# E0 = 1.5 V/nm             # single-axis peak E0 = 10 * hw * kA
sign = 1                    # phi=sign*pi/2; A(t)=A0[e1 cos(wt)+e2 cos(wt+phi)], +k_hat propagation, facing beam: +1 right-handed
# ellipticity = 0.5         # A2/A1 for elliptical polarization
# phi = 1.5708 rad          # phase difference in radians (or phi_deg = 90)
# e1 = 1 0 0                # polarization plane basis vectors
# e2 = 0 1 0

# 5. k-path and k mesh (fractional coordinates; distance in 1/Angstrom)
kpath = G 0 0 0 ; X 0.5 0 0 ; S 0.5 0.5 0 ; Y 0 0.5 0 ; G 0 0 0
nk_seg = 40

# 6. Numerical solution
n_step = 150
m_sp = 8
pmax = 4
do_quasi = false            # Sambe vs time-evolution quasienergy check (expensive)
do_exact = false            # time-evolution vs van Vleck cross-check (expensive)

# 7. Plotting (PNG only, 600 dpi)
energy_reference = fermi    # fermi | vbm | absolute | custom
plot_emin = -1.0 eV
plot_emax = 1.0 eV
plot_width = 3.5
plot_height = 3.5
plot_fontsize = 14
plot_ticksize = 12
plot_linewidth = 1.1
plot_framewidth = 1.2
plot_static_color = black
plot_effective_color = "#C62828"
plot_dpi = 600
plot_legend = true
plot_title = false
# plot_mode = overlay       # static | effective | overlay | zoom | field_compare
# plot_ytick_step = 0.5     # vertical tick spacing in eV
# plot_fontfamily = Arial   # Arial with Liberation Sans / DejaVu Sans fallback

# 8. Field scan (calc = field_scan)
# scan_hw = 1.5, 3.0, 5.0
# scan_kA = 0.00:0.10:0.02
# scan_gamma = 0.1, 0.2     # dimensionless gamma = kA * a_ref
# scan_E0 = 1.0, 2.0       # use with scan_mode = fixed_E0 (x-axis is E0)
# E0 = 1.0 V/nm            # scalar E0 also works with scan_mode = fixed_E0
# scan_sign = -1, 1
# scan_polarization = circular, linear
# scan_ellipticity = 0.2, 0.8
# scan_phi_deg = 0, 90
# scan_mode = fixed_kA      # fixed_kA | fixed_E0
# scan_nk = 24 24 1
# refine_nk = 48 48 1
# candidate_gap = 0.02 eV
"""

HALDANE_INPUT = """# Self-contained public example: 2-band model on a square lattice.
# Generated by `floquet-soc example`; run with `floquet-soc` in this folder.
calc = bands export_dressed
name = haldane_qwz
seedname = wannier90
root = .
num_occupied = 1
fermi_ev = 0.0
polarization = circular
hw = 2.0 eV
kA = 0.2 1/Ang
# phi=sign*pi/2; propagation +k_hat (e1 x e2 = k_hat), facing beam: +1 right-handed, -1 left-handed
sign = 1
kpath = G 0 0 0 ; X 0.5 0 0 ; M 0.5 0.5 0 ; G 0 0 0
nk_seg = 15
calc_mode = standard
n_step = 180
m_sp = 4
pmax = 4
energy_reference = fermi
plot_emin = -3.0 eV
plot_emax = 3.0 eV
output_level = standard
"""


def haldane_hr(nw=2, m=1.0):
    """Return ``(Rlist, ndegen, H)`` for the two-band square-lattice model."""
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], complex)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], complex)
    # H(k) = (m - cos kx - cos ky) sz + sin kx sx + sin ky sy
    # H(R) = (1/N) sum_k H(k) e^{-2 pi i k.R}
    h0 = m * sz
    hxp = -0.5 * sz + (-0.5j) * sx   # e^{+i kx} coefficient
    hxm = -0.5 * sz + (0.5j) * sx    # e^{-i kx} coefficient
    hyp = -0.5 * sz + (-0.5j) * sy
    hym = -0.5 * sz + (0.5j) * sy
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0],
                  [0, 1, 0], [0, -1, 0]], int)
    H = np.array([h0, hxp, hxm, hyp, hym], complex)
    ndegen = np.ones(len(R), int)
    return R, ndegen, H


def write_haldane_example(outdir, *, overwrite=False, a=3.0):
    """Write the complete two-band square-lattice example into ``outdir``.

    Returns a dict with the written paths and the model dimensions.
    """
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=True)
    target = os.path.join(outdir, "floquet.in")
    if os.path.exists(target) and not overwrite:
        raise FileExistsError(
            f"{outdir} already contains floquet.in; pass overwrite=True or "
            f"choose a new directory")
    R, ndegen, H = haldane_hr()
    hr_path = os.path.join(outdir, "wannier90_hr.dat")
    write_hr(hr_path, 2, R, ndegen, H, decimals=15)
    win_path = os.path.join(outdir, "wannier90.win")
    win_text = (
        "num_wann = 2\n"
        "num_bands = 2\n"
        "spinors = .true.\n"
        "dis_win_min = -5.0\n"
        "dis_win_max = 5.0\n"
        "dis_froz_min = -2.0\n"
        "dis_froz_max = 2.0\n"
        "begin unit_cell_cart\nAngstrom\n"
        f"{a:.6f} 0.0 0.0\n0.0 {a:.6f} 0.0\n0.0 0.0 20.0\n"
        "end unit_cell_cart\n"
        "begin atoms_cart\nCartesian\n"
        "X 0.0 0.0 0.0\n"
        "end atoms_cart\n"
        "begin projections\nX: s\nend projections\n"
        "begin kpoints\n0.0 0.0 0.0\nend kpoints\n"
    )
    with open(win_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(win_text)
    cen_path = os.path.join(outdir, "wannier90_centres.xyz")
    with open(cen_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("2\nWannier centres (Angstrom)\n"
                     "X 0.0 0.0 0.0\nX 0.0 0.0 0.0\n")
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(HALDANE_INPUT)
    return dict(outdir=outdir, input_file=target, win=win_path, hr=hr_path,
                centres=cen_path, name=HALDANE_NAME,
                num_wann=2, num_electrons=1)


INIT_TEMPLATE = V040_MINIMAL_TEMPLATE


def write_init_template(outdir, *, overwrite=False, full=False):
    """Write a starter ``floquet.in`` template into ``outdir``."""
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "floquet.in")
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(
            f"{path} already exists; pass overwrite=True or choose another "
            f"directory")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(V040_FULL_TEMPLATE if full else V040_MINIMAL_TEMPLATE)
    return dict(path=path, outdir=outdir)


def write_full_template(outdir, *, overwrite=False):
    """Write the annotated full English template as ``floquet_full.in``."""
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "floquet_full.in")
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} already exists")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(V040_FULL_TEMPLATE)
    return dict(path=path, outdir=outdir)
