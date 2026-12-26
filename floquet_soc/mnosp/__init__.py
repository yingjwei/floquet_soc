# -*- coding: utf-8 -*-
"""Python port of Jian Zhou's ``mNOSP_NLOSimulPack`` (MATLAB).

The MATLAB package implements nonlinear-optical simulations from Wannier /
tight-binding models.  This subpackage reproduces its physics in Python and
connects it to the existing :mod:`floquet_soc` Wannier engine:

===================================  ==========================================
MATLAB                               Python
===================================  ==========================================
``generalized_bessel.m``             :mod:`~floquet_soc.mnosp.bessel`
``FloPhase_ave.m``                   ``bessel.floquet_phase_components``
``Magnus_Hk.m`` / ``Hk_TimeAve_v2.m``  :mod:`~floquet_soc.mnosp.van_vleck`
``Wan2Optics.m:buildHk``            ``kinematics.build_hk``
``calc_vmn/rmn_omn/wmn/rdk/Imn.m``  :mod:`~floquet_soc.mnosp.kinematics`
``delta_funct/PV_inverse/comm.m``    ``kinematics`` helpers
``find_FermiLevel.m``                ``fermi.find_fermi_level``
``band_gap*.m``                      :mod:`~floquet_soc.mnosp.fermi`
``ShiftCurrent.m`` / ``calc_nle_*``  :mod:`~floquet_soc.mnosp.responses`
``InjectCurrent.m`` / ``SHG_tensor``  :mod:`~floquet_soc.mnosp.responses`
``bpv_vgauge_voltage.m``            ``responses.bpv_voltage``
``OptSpintork_*.m`` / ``calc_sp``   :mod:`~floquet_soc.mnosp.spin_torque`
``getwanhr_layer.m``                ``layer.layer_projectors``
``BandEnk2Spectrum.m``              :mod:`~floquet_soc.mnosp.spectrum`
``k_mesh_BZ.m`` / ``k_path_highsym``:mod:`~floquet_soc.mnosp.kmesh`
===================================  ==========================================

The full mapping from the original MATLAB routines, the conventions that
differ from MATLAB, and the routines deliberately not ported are documented in
this module's docstring and in the docstrings of each submodule.

Attribution: if you use these functions, cite the works listed in the
upstream README (BPV, Floquet engineering, spin accumulations, orbitronics).
"""
from . import (bessel, fermi, kinematics, kmesh, layer, responses,
               spectrum, spin_torque, van_vleck)

__all__ = ["bessel", "fermi", "kinematics", "kmesh", "layer", "responses",
           "spectrum", "spin_torque", "van_vleck"]
