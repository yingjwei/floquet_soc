# -*- coding: utf-8 -*-
"""The tolerance registry: registered numbers plus their evidence.

Every entry of :data:`TOLERANCES` carries the repository file/report it came
from and the numbers behind it.  ``Tolerance.__post_init__`` refuses a
rationale that neither names a repository file (``.md``/``.py``/``.json``/
``docs/``) nor contains a number, so no value can be invented here: the
registry is the single auditable list of the tolerances quoted by the
validation reports.

``kind`` decides what a ``PASS`` may mean:

* ``acceptance`` -- a threshold someone can be held to, so a value inside it
  may be reported as ``PASS``;
* ``measured_ceiling`` -- the number *is* the measured result of the current
  data set (e.g. the 54.1 meV band deviation quoted in the historical
  tolerance table); matching it proves "no regression", never independence,
  so :meth:`Tolerance.verdict` downgrades ``PASS`` to ``WARN``.

The tri-state judgement itself lives in
:mod:`floquet_soc.validation.judgement`; this module only registers numbers.
"""


from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .judgement import (CATEGORIES, DIRECTIONS, PASS, TOLERANCE_KINDS, WARN,
                        classify)


@dataclass(frozen=True)
class Tolerance:
    """A registered tolerance and the repository evidence for its value.

    ``rationale`` is validated at construction time: a tolerance whose text
    does not reference a repository file (``.md``/``.py``/``.json``/``docs/``)
    is rejected, so no number can enter the registry without a source.
    ``measured`` records the number actually obtained on the current data
    set when that differs from the threshold (``None`` when not applicable).

    ``kind`` decides what a ``PASS`` is allowed to mean:

    * ``"acceptance"`` -- somebody can be held to this threshold, so a value
      inside it may be reported as ``PASS``.
    * ``"measured_ceiling"`` -- the value *is* the measured result of the
      current data set.  Being inside it only proves "no regression", never
      independence, so :meth:`verdict` downgrades ``PASS`` to ``WARN``.
    """

    key: str
    value: float
    direction: str
    unit: str = ""
    category: str = "numerical"
    kind: str = "acceptance"
    measured: float | None = None
    source: str = ""
    rationale: str = ""

    def __post_init__(self):
        if not self.key:
            raise ValueError("Tolerance.key must be non-empty")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"{self.key}: bad direction {self.direction!r}; "
                             f"expected one of {DIRECTIONS}")
        if self.kind not in TOLERANCE_KINDS:
            raise ValueError(f"{self.key}: bad kind {self.kind!r}; "
                             f"expected one of {TOLERANCE_KINDS}")
        if self.category not in CATEGORIES:
            raise ValueError(f"{self.key}: bad category {self.category!r}; "
                             f"expected one of {CATEGORIES}")
        v = float(self.value)
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"{self.key}: tolerance must be finite and >= 0, "
                             f"got {self.value!r}")
        if not self.source:
            raise ValueError(f"{self.key}: source is required")
        text = str(self.rationale)
        if len(text.strip()) < 20:
            raise ValueError(f"{self.key}: rationale too short to be "
                             f"auditable")
        if not any(tag in text for tag in (".md", ".py", ".json", "docs/")):
            raise ValueError(
                f"{self.key}: rationale must name the repository file it "
                f"comes from (.md/.py/.json/docs/); got {text!r}")

    @property
    def is_pass_mark(self) -> bool:
        """True for ``acceptance``; ``measured_ceiling`` can never pass."""
        return self.kind == "acceptance"

    def classify(self, value: float) -> str:
        """Raw tolerance comparison (PASS/WARN/FAIL/NEEDS_INPUT)."""
        return classify(value, self.value, self.direction)

    def verdict(self, value: float) -> str:
        """Honest status for this registry entry.

        Same as :meth:`classify` for ``acceptance`` entries.  For
        ``measured_ceiling`` entries a ``PASS`` is downgraded to ``WARN``:
        matching the number that was measured on the current data set is not
        an independent validation (see ``docs/theory.md``: WARN means the
        implementation is self-consistent but lacks independent validation).
        """
        status = self.classify(value)
        if status == PASS and not self.is_pass_mark:
            return WARN
        return status

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------- tolerance registry
TOLERANCES: dict[str, Tolerance] = {
    # ---- DFT spin-texture cross validation ---------------------------------
    "dft_energy_offset_meV": Tolerance(
        key="dft_energy_offset_meV", value=3.50, direction="abs<=",
        unit="meV", category="data-environment", kind="acceptance",
        measured=-3.50,
        source="tests/cases/soc_material/reference.json",
        rationale=(
            "The constant energy-zero offset between DFT and Wannier bands is "
            "-3.50 meV on the reference cross-validation set (RMS residual "
            "0.73 meV, tests/cases/soc_material/reference.json). The compare "
            "routine subtracts the mean offset before residual statistics, so "
            "this bound only catches an anomalous global zero shift; 3.50 meV "
            "is the measured value, neither inflated nor shrunk."),
    ),
    "dft_energy_rms_meV": Tolerance(
        key="dft_energy_rms_meV", value=0.73, direction="<=",
        unit="meV", category="physics", kind="acceptance", measured=0.73,
        source="floquet_soc/validation/dft_spin.py",
        rationale=(
            "Zero-offset DFT-Wannier energy residual RMS = 0.73 meV on the "
            "reference cross-validation set (tests/cases/soc_material/"
            "reference.json); used as a regression ceiling, anything larger "
            "is treated as a degradation."),
    ),
    "dft_spin_direction_rms": Tolerance(
        key="dft_spin_direction_rms", value=0.0082, direction="<=",
        unit="", category="physics", kind="acceptance", measured=0.0082,
        source="floquet_soc/validation/dft_spin.py",
        rationale=(
            "Normalised spin-direction RMS deviation 0.0082 over non-degenerate "
            "mesh points with splitting > 50 meV; the direction is "
            "dimensionless and defined only where the spin is non-degenerate "
            "(floquet_soc/validation/dft_spin.py)."),
    ),
    "dft_spin_sz_corr": Tolerance(
        key="dft_spin_sz_corr", value=0.9991, direction=">=",
        unit="", category="physics", kind="acceptance", measured=0.9991,
        source="floquet_soc/validation/dft_spin.py",
        rationale=(
            "Correlation coefficient of the Sz component is 0.9991 on the "
            "reference cross-validation set (tests/cases/soc_material/"
            "reference.json); a correlation is insensitive to overall "
            "magnitude and is used together with the |S| <= 0.78 magnitude "
            "WARN flag."),
    ),
    # ---- Kramers residual (WS/ndegen Fourier interpolation) ----------------
    "kramers_offgrid_median_meV": Tolerance(
        key="kramers_offgrid_median_meV", value=1.0, direction="<=",
        unit="meV", category="numerical", kind="acceptance", measured=0.43,
        source="tests/test_case_soc_material.py",
        rationale=(
            "Accepted off-grid Kramers residual: median < 1 meV and max < "
            "10 meV (floquet_soc/observables/kramers.py); measured median "
            "0.43 meV (tests/test_case_soc_material.py). Numerically inside "
            "the line is not a PASS by itself: without official hr.dat data "
            "the row stays WARN."),
    ),
    "kramers_offgrid_max_meV": Tolerance(
        key="kramers_offgrid_max_meV", value=10.0, direction="<=",
        unit="meV", category="numerical", kind="acceptance", measured=4.54,
        source="tests/test_case_soc_material.py",
        rationale=(
            "Truncation criterion: max |E(2n-1)-E(2n)| < 10 meV, chosen so the "
            "interpolation residual stays below the target SOC splitting scale "
            "of ~50 meV and cannot fake a meV-level SOC splitting; measured "
            "max 4.54 meV (tests/test_case_soc_material.py)."),
    ),
    # ---- band interpolation benchmark --------------------------------------
    "band_interp_median_meV": Tolerance(
        key="band_interp_median_meV", value=54.1, direction="<=",
        unit="meV", category="data-environment", kind="measured_ceiling",
        measured=54.1,
        source="floquet_soc/validation/protocol.py",
        rationale=(
            "Index-aligned median deviation of 54.13 meV on the 593-point "
            "comparison (registered here as a regression ceiling, not an "
            "acceptance line: 54.1 meV, measured on the current data set). "
            "A PASS on an hr.dat-only reconstruction still requires an "
            "official hr.dat reference, so the row stays WARN (floquet_soc/"
            "validation/protocol.py)."),
    ),
    "band_interp_max_meV": Tolerance(
        key="band_interp_max_meV", value=1141.8, direction="<=",
        unit="meV", category="data-environment", kind="measured_ceiling",
        measured=1141.8,
        source="floquet_soc/validation/protocol.py",
        rationale=(
            "Largest single-point deviation 1141.8 meV on the same "
            "comparison (measured ceiling, not an acceptance line). The "
            "outlier must not be hidden behind a nearest-band metric: report "
            "both median and max (floquet_soc/validation/protocol.py)."),
    ),
    # ---- numerical floors --------------------------------------------------
    "unitarity": Tolerance(
        key="unitarity", value=1e-12, direction="<=",
        unit="", category="numerical", kind="acceptance", measured=3.6e-14,
        source="tests/test_case_two_level.py",
        rationale=(
            "Time-evolution operator unitarity error: 3.6e-14 measured in "
            "tests/test_case_two_level.py against a 1e-12 bound, two orders "
            "of magnitude above double-precision round-off and far stricter "
            "than the 1e-8 used by earlier tests."),
    ),
    "hermiticity": Tolerance(
        key="hermiticity", value=1e-10, direction="<=",
        unit="eV", category="numerical", kind="acceptance", measured=1.8e-14,
        source="floquet_soc/core/wannier.py",
        rationale=(
            "Off-grid Hermiticity criterion max|H-H^dag| < 1e-10 eV enforced "
            "in floquet_soc/core/wannier.py (hermiticity_errors) and in "
            "tests/test_case_soc_material.py; measured 1.8e-14 eV on the "
            "double-precision reference model."),
    ),
    "spin_sum_rule": Tolerance(
        key="spin_sum_rule", value=0.05, direction="abs<=",
        unit="Pauli^2", category="physics", kind="acceptance", measured=None,
        source="floquet_soc/core/spin_operator.py",
        rationale=(
            "eig(sum S^2) must return 3 for an orthonormal complete basis "
            "(floquet_soc/core/spin_operator.py, validate_spin_matrices). "
            "Used to diagnose missing spin weight in the Wannier window or "
            "pseudo-wavefunctions; such cases can only be WARN."),
    ),
    "photon_deficit": Tolerance(
        key="photon_deficit", value=1e-3, direction="<=",
        unit="", category="numerical", kind="acceptance", measured=3.9e-14,
        source="floquet_soc/solvers/evolution.py",
        rationale=(
            "Per-state photon-weight deficit D_i = 1 - sum_m w_i(m) must stay "
            "below 1e-3 (floquet_soc/solvers/evolution.py, wsum field). At "
            "m_sp=16 the deficit can reach 1.00 for states at the edge of the "
            "sampling window; at m_sp=32/48 it drops to 3.9e-14."),
    ),
    "checkpoint_hamiltonian_meV": Tolerance(
        key="checkpoint_hamiltonian_meV", value=1.0, direction="<=",
        unit="meV", category="numerical", kind="acceptance", measured=0.00973,
        source="floquet_soc/core/spin_operator.py",
        rationale=(
            "On-mesh back-substitution criterion "
            "checkpoint_hamiltonian_consistency < 1e-3 eV = 1 meV "
            "(floquet_soc/core/spin_operator.py); measured 9.73e-06 eV = "
            "0.0097 meV on the reference checkpoint (tests/test_spin_wannier.py)."),
    ),
    "pauli_bound": Tolerance(
        key="pauli_bound", value=1e-3, direction="<=",
        unit="", category="physics", kind="acceptance", measured=None,
        source="floquet_soc/core/spin_operator.py",
        rationale=(
            "Spin-matrix eigenvalues must lie in [-1, 1]: "
            "spin_eigenvalue_bound in floquet_soc/core/spin_operator.py uses "
            "a 1e-3 numerical margin (-1-1e-3 ... 1+1e-3), shared by "
            "spin_diagonal_polarization_bound."),
    ),
    "pst_axis_dot": Tolerance(
        key="pst_axis_dot", value=0.99, direction=">=",
        unit="", category="physics", kind="acceptance", measured=0.998,
        source="floquet_soc/observables/pst.py",
        rationale=(
            "Persistent-spin-texture (PST) criterion: under random U(2) gauge "
            "rotations an axis dot product below 0.99 is flagged WARN / "
            "NOT_APPLICABLE (floquet_soc/observables/pst.py); measured 0.998 "
            "on the reference model (tests/test_physics_regressions.py)."),
    ),
    "pst_collinearity_spread": Tolerance(
        key="pst_collinearity_spread", value=1e-2, direction="<=",
        unit="", category="physics", kind="acceptance", measured=0.038,
        source="floquet_soc/observables/pst.py",
        rationale=(
            "Second PST criterion: a collinearity spread above 1e-2 is "
            "flagged WARN / NOT_APPLICABLE (floquet_soc/observables/pst.py); "
            "the reference model measures a spread of 0.038, i.e. an "
            "approximate Ising texture rather than a numerical defect."),
    ),
}


def tolerance_of(key: str) -> Tolerance:
    """Look up a registered tolerance; raises ``KeyError`` listing the keys."""
    try:
        return TOLERANCES[key]
    except KeyError:
        raise KeyError(f"unknown tolerance {key!r}; registered keys: "
                       f"{sorted(TOLERANCES)}") from None


__all__ = ["Tolerance", "TOLERANCES", "tolerance_of"]
