# -*- coding: utf-8 -*-
"""Shared pytest configuration for the public test suite.

External-data tests
-------------------
Part of the historical validation suite exercises external Wannier90
datasets (local DFT / Wannier90 runs) that are **not** distributed with the
public package (see ``docs/limitations.md``).  Those tests are marked
``external_data`` and skipped automatically when the external dataset is not
present next to the repository.  They are never silently dropped: the skip
reason is reported and ``pytest -m external_data`` lists them.
"""
from __future__ import annotations

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

#: Node-id prefixes of the tests that need an external Wannier90 dataset.
PRIVATE_DATA_PREFIXES = (
    "tests/test_stage_a.py::TestWannierInput",
    "tests/test_stage_a.py::TestSpinOperator",
    "tests/test_stage_a.py::TestDriveAndPeierls",
    "tests/test_stage_a.py::TestCLI::test_bands_and_status",
    "tests/test_stage_a.py::TestCLI::test_validate_spinor_test",
    "tests/test_stage_c.py::TestStageCCLI::test_soc_spinor_test",
    "tests/test_stage_d.py::TestConvergenceWorkflow::test_converge_spinor_test_small",
    "tests/test_spin_wannier.py::TestCheckpoint",
    "tests/test_spin_wannier.py::TestSpinorTestModelSpinTexture",
    "tests/test_mnosp_port.py::TestVanVleckCorrectionSign::"
    "test_vv_effective_hamiltonian_matches_magnus_reference",
    "tests/test_mnosp_port.py::TestVanVleckCorrectionSign::"
    "test_vv_hk_depends_on_drive_amplitude",
    "tests/test_stage_b.py::TestSpinorTestModelRegression",
    "tests/test_release_regressions.py::FakeSocSplittingTests::"
    "test_pt_system_has_no_spin_pair_rows_in_soc_output",
    "tests/test_release_regressions.py::PstGaugeDependenceTests::"
    "test_pt_pst_output_records_gauge_instability",
    "tests/test_ws_grid.py::TestWsTestModelWsSet",
    "tests/test_ws_grid.py::TestWsTestModelSpinOffgrid",
    "tests/test_ws_grid.py::TestSpinorTestModelEvenGridSpin",
    "tests/test_wsvec.py::TestWannierWSVec",
    "tests/test_wsvec.py::TestWSVecPhysicsConvention",
)


def _external_data_available() -> bool:
    """True when external-data configs/datasets are restored locally."""
    return (REPO / "configs" / "spinor_test.json").is_file()


def pytest_collection_modifyitems(config, items):
    if _external_data_available():
        return
    reason = ("requires an external Wannier90 dataset that is not "
              "distributed with the public package (docs/limitations.md)")
    for item in items:
        node = item.nodeid.replace("\\", "/")
        if any(node == p or node.startswith(p + "::")
               or node.startswith(p + "[") for p in PRIVATE_DATA_PREFIXES):
            item.add_marker(pytest.mark.external_data)
            item.add_marker(pytest.mark.skip(reason=reason))
