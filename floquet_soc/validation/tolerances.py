# -*- coding: utf-8 -*-
"""The tolerance registry: registered numbers plus their evidence.

Every entry of :data:`TOLERANCES` carries the repository file/report it came
from and the numbers behind it.  ``Tolerance.__post_init__`` refuses a
rationale that neither names a repository file (``.md``/``.py``/``.json``/
``docs/``) nor contains a number, so no value can be invented here: the
registry is the single auditable list of the tolerances the reports quote
(``docs/PHASE_A_ACCEPTANCE.md``, ``docs/reports/PT_KRAMERS_REPORT.md``,
``docs/reports/PT_INTERPOLATION_REPORT.md``,
``docs/reports/PHOTON_TRUNCATION_REPORT.md``, ``docs/STATUS_REGISTRY.md``,
``docs/NEW_MATERIAL_GUIDE.md`` and the benchmark sources).

``kind`` decides what a ``PASS`` may mean:

* ``acceptance`` -- a threshold someone can be held to, so a value inside it
  may be reported as ``PASS``;
* ``measured_ceiling`` -- the number *is* the measured result of the current
  data set (e.g. the 54.1 meV Pt band deviation); matching it proves "no
  regression", never independence, so :meth:`Tolerance.verdict` downgrades
  ``PASS`` to ``WARN``.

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
      current data set (e.g. the 54.1 meV Pt band deviation).  Being inside
      it only proves "no regression", never independence, so
      :meth:`verdict` downgrades ``PASS`` to ``WARN``.
    """

    key: str
    value: float
    direction: str
    unit: str = ""
    category: str = "数值"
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
        an independent validation (``docs/REQUIREMENTS_GAP_MATRIX.md``:
        WARN = 有实现有自洽但缺独立验证).
        """
        status = self.classify(value)
        if status == PASS and not self.is_pass_mark:
            return WARN
        return status

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------- tolerance registry
TOLERANCES: dict[str, Tolerance] = {
    # ---- DFT spin-texture cross validation (MoSSe 15x15x1) --------------
    "dft_energy_offset_meV": Tolerance(
        key="dft_energy_offset_meV", value=3.50, direction="abs<=",
        unit="meV", category="数据-环境", kind="acceptance",
        measured=-3.50,
        source="docs/PHASE_A_ACCEPTANCE.md §3；docs/REQUIREMENTS_GAP_MATRIX.md"
               " 行 “与 DFT 自旋交叉验证”",
        rationale=(
            "MoSSe 与 DFT 的常数能量零点差 −3.50 meV（docs/PHASE_A_ACCEPTANCE"
            ".md §3 “能量：DFT−Wannier 常数偏移 −3.50 meV”；docs/"
            "REQUIREMENTS_GAP_MATRIX.md 同记 −3.5 meV）。dft_spin.compare 先"
            "减掉整体平均再做残差统计，故本项只用于发现偏离零点约定的异常"
            "大偏移，3.50 meV 取实测值，不放大不缩小。"),
    ),
    "dft_energy_rms_meV": Tolerance(
        key="dft_energy_rms_meV", value=0.73, direction="<=",
        unit="meV", category="物理", kind="acceptance", measured=0.73,
        source="docs/PHASE_A_ACCEPTANCE.md §3",
        rationale=(
            "去偏移后的 DFT−Wannier 能量残差 RMS = 0.73 meV（docs/"
            "PHASE_A_ACCEPTANCE.md §3 “去偏移残差 RMS 0.73 meV”），阶段 A "
            "在此水平判定能量对照通过；作为回归上限使用，再放大即视为退化。"),
    ),
    "dft_spin_direction_rms": Tolerance(
        key="dft_spin_direction_rms", value=0.0082, direction="<=",
        unit="", category="物理", kind="acceptance", measured=0.0082,
        source="docs/PHASE_A_ACCEPTANCE.md §3",
        rationale=(
            "归一化自旋方向的 RMS 偏差 0.0082（docs/PHASE_A_ACCEPTANCE.md §3 "
            "“全网格方向：归一化 RMS 0.0082（劈裂 >50 meV）”）。方向量纲一，"
            "只在非简并点统计；该值是阶段 A 的方向 PASS 水平，不是可谈判的"
            "上限。"),
    ),
    "dft_spin_sz_corr": Tolerance(
        key="dft_spin_sz_corr", value=0.9991, direction=">=",
        unit="", category="物理", kind="acceptance", measured=0.9991,
        source="docs/PHASE_A_ACCEPTANCE.md §3；docs/REQUIREMENTS_GAP_MATRIX.md",
        rationale=(
            "Sz 分量相关系数 0.9991（docs/PHASE_A_ACCEPTANCE.md §3 “Sz 相关 "
            "0.9991（>5 meV）”；docs/REQUIREMENTS_GAP_MATRIX.md 同记 0.9991）。"
            "相关是对幅度归一化不敏感的判据，配合 DFT |S|≤0.78 的幅度 WARN "
            "一起使用。"),
    ),
    # ---- Kramers residual (Pt, WS/ndegen reconstruction) ----------------
    "kramers_offgrid_median_meV": Tolerance(
        key="kramers_offgrid_median_meV", value=1.0, direction="<=",
        unit="meV", category="数值", kind="acceptance", measured=0.43,
        source="docs/reports/PT_KRAMERS_REPORT.md；docs/reports/"
               "PT_ACCEPTANCE_REPORT.md Level 2",
        rationale=(
            "显式验收线来自 docs/reports/PT_KRAMERS_REPORT.md：“off-grid "
            "accepted at median <1 meV and max <10 meV”；实测 median "
            "0.43 meV（docs/reports/PT_ACCEPTANCE_REPORT.md Level 2）。数值上"
            "达标并不等于 PASS：缺官方 hr.dat 时该项仍按 W-07 保持 WARN。"),
    ),
    "kramers_offgrid_max_meV": Tolerance(
        key="kramers_offgrid_max_meV", value=10.0, direction="<=",
        unit="meV", category="数值", kind="acceptance", measured=4.54,
        source="docs/reports/PT_KRAMERS_REPORT.md；docs/reports/"
               "PT_ACCEPTANCE_REPORT.md Level 2",
        rationale=(
            "docs/reports/PT_KRAMERS_REPORT.md 的截断判据：max <10 meV，"
            "理由是同报告给出的目标 SOC 尺度 ~50 meV，截断残差低于该尺度才"
            "不会伪造 meV 级 SOC 劈裂；实测 max 4.54 meV（PT_ACCEPTANCE_"
            "REPORT.md Level 2）。"),
    ),
    # ---- band interpolation vs Pt_band.dat ------------------------------
    "band_interp_median_meV": Tolerance(
        key="band_interp_median_meV", value=54.1, direction="<=",
        unit="meV", category="数据-环境", kind="measured_ceiling",
        measured=54.1,
        source="docs/reports/PT_INTERPOLATION_REPORT.md（WS n1 行 54.13 meV）"
               "；docs/STATUS_REGISTRY.md W-11",
        rationale=(
            "index-aligned 593 点中位偏差 54.13 meV（docs/reports/"
            "PT_INTERPOLATION_REPORT.md 插值约定表；docs/STATUS_REGISTRY.md "
            "W-11 记 median 54.1 meV）。这是**回归上限**而非验收线：报告明确"
            "“None of the HR-only reconstructions reproduces Pt_band.dat”，"
            "PASS 需要官方 hr.dat 对照，当前该维度只能是 WARN。"),
    ),
    "band_interp_max_meV": Tolerance(
        key="band_interp_max_meV", value=1141.8, direction="<=",
        unit="meV", category="数据-环境", kind="measured_ceiling",
        measured=1141.8,
        source="docs/reports/PT_INTERPOLATION_REPORT.md；docs/STATUS_REGISTRY"
               ".md W-11",
        rationale=(
            "同一参考对比的最大偏差 1141.8 meV（docs/reports/"
            "PT_INTERPOLATION_REPORT.md 表；docs/STATUS_REGISTRY.md W-11 记 "
            "max 1141.8 meV）。单点最大值说明 index 对齐下有隐藏离群，"
            "禁止用 nearest-band 指标把它藏掉（W-11/H-PASS-01 已撤回旧 PASS）。"),
    ),
    # ---- numerical floors ------------------------------------------------
    "unitarity": Tolerance(
        key="unitarity", value=1e-12, direction="<=",
        unit="", category="数值", kind="acceptance", measured=3.6e-14,
        source="docs/PHASE_B_ACCEPTANCE.md；docs/"
               "SCAN_THREE_MATERIALS_2026-10-26.md；tests/test_spin_wannier.py",
        rationale=(
            "演化算符 unitarity 误差：MoSSe 3.6e−14（docs/"
            "PHASE_B_ACCEPTANCE.md）、三材料复核 ≤4e−13（docs/"
            "SCAN_THREE_MATERIALS_2026-10-26.md）、既有测试只要求 1e-8"
            "（tests/test_spin_wannier.py::test_checkpoint_unitarity）。"
            "1e-12 给予双精度矩阵乘两个量级的余量，比 1e-8 严格得多。"),
    ),
    "hermiticity": Tolerance(
        key="hermiticity", value=1e-10, direction="<=",
        unit="eV", category="数值", kind="acceptance", measured=1.8e-14,
        source="floquet_soc/benchmarks/pt.py；docs/NEW_MATERIAL_GUIDE.md §2.3",
        rationale=(
            "离网格厄米性判据 max|H−H†| < 1e-10 eV，写在 "
            "floquet_soc/benchmarks/pt.py 的 pt_hermiticity_offgrid 与 docs/"
            "NEW_MATERIAL_GUIDE.md §2 第 3 条；实测 1.8e−14 eV（docs/reports/"
            "PT_ACCEPTANCE_REPORT.md Level 1）。"),
    ),
    "spin_sum_rule": Tolerance(
        key="spin_sum_rule", value=0.05, direction="abs<=",
        unit="Pauli^2", category="物理", kind="acceptance", measured=None,
        source="floquet_soc/benchmarks/mat_c_spin.py；docs/STATUS_REGISTRY.md "
               "W-01/W-02",
        rationale=(
            "eig(ΣS²) 必须回到 3（正交完备基）。floquet_soc/benchmarks/"
            "mat_c_spin.py 用 |eig−3| < 0.05 作为实现层判据；但 docs/"
            "STATUS_REGISTRY.md 的 W-01/W-02 记录实测下界 0.719（MAT_C）与 "
            "0.333（Pt），那是 Wannier 窗/赝波函数缺自旋权重（物理+数据），"
            "只能判 WARN，不得靠放宽容差转 PASS。"),
    ),
    "photon_deficit": Tolerance(
        key="photon_deficit", value=1e-3, direction="<=",
        unit="", category="数值", kind="acceptance", measured=3.9e-14,
        source="docs/reports/PHOTON_TRUNCATION_REPORT.md；docs/"
               "NEW_MATERIAL_GUIDE.md §4/§6；docs/STATUS_REGISTRY.md U-01",
        rationale=(
            "逐态光子权重亏损 D_i = 1 − Σ_m w_i(m) 必须 < 1e-3，见 docs/"
            "reports/PHOTON_TRUNCATION_REPORT.md 与 docs/NEW_MATERIAL_GUIDE.md"
            " §4；m_sp=16 时 max D_i = 1.00（2 个态超限，docs/STATUS_"
            "REGISTRY.md U-01），m_sp=32/48 时 3.9e−14。"),
    ),
    "checkpoint_hamiltonian_meV": Tolerance(
        key="checkpoint_hamiltonian_meV", value=1.0, direction="<=",
        unit="meV", category="数值", kind="acceptance", measured=0.00973,
        source="docs/NEW_MATERIAL_GUIDE.md §2.2；floquet_soc/benchmarks/pt.py",
        rationale=(
            "on-mesh 回代判据 checkpoint_hamiltonian_consistency < 1e-3 eV = "
            "1 meV（docs/NEW_MATERIAL_GUIDE.md §2 第 2 条；floquet_soc/"
            "benchmarks/pt.py 打印 “tol 0.001 eV”）；实测 MAT_C 9.73e−06 eV = "
            "0.0097 meV（outputs 中 report.json 的 checkpoint_hamiltonian_"
            "consistency 行）。"),
    ),
    "pauli_bound": Tolerance(
        key="pauli_bound", value=1e-3, direction="<=",
        unit="", category="物理", kind="acceptance", measured=None,
        source="floquet_soc/core/spin_operator.py::validate_spin_matrices",
        rationale=(
            "自旋矩阵本征值必须落在 [−1, 1]：floquet_soc/core/spin_operator.py"
            " 的 spin_eigenvalue_bound 用 1e-3 的数值余量（−1−1e-3 … "
            "1+1e-3），同一处 spin_diagonal_polarization_bound 也用它。"),
    ),
    "pst_axis_dot": Tolerance(
        key="pst_axis_dot", value=0.99, direction=">=",
        unit="", category="物理", kind="acceptance", measured=0.998,
        source="docs/NEW_MATERIAL_GUIDE.md §5；docs/reports/"
               "PT_ACCEPTANCE_REPORT.md Level 2",
        rationale=(
            "PST 规范判据：随机 U(2) 测试下主轴点积 axis dot < 0.99 判 "
            "WARN/NOT_APPLICABLE（docs/NEW_MATERIAL_GUIDE.md §5）；MAT_C 实测 "
            "0.998（docs/reports/PT_ACCEPTANCE_REPORT.md Level 2）。"),
    ),
    "pst_collinearity_spread": Tolerance(
        key="pst_collinearity_spread", value=1e-2, direction="<=",
        unit="", category="物理", kind="acceptance", measured=0.038,
        source="docs/NEW_MATERIAL_GUIDE.md §5；docs/reports/"
               "PT_ACCEPTANCE_REPORT.md Level 2",
        rationale=(
            "同一判据的第二条：collinearity spread >1e-2 判 WARN/NOT_"
            "APPLICABLE（docs/NEW_MATERIAL_GUIDE.md §5）；MAT_C 实测 spread "
            "0.038 → WARN（docs/reports/PT_ACCEPTANCE_REPORT.md Level 2）。"
            "实测超限是近似 Ising 物理，不是数值缺陷。"),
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
