# 物理一致性整改报告（2026-12-24）

> **2026-12-25 更正：** 本报告中 BiSb 的 `右手 C=−2 / 左手 C=+2` 及“手性与论文相反”来自
> `reproduce_prb109_125101.py` 的手性标签映射错误。按论文 Eq.(11)，右手 η=−1 对应
> `Drive(sign=+1)`；修标签后 A_F=0.6 为右手 C=+2、左手 C=−2（符号与论文一致，幅值 2 vs 1）。
> 另补充：van Vleck 全 BZ 闭隙在 A_F≈0.44 与 0.54–0.55（不是 0.5），|C|=1 仅存在于窄区间
> 0.47–0.58 且 0.59 起为 |C|=2。详见 `docs/ROUND2_REPORT_2026-12-25.md`。

对应外部审查提出的 7 项整改（Floquet 物理一致性 / 文献复现 / 光照后 Wannier
哈密顿量可回读导出 / 拓扑准入 / 工程收尾）。本报告列出真实产物、基线对比、
首个失败点、未验证项与恢复方式；**所有状态词都按实测结果给出，未通过的项
不标 PASS**。

## 1　分项判定（一页结论）

| 维度 | 判定 | 依据 |
|---|---|---|
| 代码一致性 | **PASS**（参考矩阵级） | `tests/reference/floquet_reference.py --dump` 与生产实现逐矩阵比较：Fourier 分量、van Vleck 一阶、Sambe 矩阵、演化 U(T)、m=0 态自旋极化全部 ≤1e-12（解析旋转模型 + 合成 Wannier 模型）；`effective_real_space` 卷积对暴力卷积 <1e-12；零场回归 0.0 eV。 |
| 文献复现（BiSb, PRB 109, 125101, 2024） | **FAIL**（部分） | 静态 Γ 直接隙 0.3950 eV vs 论文 0.37 eV（PASS，+6.8%）；A_F 0.4–0.6 路径最小隙被压到 0.011–0.045 eV（临界点量级 PASS/WARN）；**ħω=8 eV、A_F=0.6 的 van Vleck 有效模型给出右手 `C=-2`、左手 `C=+2`（nk=15/21/31 一致，nq=1/2/3 一致），论文为 ±1 且手性符号相反 → `reference_diff.csv` 标 FAIL**，未调参。 |
| 有效模型适用性 | **静态 PASS；驱动区 UNCONVERGED** | `topology_admission.py`：静态 18×18 vs 36×36 全项通过（FHS 链路最小奇异值 0.76→0.86，C=0）；A_F=0.5 粗/细网格 C=0→+1、SV 0.111→0.174；A_F=0.6 SV 0.19→0.63、直接隙 0.062→0.020 eV，直接隙网格不稳定。一阶 van Vleck 在 ħω=8 eV / 隙→0 的边界不满足准入条件，故该参数区的 Chern 不能作为结论。 |
| 文件可用性 | **PASS（合成模型端到端）；wt.in NOT_VALIDATED** | `export_dressed` 端到端 14 个产物；独立读者（`read_hr`）在 24 个固定种子随机离网格点 + 路径节点 + Γ 共 30 点重建 H(k)：最大矩阵元差 1.78e-14 eV、谱差 2.42e-14 eV、厄米残差 4.44e-15 eV、零场回归 0.0 eV、`ndegen` 全 1、`decimals=15`、复值保留。达到小模型目标 1e-10 eV 与真实导出初始目标 1e-6 eV。`wt.in` 缺 spn/chk 未实跑 WannierTools，标 `NOT_VALIDATED`；不伪造 `.chk/.spn/.amn/.mmn`。 |
| 拓扑结论 | **FAIL / UNCONVERGED（不发布）** | 当前代码 + 当前数据集下 BiSb 后阈值 Chern 与论文不符且准入未过；历史「γ=0.10、W=0.8 eV、576 点、C=−13」**未能复现**（当前同参数 C=−1、每 k 至少 23 个 m=0 候选、0 警告），记为 `NO_ANOMALY_REPRODUCED (NEEDS_INPUT for exact historical dataset/config)`。 |

## 2　基线保全与恢复

- 基线 HEAD：`fe528aa`（v0.1.6-rc1，工作树版本号 0.2.0-rc1，含此前未提交工作）。
- 恢复标签：`pre-remediation-2026-12-24` → `fe528aa`；`worktree-snapshot-2026-12-24`
  → 整改前工作树快照对象（`git stash create` 生成，不动工作树/index）。
- 仓外备份：`D:/Floquet/_backup_floquet_soc_20261224/`（296 文件 / 63,584,411 B；
  `untracked/` 235、`ignored_key/` 61；含 `MANIFEST.sha256`、`SUMMARY.json`、
  `RESTORE.md`；未含 `outputs/`、`wannier90-test/`、`benchmarks_data/_upstream/`、
  `build/`、`dist/`，这些保留原位未删未搬）。
- 全程未使用 `git reset --hard` / `git clean` / `git stash push` / `git add .`；
  没有删除或搬走任何原始数据、历史输出或教学资产；目录迁移只出了只读清单
  `docs/MIGRATION_DRYRUN_2026-12-24.md`（80 项，含来源/大小/引用/哈希/目标/回退）。
- 回退：`git checkout pre-remediation-2026-12-24 -- <path>`；未跟踪文件按
  `MANIFEST.sha256` 从备份目录复制回原路径并 `sha256sum -c` 校验。

## 3　最短可复制 Windows 命令（cmd.exe）

```bat
cd /d D:\Floquet\floquet_soc
set PY=C:\Users\15756\.workbuddy\binaries\python\envs\default\Scripts\python.exe
set PYTHONPATH=D:\Floquet\floquet_soc
REM 1) CLI 与测试
%PY% -m floquet_soc --help
%PY% -m pytest -q
REM 2) 输入校验 + 静态/开光能带（零场与开光同一入口）
%PY% -m floquet_soc validate --config configs\bisb_prb109.json --outdir outputs\BiSb\validate_2026-12-24
%PY% -m floquet_soc bands --config configs\bisb_prb109.json
%PY% -m floquet_soc floquet_bands --config configs\bisb_prb109.json --hw 8.0 --gamma 0.0
REM 3) 光照后 Wannier 模型导出 + 回读（产物自带 validation.json / convergence.json / wt.in）
%PY% -m floquet_soc export_dressed --config configs\mos2_1tp.json --outdir outputs\MoS2-1Tp\export_2026-12-24
REM 4) BiSb PRB 109,125101 复现（约 141 s，产物含 reference_manifest/diff）
%PY% tools\reproduce_prb109_125101.py --config configs\bisb_prb109.json --outdir outputs\BiSb\paper_repro_2026-12-24 --nk 21 --nk-list 15,21,31 --nq 2
REM 5) MAT_B / MAT_D / 全材料静态隙（每次独立 run-id，拒绝覆盖非空目录）
%PY% floquet_mat_b.py --config configs\mat_b.json --run-id <run_id>
%PY% floquet_mat_d.py --config configs\mat_d.json --run-id <run_id>
%PY% scan_all_gaps.py --out outputs\MAT_B\scan_all_gaps_2026-12-24.json
```

`export_dressed` 的 `effective_hr.dat` 由独立读者回读生成的 `bands_effective.dat/png`
与直接 k 空间 `H_p(k)` 比较结果写在 `validation.json`；`bands_quasi.dat/png`
单独由时间演化生成。图样式只走只读基线
`C:/Users/15756/WorkBuddy/2026-12-14-00-35-54/plot_style/plot_style.py`
（`apply_style/tokens/save_png`，**仅 PNG**）。

## 4　基线 vs 修复后偏差表

| 项目 | 修复前 / 基线 | 修复后 | 备注 |
|---|---|---|---|
| 全量测试 | 449 passed / 4 skipped / 0 failed（采集 453） | 481 passed / 4 skipped / 0 failed（采集 485） | 基线日志 `outputs/_baseline_2026-12-24/pytest_baseline.txt`；修复后 `pytest_after_full.txt` |
| van Vleck 一阶 | `mnosp/van_vleck.py` 用 `[H_-q,H_q]/(qħω)`（MATLAB 时间相位约定） | `[H_q,H_-q]/(qħω)`（`van_vleck.py:82`），与 `solvers/effective.py`、参考逐矩阵一致 | 两次序给出不同矩阵；测试 `tests/test_mnosp_port.py:308-311` 锁定正确项并拒绝反向 |
| 旧 MAT_B 相位 η 换算 | 把 η 当 γ：η=0.20 → E_peak 0.2308 V/nm | γ=2πη：a=12.99727708 Å、ħω=1.5 eV、η=0.20 → γ=1.256637、E_peak **1.4502696 V/nm** | 单一真源 `drives/peierls.py:46,70,143`；旧公式漏 2π |
| BiSb 静态 Γ 直接隙 | 旧数据集 `D:/Floquet/test`：0.095 eV | 新数据集 `D:/Floquet/test/test`（26 WF、10 占据）：**0.395045 eV**（路径最小 0.392935） | 论文 0.37 eV → PASS；数据集选择记录在 `configs/bisb_prb109.json` notes |
| BiSb 路径最小隙 vs A_F（右手，nq=2） | — | 0.0→0.3929、0.4→0.0401、0.5→0.0446、0.55→0.0111、0.6→0.0199 eV | 临界区“接近闭合”，未见严格 0；A_F=0.5 Γ 隙 0.1745 eV |
| BiSb 后阈值 Chern（A_F=0.6） | 论文：右手 +1 / 左手 −1 | 右手 **−2**、左手 **+2**（nk=15/21/31，nq=1/2/3） | `reference_diff.csv` 两行均 FAIL；不调参 |
| 历史 −13 算例（γ=0.10，W=0.8 eV，24×24=576 k，n_harm=2） | 审计文档记载 C=−13 | **C=−1**；每 k m=0 权重≥0.5 的候选最少 23 个（≥n_occ=10）；0 个 k 触发 `TopologyWarning`；van Vleck nq=1 给 C=4e-16 | `outputs/BiSb/historical_case_gamma0.10_hw0.8_2026-12-24.json`；`NO_ANOMALY_REPRODUCED (NEEDS_INPUT)` |
| MAT_B 静态隙 | 旧脚本 0.1137 meV（带对 398/399）等混杂 | 21×21 网格最小 0.36825 eV @ (0.0476,0)；Γ 隙 0.36977 eV（vbm −2.77358 / cbm −2.40381） | `outputs/MAT_B/remediation_2026-12-24/summary.json` |
| MAT_B 开光（η 0→0.22，E_peak 0→1.595 V/nm） | 旧图损伤阈值被当作普适常量 | 边界隙 369.77→356.17 (s=+1)/356.01 (s=−1) meV；热点 (0,0.30,0) 隙 0.1137→20.97 meV | 仅作方法边界记录；ħω=1.5 eV 远小于带宽，van Vleck 高频条件不满足 |
| MAT_D 静态隙 | 旧脚本 centre 从 MAT_A 导入 | 104 WF、56 占据，15×15 最小 71.40 meV @ (0,0.1333) | η≥0.15 时隙跳至 1.46 eV、k 点跳变，数值未验证（见 §9） |
| `scan_all_gaps` | 各脚本分头硬编码 | MAT_B 368.25 meV @ (0.091,0)；MAT_D 73.06 meV @ (0,0.091)；MAT_B2/MAT_B3/MAT_B4/MAT_B5/MAT_B6 **MISSING** | `outputs/MAT_B/scan_all_gaps_2026-12-24.json` |

## 5　首个失败函数与行号

接入参考基准后的第一个失败断言（按测试文件字母序最先执行到的失效项）：

- 测试：`tests/test_floquet_reference.py::TestRotatingModelAgainstReference::test_van_vleck_matrix_matches_reference`
  第 **178** 行（逐矩阵比较参考 `floquet_reference.py` 的 van Vleck 一阶矩阵）。
- 生产缺陷：`floquet_soc/mnosp/van_vleck.py` 第 **82** 行，原为
  `(hp[-q] @ hp[q] - hp[q] @ hp[-q]) / (q * hw)`，即 `[H_-q,H_q]`；修正为
  `(hp[q] @ hp[-q] - hp[-q] @ hp[q]) / (q * drive.hw)`。
- 锁定守卫：`tests/test_mnosp_port.py::TestVanVleckPort::test_van_vleck_is_hermitian_and_matches_first_order_commutator`
  第 **276** 行（期望项第 308 行、反向次序拒绝第 310–311 行）。
- 同批接入参考时其余被逐项钉死的差异（同一根因族）：广义 Bessel 约定（`1/T ∫ e^{iA(t)·d}` 与
  `i^p J_p` 符号）、Fourier 分量 `exp(−iqωt)` 投影、Sambe 需 `2M` 分量、`R @ k`
  分数坐标、单键合成模型一阶对易子恒零导致无法判别次序（改用双键/旋转模型）。

## 6　代码修改清单（按提示词 §1–§5）

- §2 定义锁定：`drives/peierls.py` 新增 `gamma_from_phase_eta`、`Drive.q0/e_peak`、实际键
  Bessel 尾权重 `truncation_residual_actual`、`drive_from_cfg`；`core/model_factory.py`
  `kpath_from_cfg`；非正交晶格分数增量 `δk=Lq/(2π)` 测试
  `tests/test_mnosp_port.py::TestKinematicsPort::test_cartesian_step_uses_fractional_delta_k_on_non_orthogonal_lattice`。
- §3 参考校验：`tests/reference/floquet_reference.py` 数值基准（不调用项目代码）；
  `tests/test_floquet_reference.py`、`tests/test_mnosp_port.py`（Sambe 默认 2M、ω 相位守卫、
  圆偏振能量简并自旋反号、线偏振对易子恒零）；`mnosp/self_energy*.py` 调用者地图与
  嵌套 Schur 方程对照写入 `docs/MNOSP_PORT.md` §7 + `tests/test_self_energy.py` 3 项。
- §4 导出：`solvers/effective_hr.py`、`workflows/dressed_export.py`、
  `cli export_dressed`、`core/wannier.py::write_hr(decimals=...)`、
  `tests/test_effective_hr_export.py`。
- §5 准入与收尾：`observables/topology_admission.py` + `tests/test_topology_admission.py`；
  `workflows/run_dirs.py`（独立 run 目录，拒绝覆盖）、`workflows/legacy_gap_tools.py`；
  `configs/bisb_prb109.json`、`configs/mat_b.json`、`configs/mat_d.json`；
  根脚本 `floquet_mat_b.py` / `mat_b_fine.py` / `mat_b_hotspot.py` / `plot_mat_b_verdict.py` /
  `floquet_mat_d.py` / `scan_all_gaps.py` / `mat_b_cache_hr.py` 全部改为包内唯一实现；
  `tools/reproduce_prb109_125101.py`；`tools/validate_thirdparty_1tpmos2.py` 去绝对路径。
  文档同步：`README.md`、`CHANGELOG.md`、`DIRECTORY.md`、`CODING_STANDARDS.md`、
  `docs/CONFIG_REFERENCE.md`、`docs/STATUS_REGISTRY.md`、`docs/MNOSP_PORT.md`
  （§7）、`tools/README.md`、`docs/MIGRATION_DRYRUN_2026-12-24.md`。

## 7　真实产物路径

| 产物 | 路径 |
|---|---|
| 基线（CLI 帮助、采集、测试、参考数组） | `outputs/_baseline_2026-12-24/` |
| BiSb 论文复现（能带 PNG、`gap_scan.csv`、`reference_manifest.json`、`reference_diff.csv`、`reproduction.json`、`topology_admission.json`） | `outputs/BiSb/paper_repro_2026-12-24/` |
| 历史 −13 算例复核 | `outputs/BiSb/historical_case_gamma0.10_hw0.8_2026-12-24.json` |
| 光照模型导出端到端（14 产物含 `effective_hr.dat`、`harmonics.npz`、`wt.in`、`validation.json`） | `outputs/_baseline_2026-12-24/export_toy_check3/` |
| MAT_B 迁移后边界扫描 | `outputs/MAT_B/remediation_2026-12-24/`、`verdict_2026-12-24/`、`fine_2026-12-24/`、`hotspot_2026-12-24/` |
| MAT_B 缓存（重建，12.9 MB） | `outputs/MAT_B/_cache/mat_b_hr_v2.npz`（旧 `mat_b_hr.npz` 未动） |
| MAT_D 迁移后扫描 | `outputs/MAT_D/remediation_2026-12-24/` |
| 全材料静态隙 | `outputs/MAT_B/scan_all_gaps_2026-12-24.json` |
| 只读迁移清单 | `docs/MIGRATION_DRYRUN_2026-12-24.md` |

## 8　测试结果

- 采集：485 项（基线 453 项；新增参考/导出/准入/Schur/非正交等 32 项）。
- 运行：`python -m pytest -q` **481 passed / 4 skipped / 0 failed，EXIT=0**（耗时约
  12 分 49 秒；完整记录 `outputs/_baseline_2026-12-24/pytest_after_full.txt`，由进度
  点逐项计数：481 `.` + 4 `s` + 0 `F` + 0 `E`；该配置下 `-q` 不打印汇总行。修复前
  基线为 449 passed / 4 skipped / 0 failed / 采集 453）。
- 新增的非正交晶格测试
  `tests/test_mnosp_port.py::TestKinematicsPort::test_cartesian_step_uses_fractional_delta_k_on_non_orthogonal_lattice`
  单项通过（`tests/test_mnosp_port.py` 30 passed）。
- 已知警告（非失败）：`tests/test_effective_hr_export.py` 触发 `TruncationWarning`
  （合成模型故意取 `pmax=3` 检验截断守卫）；`test_stage_c.py` 的
  `OptimizeWarning` 为既有 arc_fit 退化抛物线用例。
- 仓库外工作目录冒烟：`cd /d && PYTHONPATH=D:\Floquet\floquet_soc python -m floquet_soc --help`
  与 `python D:\Floquet\floquet_soc\floquet.py --help` 均 EXIT=0。隔离环境未用 pip 安装
  本包（`import floquet_soc` 在 `/d` 下 ModuleNotFoundError），因此“安装后 CLI”未
  实测，标 `NOT_VALIDATED`；`dist/` 为 v0.1.x 旧 wheel，未据此声称安装态可用。

## 9　未验证项与未决事项（不标 PASS）

| 项 | 状态 | 说明 |
|---|---|---|
| `wt.in` 下游运行 | `NOT_VALIDATED` | 本机未安装/未运行 WannierTools；模板含显式缺项（spn/chk），未伪造。 |
| BiSb 后阈值 Chern | **FAIL**（文献不符且准入 `UNCONVERGED`） | 需外部核对论文参数口径（A_F 定义、是否用 Sambe/演化、是否需要更高阶 van Vleck/多光子），本次未调参迎合。 |
| 历史 γ=0.10、W=0.8 eV 的 C=−13 | `NEEDS_INPUT` | 审计文档未记录材料/网格/`n_harm`；已记录的同参数复跑（`configs/bisb_prb109.json`，n_harm=2，24×24）为 C=−1、0 个 k 候选不足、0 警告；`n_harm=1` 与 `bisb_monolayer` 的扩展对照未完成，如需定位来源需用户提供原始配置与数据集。 |
| `outputs/Fig3_new/fig3_result.json` 的旧 `C=+2` 与本轮 `C=−2` 的符号差 | 待复核 | 旧文件来源/规则（手性 `sign` 约定或旧 fourier 投影）未在审计中留存，未纳入结论。 |
| MAT_D η≥0.15 | 未验证 | 隙从 72 meV 跳到 1.46 eV、最小隙 k 点跳变（(0,0.133)→(0,0.467)），`gap_closed` 全 False；属高频失效/收敛边界，不作物理结论。 |
| MAT_B / MAT_D 的 van Vleck 定量结论 | 仅作方法边界记录 | ħω=1.5 eV 远小于 MAT_B 带宽，高频展开条件不满足；旧 η 扫描（0.10–0.40）只保留“相位换算修正后 E_peak 上限”的记录。 |
| 材料缺口 | `MISSING` | MAT_B2 / MAT_B3 / MAT_B4 / MAT_B5 / MAT_B6 的工作区数据不在本机（Linux 服务器侧），需用户提供后再跑。 |
| `tools/validate_thirdparty_1tpmos2.py` | 已重跑，EXIT=0 | 仅去绝对路径，物理断言未放宽。日志 `outputs/MoS2-1Tp/validate_after_2026-12-24.log`：γ→0 时 48 个 m=0 模与折叠静态带最大差 ≤1.6e-11 eV；Sambe 与演化 U(T) 的 m=0 模最大差 0.0003 meV；Sambe n_harm=5/8/12 相对 n_harm=2 位移稳定在 44.465 meV（n_harm=3 为 33.805 meV，说明该体系需 ≥5 谐波）；演化 n_step 60→960 位移 0.0326→0.0005 meV。 |
| 目录整理 | 仅清单 | `wannier90-test/`（1.5 GB）、`build/`、`dist/`、`tmp`、`_gh_probe`、根 `test_github_structure*.py`（会被 pytest 收集）等未搬未删，待用户确认后执行。 |

## 10　复现与恢复

- 恢复整树：`git -C D:/Floquet/floquet_soc checkout worktree-snapshot-2026-12-24 -- .`
  （仅覆盖已跟踪文件）；未跟踪文件按 `D:/Floquet/_backup_floquet_soc_20261224/RESTORE.md`
  与 `MANIFEST.sha256` 恢复。
- 回到整改前 HEAD：`git -C D:/Floquet/floquet_soc checkout pre-remediation-2026-12-24`。
- 判定汇总：**代码一致性 PASS；文献复现 FAIL（Chern）/PASS（静态隙）；有效模型适用性
  静态 PASS、驱动区 UNCONVERGED；文件可用性 PASS（合成端到端，wt.in NOT_VALIDATED）；
  拓扑结论 FAIL/UNCONVERGED（不发布）**。缺资料只阻断对应项，未以其余项通过替代。
