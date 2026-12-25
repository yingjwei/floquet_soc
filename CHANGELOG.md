# Changelog

所有版本的重大变更按倒序汇总。完整细节与回归数据见
`docs/release/RELEASE_NOTES_v*.md` 与 `docs/release/RELEASE_TEST_RESULTS*`。

## 2026-12-24 物理一致性整改（BiSb 复现、van Vleck 符号、光照模型导出）

- **van Vleck 对易子方向修正**：`mnosp/van_vleck.py` 一阶项改为
  `[H_q, H_-q]/(q hw)`（Fourier 约定 `H(t)=Σ H_q e^{+iqωt}`），与
  `solvers/effective.py`、独立基准 `tests/reference/floquet_reference.py` 逐矩阵一致
  （解析旋转模型、合成 Wannier 模型 <1e-12）；`tests/test_mnosp_port.py` 加反向次序守卫。
- **步长/场强单一真源**：`drives/peierls.py` 的 `Drive.gamma/q0/e_peak` 与
  `gamma_from_phase_eta(eta)=2π·η` 记录在 docstring；MAT_B 旧相位 `2πηR_x` 一律映射
  `gamma=2πη`（a=12.99727708 Å、ħω=1.5 eV、η=0.20 → 1.4502696 V/nm；旧脚本漏 2π
  得 0.2308）。`peierls_hr_components` 增加实际键上的 Bessel 尾权重
  `truncation_residual_actual`。
- **Sambe 一致性**：`sambe_modes` 默认取满 `2M` 分量并显式记录
  `pmax_sufficient`；`fourier_components` 分开报告 `H_p - H_-p†` 与厄米残差。
- **可回读光照模型导出**：`floquet_soc/workflows/dressed_export.py` +
  `cli export_dressed`（新增 `--hw/--gamma/--amplitude/--sign/--nk-seg/--n-step/
  --no-quasi/--style-dir/--seed/--run-id/--pmax`）：实空间卷积
  `T_eff(R)=T_0+Σ(T_p#T_-p−T_-p#T_p)/(pW)`（零填充 FFT、内存守卫）、
  `effective_hr.dat`（`decimals=15`、保留复值、`ndegen=1`）、`harmonics.npz`、
  回读 `bands_effective.dat/png`、独立演化 `bands_quasi.dat/png`、`gap_report.json`、
  `validation.json`（24 个随机离网格点 + 路径节点 + Γ；零场回归）、
  `convergence.json`、`wt.in`（缺 chk/spn 标 `NOT_VALIDATED`）、`provenance.json`；
  所有图只走只读风格基线 `plot_style.save_png`（PNG-only）。
  `core/wannier.write_hr(decimals=...)`；合成模型端到端读回误差 <1e-10 eV。
- **MAT_B/MAT_D 脚本迁移**：新增 `configs/mat_b.json`、`configs/mat_d.json`、
  `configs/bisb_prb109.json`；`floquet_mat_b.py`/`mat_b_fine.py`/`mat_b_hotspot.py`/
  `plot_mat_b_verdict.py`/`floquet_mat_d.py`/`scan_all_gaps.py`/`mat_b_cache_hr.py`
  改为包内唯一实现驱动（`workflows/legacy_gap_tools.py`、`run_dirs.py`），删除
  外部 `orbital_hotspots`/`floquet_vanvleck` 导入、硬编码 Windows 路径、手工
  `0.5(H+H†)` 与错误 `e0`/对易子公式；每次运行独立 `outputs/<材料>/<run_id>/`。
- **BiSb PRB 109,125101 复现**：`tools/reproduce_prb109_125101.py` 生成
  `outputs/BiSb/paper_repro_2026-12-24/`（`reference_manifest.json`、
  `reference_diff.csv`、`reproduction.json`、PNG/CSV）。静态 Γ 隙 0.395 eV
  （论文 0.37 eV，PASS）；A_F≈0.5 隙近闭合（PASS/WARN）；ħω=8 eV、A_F=0.6 的
  van Vleck 计算给出 |C|=2 且 FHS 链路奇异值 0.19→0.63（准入 `UNCONVERGED`），
  与论文 C=±1 不符，`reference_diff.csv` 标 FAIL，不调参迎合。
- **拓扑准入门**：新增 `observables/topology_admission.py`（固定秩子空间直接隙/
  间接隙/FHS 链路奇异值/Chern 整数性/网格稳定性 → PASS/UNCONVERGED/FAIL）与
  `tests/test_topology_admission.py`（QWZ 模型 C=±1 通过，3×3 粗网格判 UNCONVERGED）。
- **self_energy 三文件**：`docs/MNOSP_PORT.md` §7 给出调用者地图与分块消元（嵌套
  Schur）对照；`tests/test_self_energy.py` 新增 3 项。
- **工程收尾**：`config_schema` 新增顶层键 `fermi_ev`、`plot_style_dir`；
  `tools/validate_thirdparty_1tpmos2.py` 去绝对路径；`tests/test_mnosp_port.py` 用
  仓库相对路径；只读迁移清单 `docs/MIGRATION_DRYRUN_2026-12-24.md`（未搬任何文件）。

## v0.2.0-rc1（当前工作树）

拓扑诊断层 + 输入文件前端（交错磁 Floquet 拓扑两条工作流）。**物理结论未变**——
旧材料的 WARN/UNCONVERGED/BLOCKED/NEEDS_INPUT/NOT_APPLICABLE 全部保留。

- **wannier90 风格输入文件**：`core/input_file.py`（关键字解析 → 规范 JSON
  config，同 schema 校验）+ `floquet.py run <file.in>`（默认 `floquet.in`）。
  一个文件写全部计算参数；`configs/inputs/` 有 4 个示例（含两篇论文模板）。
- **拓扑诊断**（`observables/topology.py`）：Berry 曲率（Kubo）、Chern 数
  （Fukui-Hatsugai，符号与 Kubo/几何绕数三方交叉验证）、AHC σ_xy(E)、
  Prodan 自旋 Chern 数、自旋流算符 {v_x,s_z}/4 的 SHC σ^S_xy(E)（e/2π 口径）；
  三求解器 `static`/`effective`（van Vleck）/`sambe`（平均能量选态）。
- **边缘态**（`observables/edge.py`）：半无限纳米带 Sancho-Rubio 迭代 Green
  函数；`effective` 链的 H_eff(R) 由 [H_p,H_−p] FFT 卷积精确给出，`sambe`
  链携带光子层；τ 修正层归属。测试用合成 QAH hr.dat 复现手性边缘模、
  平凡质量无边缘模、γ=0 时 effective≡static。
- **相图扫描**（`observables/scan_topology.py` + `scan_topology` calc）：
  Chern 数 vs hw/gamma/kA/theta_deg（论文 Fig 2e/4e 型相图）。
- 测试：+34 项（test_input_file / test_topology / test_edge / test_run_input）。
- 文档：`docs/INPUT_FILE_REFERENCE.md`、`docs/TOPOLOGY_GUIDE.md`。
- **输出目录统一**：单一产物树 `outputs/<材料>/<性质>/`（默认根 `./outputs`，
  原 `./runs`）；`run` 的每个 calc 文件夹自含输入副本 + `config.json` +
  `run.json`；`tools/reorganize_outputs.py` 把散落的 `runs/`、`batch_*`、
  `test_output*`、`figures_review/` 历史产物整理进同一棵树（dry-run 默认、
  碰撞加 `__<来源>` 后缀、绝不覆盖），测试 `tests/test_reorganize_outputs.py`。
- 有意不做（"没必要算"清单见 TOPOLOGY_GUIDE §5）：WCC、镜面 Chern、角态、
  解析 TB benchmark 注册。

## 更早（v0.2.0-rc1 维护批次）

长期维护版本：关闭 4 个能力 GAP、建立维护机制。**物理结论未变**——旧材料的
WARN/UNCONVERGED/BLOCKED/NEEDS_INPUT/NOT_APPLICABLE 全部保留（见
`docs/STATUS_REGISTRY.md` §9 的新增证据表与“未升级的任何旧状态”声明）。

- **`.u.mat`/`.u_dis.mat` 支持**（`PHASE_A_ACCEPTANCE.md` §4 GAP 关闭）：
  `core/u_mat.py`（formatted + unformatted 双探测）、`WannierModel.from_u_mat`、
  `spin_operator.resolve_transform_files`（显式 config → seedname 派生 →
  `wannier90.*`）；`build_model` 新增 `files.u_mat` 分支。证据：`v(u.mat)` 与
  `chk` 逐元素差 0.0、两条路径 `H(k)` 在 37 个 k 点差 0.0。
- **SOC-on/off λ 分解**（GAP #25 关闭）：`observables/soc_decomposition.py`
  （`basis_guard` / `soc_matrix` / `lambda_scan` / `spin_projected_split` /
  `decompose`）+ `floquet.py soc_decompose`。解析对 R²=1.0、斜率与 2α|k| 差
  3.5e−18、`Δ(λ=0)=0`；真实材料缺 SOC-off run 时按设计返回 `NEEDS_INPUT`。
- **Benchmark 4（Kane–Mele）**：`benchmarks/kane_mele.py`，6/6 PASS（带隙
  =3√3λ_SO、[H,σ_z]=0、TRS、Dirac 线性 R²=1、Floquet 静态恢复 2.2e−16、
  Sambe vs 演化 1.5e−13）。规格原式（NN sin 项）在 Dirac 点恒为 0、打不开
  能隙 → 实现改用次近邻 Haldane 项并在 docstring 说明 2 倍归一化差异。
- **<5 meV 间隙材料的语义精度**：5 类分类 + 三维度分离 + `soc_scan --semantic`
  写 `soc_scan_semantic.md`。**取代“删除 `outputs/`”**：不删除、不掩盖，逐条
  标注可引用级别。实测 MAT_C TRIM 上 0.11–0.41 meV、Pt 精确 0.0 → 对称性强制
  简并，是插值残差而非 SOC 劈裂。
- **对称性**：`core/symmetry.py` 增 `kramers_points` / `trs_partner_deviation` /
  `symmetry_breaking_report` + `floquet.py symmetry`；Pt 实测 T-Kramers 残差
  max 2.76e−9 → PASS。§5.4 点群允许项枚举仍未实现。
- **强类型配置**：`core/config_schema.py`（`ConfigSchema`/`BandInfo`/
  `DriveConfig`/枚举），allowlist 单一来源，`to_dict()` 与 6 个配置的
  `json.load` 结果整字典相等；`model_factory.py` 178→117 行。
- **验证框架**：`validation/protocol.py`（16 项容差注册表，每项 rationale 必须
  引用仓库真实文件；`assert_token_consistency`）+ `validation/report.py`。
- **维护机制**：`.github/workflows/ci.yml`（3 job）、`tools/debt_monitor.py`
  （真实仓库 P1=4/P2=108/P3=12）、`tools/fetch_wannier_data.py`（默认 dry-run，
  写 `MANIFEST.json` 含上游 commit 与 license）、`CODING_STANDARDS.md`、
  `docs/DEVELOPER_GUIDE.md`。
- **修正**：`floquet_points.resolve_points` 的别名表会先于配置自身 kpath 标签
  匹配，导致 Pt 的 `"G"` 无法寻址（既有 bug）；现改为精确标签优先。
- 数据许可如实记录：`wannier-tutorials` 上游**无 LICENSE 文件**，
  `wannier_tools` 为 GPL-3.0；上游文件不随包分发。
- 测试：34 个文件、**374 passed / 4 skipped / 0 failed**。
- 详见 `docs/release/RELEASE_NOTES_v0.2.0-rc1.md`。

## v0.1.7-rc1（上一版）

- 静态自旋纹理图与 DFT 自旋纹理交叉对比升级为通用框架命令
  （`spin_texture`、`dft-spin-check`）。
- 工程硬化：结果级 bug 修复（`floquet_points` overlap 行/列笔误、缓存键
  缺 `spin.source`/`wsvec` 开关、Peierls 贝塞尔截断守卫）；`pyproject.toml` +
  `LICENSE` + `python -m floquet_soc` 入口 + console script；`core/model_factory`
  解耦；缓存 schema 版本 / 原子写 / LRU；并行层改 `-m` 入口并清理临时目录；
  测试去桌面绝对路径；CI（ubuntu + windows 矩阵）；配置校验（顶层 + 子键 +
  数值范围）；目录重组与 `DIRECTORY.md`。
- 详见 `docs/release/RELEASE_NOTES_v0.1.7-rc1.md`。

### 清理（2026-10-26）

- `cli.py` 的绘图函数搬到 `floquet_soc/cli_plotting.py`（纯搬迁，函数体未改）。
- `floquet_bands` 三处修复：画完整谱函数 `A(k,E)` 而非 `A0`（m=0 扇区是规范相关量，
  量级只有总权重的 1e-5）；`E_grid` 覆盖画图窗口 `-2..+3 eV`（原来只到 +1.8，上半截全空）；
  按窗口反推并抬高 `m_sp`（否则 Pt 这种带顶到 ~20 eV、ħω=1 eV 的材料谱函数恒等于 0）。
- `floquet_bands` 的 `--n-step` 默认值由写死的 100 改为 `None`（回落到
  `numerics.n_step`）。写死 100 会覆盖配置里验过的 150，产生 k 方向近乎不变的
  假谱权重（图上表现为几条横线）。`--m-sp` 同理。
- `floquet_points`：静态带与 Floquet 态改为匈牙利一对一匹配（原来每条带各自
  argmax，两条带可能认领同一个态），JSON 里多记 `mode` 索引。
- 新增配置键 `floquet_sigma`（谱展宽，eV）。
- 删除 `core/symmetry.py::time_reversal_spectra_antisymmetry`：它实现的是已被
  更正的旧判据（逐元素 `E_i + E_j`），正确判据在 `observables/kramers.py` 与
  自旋算符校验里；留着这个函数等于留一个可被误用的错误实现。
- `figures_review/`、`.ruff_cache/`、`*.orig` 加入 `.gitignore`。

## v0.1.6-rc1

- Wannier90 `use_ws_distance`（`wannier90_wsvec.dat`）应用于 H(k)、Wannier 基
  自旋算符与 Peierls 驱动；修正 off-grid 插值（MoSSe Rashba α 64.8 → 44.3 meV·Å）。

## v0.1.5-rc1

- 修复奇 `mp_grid` 的 WS 超胞；自旋算符与 H(k) 使用同一套 hr.dat R/ndegen；
  新增 `wsvec` 解析器与回归；修复解析模型缓存键碰撞。

## v0.1.4-rc1

- 连续带曲线（去掉 NaN 掩膜）；bands/soc 图统一字号。

## v0.1.3-rc1

- SOC 分裂口径收紧为 gap-edge 两对（VBM-1/VBM、CBM/CBM+1）；双面板 PRL 图。

## v0.1.2-rc1

- 图样式更新（PRL 风格）。

## v0.1.1-rc1

- cleanup-only：测试产物与发布输出分离。
