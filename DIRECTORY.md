# 目录说明（DIRECTORY）

本文件描述仓库的目录分布与“新文件该放哪里”。**根目录只放仓库级元数据**，所有报告与历史文档都在 `docs/` 下。

## 顶层

| 路径 | 作用 |
|---|---|
| `floquet.py` | 源码树 CLI 入口（等价于 `python -m floquet_soc`；`pip install` 后为 `floquet-soc`） |
| `pyproject.toml` | 打包元数据、依赖、console 入口、pytest / ruff 配置 |
| `LICENSE` | MIT |
| `VERSION` | 版本号（与 `floquet_soc/version.py` 保持同步） |
| `requirements.txt` | 最小运行依赖（等价于 `pip install .`） |
| `README.md` | 快速开始与状态摘要 |
| `CHANGELOG.md` | 版本变更合并摘要（详见 `docs/release/`） |
| `CODING_STANDARDS.md` | 编码规范：命名、模块依赖方向（含实测偏差）、docstring、状态 token、测试、发布 |
| `DIRECTORY.md` | 本文件 |
| `configs/` | 材料配置（JSON）：`mat_c` / `pt` / `mosse` / `mos2_1tp` / `rashba` / `rashba_dresselhaus` / `bisb_prb109`（论文复现数据集）/ `mat_b` / `mat_d`（2026-12-24 新增）；`configs/inputs/` 为 wannier90 风格**关键字输入文件**示例（`fe2te2o_template.in` / `v2sseo_template.in` / `mos2_1tp_topology.in` / `mat_c_topology.in`），由 `floquet.py run <file>` 驱动 |
| `benchmarks_data/` | 随仓库发布的 Benchmark 输入数据（`Pt/`：来源与授权见其 `README.md`） |
| `thirdparty/` | 第三方体系输入（`MoS2-1Tp/`，WannierTools 示例；来源见其 `README.md`） |
| `tools/` | 仓库外维护脚本（出图、扫描、第三方校验、技术债扫描 `debt_monitor.py`、上游数据获取/校验 `fetch_wannier_data.py`、PRB 109,125101 复现 `reproduce_prb109_125101.py`），不参与打包，见 `tools/README.md` |
| `figures_review/` | 出图审查产物（`.gitignore` 忽略；不入库） |
| `floquet_soc/` | Python 包（见下） |
| `tests/` | 全部测试 |
| `docs/` | 全部文档（见下） |
| `outputs/` | 运行产物（`.gitignore` 忽略，不入库） |
| `.github/` | CI（GitHub Actions） |
| `.workbuddy/` | **本地 AI 记忆/笔记**（`.gitignore` 忽略，`MANIFEST.in` 排除，绝不进入仓库或发行包） |

## `floquet_soc/` 包

| 模块 | 职责 |
|---|---|
| `cli.py` | argparse、20 个子命令（其中 `_kchunk` 隐藏）与命令实现；子命令清单以 `build_parser()` 为准，绘图已拆到 `cli_plotting.py` |
| `cli_plotting.py` | CLI 专用绘图函数（bands / spin / spectrum / soc / rashba / scan / converge），被 `cli.py` 调用 |
| `__main__.py` | `python -m floquet_soc` 入口 |
| `version.py` | 版本号单一来源 |
| `plot_style.py` | 统一图样式（字号 / 颜色 / 尺寸 / `save_figure`） |
| `core/` | `wannier`（win/hr/chk/wsvec 解析、`WannierModel`、H(k)、厄米性断言）、`chk`、`spin_operator`（spn 解析、变换文件定位、`spin_at_k`）、`u_mat`（`_u.mat`/`_u_dis.mat` 读取与 v(k) 组装）、`spin_wannier`（chk 旋转的 S_W）、`symmetry`（TRS 配对）、`validation`（PASS/WARN 报告）、`cache`（模型缓存）、`provenance`（运行溯源）、`model_factory`（`load_config` / `build_model` / `validate_cfg` / `resolve_config_paths`）、`config_schema`（配置 schema 与键 allowlist，含 `calc`/`topology`/`edge`/`scan_topology` 块）、`input_file`（wannier90 风格关键字输入文件解析） |
| `drives/peierls.py` | 通用 A(t)、Peierls H(k,t)、贝塞尔展开与截断守卫 |
| `solvers/` | `evolution`（U(T) 演化）、`sambe`（Sambe 交叉验证）、`effective`（van Vleck 展开）、`continuity`（**态身份匹配 + 准能量解折叠**：`match_modes` / `track_states` / `unfold_quasienergies` / `select_window_states`） |
| `observables/` | `spin_texture` / `spin_texture_map`（静态自旋纹理）、`spectral`、`floquet_spin`、`floquet_bands`、`floquet_points`、`soc_splitting`、`soc_scan`、`soc_decomposition`（SOC on/off 分解 `H(λ)=H_off+λH_SOC`）、`pst`、`rashba_fit`、`kramers`、`spin_plot`（绘图）、`topology`（Berry 曲率/Chern/自旋 Chern/AHC/SHC）、`topology_admission`（固定秩子空间准入：直接/间接隙、FHS 奇异值、网格稳定）、`edge`（半无限纳米带边缘态）、`scan_topology`（Chern 相图） |
| `benchmarks/` | `rashba`、`rashba_dresselhaus`、`floquet_rashba`、`magnetic_soc`、`spin_degenerate`、`kane_mele`（honeycomb 内禀 SOC）、`mat_c_spin`、`pt`；注册表 `benchmarks/__init__.py::BENCHMARKS` |
| `workflows/` | `scan`、`converge`、`parallel`（k 点并行）、`run_input`（输入文件驱动的计算分派：validate/topology/edge/scan_topology）、`dressed_export`（可回读光照模型导出 + 独立演化带）、`legacy_gap_tools`（旧 η/手性标签到 Drive 的单一映射）、`run_dirs`（`outputs/<材料>/<run_id>/`） |
| `validation/` | `dft_spin`（DFT 自旋纹理与模型对比）、`protocol`（容差登记 + 三态判定 + token 一致性）、`report`（`report.md`/`report.json` 渲染） |

## `docs/`

| 路径 | 内容 |
|---|---|
| `docs/release/` | 发布说明与测试结果存档（`RELEASE_NOTES_v0.1.x`、`RELEASE_TEST_RESULTS*`、`RELEASE_VALIDATION.md`） |
| `docs/reports/` | 专题报告：`STAGE_A–D_REPORT.md`、`PT_*_REPORT.md`、`MAT_C_PST_REPORT.md`、`PHOTON_TRUNCATION_REPORT.md` |
| `docs/THIRDPARTY_VALIDATION_1TPMOS2_2026-10-26.md` | 第三方体系（WannierTools `MoS2-1Tp`）交叉验证：静态能隙 vs 上游 `E_FERMI`、γ→0 折叠极限、Sambe vs 演化算符、n_harm / n_step 收敛 |
| `docs/CODE_HYGIENE_AUDIT_2026-10-28.md` | 代码卫生审计：静态扫描（未用导入/死函数/超长函数）、导入副作用、D-1…D-8 复核、仓库杂物与未提交状态 |
| `docs/SCAN_THREE_MATERIALS_2026-10-26.md` | 三材料（MAT_C / MoSSe / Pt）驱动扫描记录与结论 |
| `docs/READING_LIST.md` | 文献清单 |
| `docs/STATUS_REGISTRY.md` | 功能状态登记表 |
| `docs/NEW_MATERIAL_GUIDE.md` | 接新材料 / 新 benchmark 的步骤 |
| `docs/CONFIG_REFERENCE.md` | 配置文件参考（每个键的含义与取值范围） |
| `docs/TROUBLESHOOTING.md` | 错误排查指南（异常 / 警告 / 退出码） |
| `docs/DEVELOPER_GUIDE.md` | 开发者指南：架构数据流、快速上手、新增材料/benchmark/observable/验证 check 的流程、API 示例、已知坑、发布检查单、扩展点索引 |
| `docs/REQUIREMENTS_GAP_MATRIX.md` | 需求覆盖矩阵 |
| `docs/PHASE_*_ACCEPTANCE.md` | 各阶段验收记录 |

## `tests/`

- 阶段回归：`test_stage_a/b/c/d.py`
- 数值/物理：`test_ws_grid.py`、`test_wsvec.py`、`test_wsvec_flags.py`、`test_pt_physics.py`、`test_spin_wannier.py`、`test_spin_texture_map.py`、`test_target_bands.py`、`test_result_correctness.py`、`test_hermiticity_guard.py`、`test_a4_continuity.py`、`test_continuity.py`、`test_fallback_centres.py`、`test_scan_tracked.py`
- 拓扑/输入文件：`test_input_file.py`、`test_topology.py`（QAH 解析基准：Chern/自旋 Chern/SHC/三求解器）、`test_edge.py`（合成 QAH hr.dat：手性边缘模/平凡质量/effective≡static）、`test_run_input.py`（端到端 `run` 命令）
- 维护工具：`test_reorganize_outputs.py`（输出整理：分类器/计划/应用/不覆盖）
- 工程：`test_cache.py`、`test_cache_key.py`、`test_commercial_p0.py`、`test_floquet_points_outputs.py`、`test_provenance.py`、`test_workflows_new.py`、`test_release_regressions.py`、`test_export_dressed.py`、`test_parallel.py`、`test_config_schema.py`、`test_validation_protocol.py`、`test_soc_decomposition.py`、`test_kane_mele.py`、`test_debt_monitor.py`

运行：`pytest -q`（CI 入口），或 `python -m unittest discover -s tests -v`。
**新测试一律写系统临时目录**（`tempfile.TemporaryDirectory` / `mkdtemp`，测试结束自动删除）；
既有的 stage 测试（`test_stage_a/b/c/d.py`、`test_spin_wannier.py`）仍把产物写到
`outputs/_tests*`（git 忽略、不入库），属历史遗留，见 `CODING_STANDARDS.md` §5.7。

## `outputs/`（运行产物，git 忽略）

**所有运行产物的唯一目录**，规范结构（材料 → 性质 → 自包含文件夹）：

```
outputs/<材料>/<性质>/     # 例如 MAT_C/topology/、Pt/scan/、MoSSe/spin/
  <输入文件副本>            # 输入文件副本 + config.json + run.json
  <npz + png + md/json>     # 数值 + 图 + PASS/FAIL 报告
outputs/_tests/<suite>/     # 测试产物（下划线前缀 = 非材料）
outputs/_figures_review/    # 出图审查产物
outputs/_misc/              # 无法归类/跨材料对照图
```

- 默认输出根：`$FLOQUET_SOC_OUT`，否则 `./outputs`（`cli.py::DEFAULT_OUT`）。
- `floquet.py run <file.in>` 写 `outputs/<材料>/<calc>/`，每个文件夹自含输入
  副本与配置快照；既有子命令写 `outputs/<材料>/<static|floquet|dressed>/`。
- 散落产物（历史 `runs/`、`batch_*`、`test_output*`、`figures_review/` 等）
  用 `python tools/reorganize_outputs.py --apply` 整理进本树（材料 → 性质，
  碰撞加 `__<来源子目录>` 后缀，绝不覆盖；默认 dry-run）。

## 新文件放哪里

| 新增内容 | 位置 |
|---|---|
| 新材料配置 | `configs/<name>.json`（键名 allowlist 由 `core/config_schema.py` 拥有，`core/model_factory.py` 仍 re-export；未知键会被拒绝） |
| 新 benchmark 代码 | `floquet_soc/benchmarks/<name>.py`，并在 `benchmarks/__init__.py` 注册 |
| 新观测量 / 求解器 | `observables/`、`solvers/` |
| 新输入关键字 | `core/input_file.py::KEYWORDS`（再在 `docs/INPUT_FILE_REFERENCE.md` 登记） |
| 新验证检查 / 容差 | `floquet_soc/validation/`（容差登记进 `protocol.py::TOLERANCES`，报告走 `report.py`） |
| 新测试 | `tests/test_<topic>.py` |
| 维护脚本（不打包） | `tools/<name>.py`，并在 `tools/README.md` 登记 |
| 规范 / 流程文档 | `CODING_STANDARDS.md`（根目录）、`docs/DEVELOPER_GUIDE.md` |
| 阶段/专题报告 | `docs/reports/` |
| 发布说明 | `docs/release/`（不要放根目录） |
| Benchmark 输入数据 | `benchmarks_data/<name>/`，并附来源与授权说明 |

## 一次计算的数据流

```
configs/<material>.json
  → core.model_factory.load_config（路径解析 + validate_cfg）
  → build_model → WannierModel(win/hr/chk/eig/wsvec) 或解析模型
  → core.cache 缓存（$FLOQUET_SOC_CACHE，schema 版本进键）
  → solvers / observables 计算
  → outputs/<material>/<subdir>/ 下的 npz + png + report.json/md
```
