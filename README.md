# floquet_soc — 通用 Wannier–Floquet–SOC Engineering Framework

**状态：Stage A / B / C / D 已实现并通过 PASS/FAIL 测试；全部四个阶段都有可运行
CLI + 报告。** 框架对任意 `wannier90.win/hr/chk/eig/spn` 输入通用，不硬编码
轨道数、电子数或 SOC 类型；MAT_C 只是 Benchmark 6。

## 2026-12-24 物理一致性整改摘要

- 光场定义与场强**单一真源**：`Drive.gamma/q0/e_peak`，旧 MAT_B 相位 `2πηR_x` → `gamma=2πη`（η=0.20、ħω=1.5 eV → E_peak=1.4502696 V/nm）。
- van Vleck 一阶项修正为 `[H_q,H_-q]/(qħω)`（与 `solvers/effective.py` 和 `tests/reference/floquet_reference.py` 逐矩阵一致）；旧的相反次序会把圆偏振手性翻转。
- 新增可回读光照模型导出：`python -m floquet_soc export_dressed --config configs/mos2_1tp.json --outdir outputs/MoS2-1Tp/<run_id>`，产出 `effective_hr.dat`、`harmonics.npz`、回读能带、独立演化准能带、校验/收敛/`wt.in`（PNG-only，图样式走只读基线）。
- BiSb 论文复现（PRB 109, 125101）：`python tools/reproduce_prb109_125101.py` → `outputs/BiSb/paper_repro_2026-12-24/`。静态 Γ 隙 0.395 eV（论文 0.37 eV）；A_F≈0.5 隙近闭合；但 ħω=8 eV、A_F=0.6 的 van Vleck 结果 |C|=2 且未通过 FHS 准入（`UNCONVERGED`），与论文 C=±1 不符，已在 `reference_diff.csv` 标 FAIL。
- 旧 MAT_B/MAT_D 脚本改为 `configs/mat_b.json`、`configs/mat_d.json` 驱动包内唯一实现；拓扑结果用 `observables/topology_admission.py` 门禁（直接/间接隙、FHS 链路奇异值、网格稳定）。
- 详细状态与未验证项见 `docs/REMEDIATION_REPORT_2026-12-24.md`；只读迁移清单见 `docs/MIGRATION_DRYRUN_2026-12-24.md`。

## Benchmark 矩阵（真实材料 + 解析模型）

| Benchmark | 体系 | 轨道数 | SOC / 对称性 | 输入格式 | 状态 |
|---|---|---|---|---|---|
| B2 | Rashba 2 带（解析） | 2 | 面内 Rashba | 解析 | PASS |
| B3 | Rashba+Dresselhaus（解析） | 2 | PST | 解析 | PASS |
| B4 | 驱动 Rashba（解析） | 2 | 周期驱动 | 解析 | PASS |
| B6 | **MAT_C** | **156** | 非中心、Ising 型 SOC | win+hr+chk+eig+spn | validate **26 PASS / 2 WARN / 0 FAIL** |
| B7 | **fcc Pt** | **18** | 中心、强 SOC 金属 | win+chk+eig+spn（无 hr.dat） | validate **24 PASS / 4 WARN / 0 FAIL** |
| B8 | **MoSSe**（Janus） | 34 | 非中心、Ising 型 SOC + wsvec | win+hr+chk+eig+spn+wsvec | 直接隙 1.4739 eV（eig 与模型一致到 1e-5） |
| B9 | **1T'-MoS2**（第三方） | 48 | 反演破缺、QSH | win+hr（WannierTools 示例） | Γ 点 0.0503 eV 小隙，复现上游 E_FERMI |

- **B7 Pt 数据来源**：公开仓库
  [`wannier-developers/wannier-tutorials`](https://github.com/wannier-developers/wannier-tutorials)
  的 `2022_05_Trieste/DAY2_WBERRI/advanced/spin_hall/data_Pt`；副本与授权说明见
  `benchmarks_data/Pt/README.md`（6.7 MB）。
- Pt 数据集不含 `wannier90_hr.dat`，框架用新增的 `chk+eig` 路径重建 H(R)：
  在 DFT 网格上精确（2.2e-14 eV），网格点之间是 Fourier 插值
  （与 `Pt_band.dat` 参考的 index-aligned 偏差：中位 54.1 meV、最大 1.14 eV；
  参考 run 可能使用不同 Wannier 设置，故最终 Benchmark 7 将该比较记为
  WARN——已在报告中作为已知限制说明）。
- **B8 MoSSe**：Janus 单层，34 个 spinor Wannier、15×15×1 网格、26 占据带；
  用 `wannier90_wsvec.dat`（`use_ws_distance`）插值，off-grid Rashba α 从 64.8
  修正到 44.3 meV·Å（见 v0.1.6-rc1 说明）。
- **B9 1T'-MoS2**：第三方体系，来源与限制见 `thirdparty/MoS2-1Tp/README.md`；
  该示例不带 `.spn/.chk/.eig`，自旋观测量只作示意（`mean|S|` 不具定量意义）。
- **Floquet 数值口径**：`n_step`（一个周期内的时间切片）只影响 Floquet 量。
  中点求积误差 O((ΔE·dt)²)，判据 `n_step ≳ 10·ΔE/(ħω)`；MAT_C 的 ΔE≈76 eV 直接
  套用会要求 ~1900，正确做法是先把绝对能量零点平移到带边（规范变换，ΔE 降到
  几 eV）再用 150，并用 `converge` 命令实测而不是信公式。详见
  `docs/CONFIG_REFERENCE.md` 的 `numerics` 一节。

## 当前实现（四个阶段）

- **Stage A**：通用 win/hr/centres 解析；`chk` 解析、`U/v` 矩阵验证；二进制/
  格式化 `.spn` 自动识别；`S_W(k)=v†Sv` 旋转与实空间插值；静态自旋纹理；
  `validate` 输出 PASS/FAIL/WARN/BLOCKED 报告。
- **Stage B**：U(T) 演化（中点指数化 + 中点求积 + Schur）、Sambe 扩展
  Hamiltonian、高频 van Vleck 展开；A(k,E) 未跟踪谱函数（含光子权重与别名
  检查）；周期平均自旋（含 micromotion）、自旋分辨谱；Floquet 态按 overlap
  匹配到静态带（报告匹配纯度），不做“单带标签”比较。
- **Stage C**：SOC 相关能带分裂（相邻带 + 自旋配对，明确称为
  spin-related spectral splitting）；通用有效项线性拟合（用户给基函数/算符，
  报告残差与条件数）；PST 共线性/主轴/旋转分析；SOC on/off 缺同基组时显式
  返回 NEEDS_INPUT。
- **Stage D**：`scan`（ħω/光强扫描）、`converge`（n_step/m_sp 收敛，报告
  不变量与生产设置误差）、Benchmark 7（Pt，18 轨道）；跨材料统一 CLI/配置。

## 快速开始

```bash
# 输入验证（MAT_C: 26 PASS/2 WARN；Pt: 24 PASS/4 WARN）
python floquet.py validate  --config configs/mat_c.json
python floquet.py validate  --config configs/pt.json
python floquet.py validate  --config configs/mosse.json
python floquet.py validate  --config configs/mos2_1tp.json

# 全部 benchmark（解析 + MAT_C + Pt）
python floquet.py benchmark --which all

# 静态带 / 加光场前后对照（左：静态 E(k)；右：谱函数 A(k,E) + 静态带叠加）
python floquet.py bands         --config configs/mat_c.json
python floquet.py floquet_bands --config configs/mat_c.json --nk-seg 20
python floquet.py floquet_bands --config configs/pt.json   --nk-seg 20

# 静态/Floquet 自旋纹理
python floquet.py spin_static  --config configs/mat_c.json --kmesh-n 61
python floquet.py spin_floquet --config configs/mat_c.json --kmesh-n 5 --kmax 0.12

# Stage C：SOC 分裂 / PST
python floquet.py soc --config configs/mat_c.json --nk 20
python floquet.py pst --config configs/mat_c.json
python floquet.py soc --config configs/pt.json --nk 10

# Stage C：线性 Rashba 拟合（带边劈裂对 |k| 线性时给出 alpha_R，单位 eV·Å）
python floquet.py rashba --config configs/mat_c.json

# Stage D：扫描 / 收敛
python floquet.py scan     --config configs/pt.json
python floquet.py converge --config configs/pt.json

# 输入文件驱动（wannier90 风格，一个文件写全部计算参数）
python floquet.py run configs/inputs/mos2_1tp_topology.in    # 1T'-MoS2 拓扑 + 边缘态
python floquet.py run configs/inputs/fe2te2o_template.in     # Fe2Te2O Floquet QAH 模板
python floquet.py run configs/inputs/v2sseo_template.in      # V2SSeO Floquet QSH 模板

# 功能状态表；测试（约 10 分钟）
python floquet.py status
python -m unittest discover -s tests -v
```

**输入文件**：`calc` 关键字选择计算类型（`validate`/`topology`/`edge`/
`scan_topology`），其余关键字写材料 Wannier 路径、驱动与数值参数；语法与
`wannier90.win` 相同，参考 [`docs/INPUT_FILE_REFERENCE.md`](docs/INPUT_FILE_REFERENCE.md)。
拓扑口径（Chern/自旋 Chern/AHC/SHC/边缘态的定义、单位、三求解器与两篇交错磁
论文的对应）见 [`docs/TOPOLOGY_GUIDE.md`](docs/TOPOLOGY_GUIDE.md)。

依赖：Python ≥3.10，numpy，scipy，matplotlib。

## Linux / 服务器部署

```bash
python -m pip install .              # 或 pip install -e ".[dev]" 做开发
python -m floquet_soc --version
python -m floquet_soc validate --config configs/pt.json
python -m unittest discover -s tests -v
```

- **无显示环境**：绘图后端在所有绘图模块里强制 `Agg`，不需要 X11 / DISPLAY。
- **输出与缓存**：所有产物写单一目录 `$FLOQUET_SOC_OUT`（否则 `./outputs`），
  结构为 `outputs/<材料>/<性质>/`，每个子文件夹自含输入副本 + 输出 + 图；
  模型缓存在 `$FLOQUET_SOC_CACHE`（否则系统临时目录）。
- **路径**：配置里的 `root` 与文件路径支持 `${VAR}` 和 `~` 展开，例如
  `"root": "${FLOQUET_SOC_DATA}/MAT_C"`，因此同一份配置可在 Windows / Linux 共用。
- **并行**：`--jobs N` 通过 `python -m floquet_soc _kchunk` 子进程切分 k 点，
  Linux 下与 Windows 行为一致。
- **字体**：无 Arial 时自动回退 Liberation Sans / DejaVu Sans（只影响出图，不影响数值）。

## 目录结构

完整布局见 [`DIRECTORY.md`](DIRECTORY.md)。摘要：

```
floquet.py                     # 源码树 CLI 入口（安装后为 `floquet-soc` 或 `python -m floquet_soc`）
pyproject.toml / LICENSE       # 打包元数据
configs/                       # 材料配置：mat_c / pt / rashba / rashba_dresselhaus
benchmarks_data/Pt/            # Benchmark 7 公开数据副本 + README（来源/授权）
floquet_soc/                   # 包：core / drives / solvers / observables /
                               #      benchmarks / workflows / validation
tests/                         # 140 项测试（4 项数据依赖 skip）
docs/
  release/                     # 发布说明与测试结果存档（v0.1.1 … v0.1.7）
  reports/                     # Stage A–D 与 Pt / MAT_C 专题报告
  STATUS_REGISTRY.md / NEW_MATERIAL_GUIDE.md / REQUIREMENTS_GAP_MATRIX.md …
outputs/                       # 全部运行产物：<材料>/<性质>/（自含输入+输出+图；git 忽略）
```

## 重要修正（相对早期报告）

Stage A/B 时期的 TRS 质量判据曾错误地写成
`max|eig S(-k)+eig S(k)|`；正确条件是
`spec S(-k) = -spec S(k)`，即 `sorted(S(-k)) = -reverse(sorted(S(k)))`。
修正后：

- MAT_C（新 run，VASP LWRITE_SPN）：TRS 偏差 **0.002**（旧判据误报 2.000），
  `validate` 从 24 PASS/4 WARN 变为 **26 PASS / 2 WARN**（其中
  `spin_wannier_hermiticity_offgrid` 为后加的 off-grid 检查，自带
  NOT_VALIDATED 注记）；
- Pt（QE pw2wannier90）：TRS 偏差 **0.0000**；
- 早期“MAT_C `.spn` ~1% TRS 残差”的说法部分源于该判据 bug，已在
  [`docs/reports/STAGE_A_REPORT.md`](docs/reports/STAGE_A_REPORT.md) §11 与
  [`docs/reports/STAGE_D_REPORT.md`](docs/reports/STAGE_D_REPORT.md) §4 更正。

## 已知限制

1. hr-less（Pt）重建的带间插值精度有限（与 `Pt_band.dat` 的 index-aligned
   偏差中位 54.1 meV / 最大 1.14 eV，且参考 run 的设置可能不同）；定量带结构
   分析需补 `hr.dat`。
2. Pt 为金属，`static_gap` 报告为 WARN；“SOC 分裂”一律称为
   spin-related spectral splitting，不冒充 SOC 常数。
3. 自旋纹理/PST 分析对近简并态使用子空间/去简并判据；Floquet 态必须按
   overlap 匹配（已实现并报告纯度）。
4. 可选：同一 tutorial 仓库的 bcc Fe（18 spinor Wannier、磁性 SOC，
   `mp_grid=8×8×8`）可作为磁性 Benchmark 8 的候选数据。

## 最终验收状态（2026-10-23）

详见 [`docs/reports/PT_ACCEPTANCE_REPORT.md`](docs/reports/PT_ACCEPTANCE_REPORT.md)、
[`docs/reports/PT_INTERPOLATION_REPORT.md`](docs/reports/PT_INTERPOLATION_REPORT.md)、
[`docs/reports/MAT_C_PST_REPORT.md`](docs/reports/MAT_C_PST_REPORT.md)、
[`docs/reports/PHOTON_TRUNCATION_REPORT.md`](docs/reports/PHOTON_TRUNCATION_REPORT.md)。

- **软件实现**：PASS（WS/ndegen Hermiticity、自旋算符；全套 unittest
  **140 项 OK，4 项数据依赖 skip，0 failure**，见
  [`docs/release/RELEASE_TEST_RESULTS.txt`](docs/release/RELEASE_TEST_RESULTS.txt)）。
- **静态对称性**：MAT_C PASS（T-Kramers 仅限 TRIM，残差 0.31–0.49 meV）；
  Pt 部分 WARN（DFT 网格 Kramers 精确，离网格残差 0.43 meV 中位是
  数值插值误差，`pt_kramers_offgrid=WARN`）。
- **Floquet 数值收敛**：PASS（n_step 收敛；m_sp 需 >=32 才满足
  光子权重完整，m_sp=16 有 2 个态权重缺失 ~100%）。
- **真实材料定量精度**：尚未达到。Pt 官方 Wannier90 hr.dat 未生成，
  `Pt_band.dat` 无法复现 → Pt 仅作软件接口/错误检测 benchmark；
  MAT_C PST 为近似 Ising-like（WARN，轴稳定 0.998，共线性规范涨落 0.038，
  bootstrap 0.942–0.973，近 Γ 区共线性 0.865 vs 远区 0.964）。
