# STATUS_REGISTRY — floquet_soc v0.1.0-rc1 非 PASS 状态登记

本文件是冻结快照 `floquet_soc v0.1.0-rc1` 的**非 PASS 状态登记表**。所有
`WARN` / `NOT_APPLICABLE` / `NOT_VALIDATED` / `UNCONVERGED` / `BLOCKED` /
`NEEDS_INPUT` / `FAIL` / `SKIP` 状态在此逐条保留：来源文件、含义、限制类别
（物理 / 数值 / 数据-环境 / 接口约定）、解决条件。**任何后续研究引用本框架的
数字或结论前，必须先读本表；不得把 WARN 写成 PASS，也不得引用已撤回的旧 PASS。**

冻结基线：

- 版本：`VERSION` = `0.1.0-rc1`；`floquet_soc/version.py::__version__` 与
  `floquet_soc/__init__.py::__version__` 均导出 `0.1.0-rc1`（冻结时已统一）。
- git：annotated tag `v0.1.0-rc1`（提交信息 `floquet_soc v0.1.0-rc1 frozen
  baseline`）；精确 commit hash 见快照目录外的 `FROZEN_SNAPSHOT.md`。
- 测试：`python -m unittest discover -s tests -v` → **Ran 74 tests, OK
  (skipped=2), failures=0, errors=0**，输出冻结为 `RELEASE_TEST_RESULTS.txt`
  （UTF-8）。2 个 skip 见 §7 的 SKIP-01/02。
- 测试运行环境注记：冻结环境（DSH Windows 沙箱）禁止命名管道，因此
  `ProcessPoolExecutor` 不可用；验收运行设置 `FLOQUET_SOC_JOBS=1` 强制串行。
  该变量是框架已支持的环境覆盖（见 `floquet_soc/cli.py::_jobs_for`），
  不改变任何物理算法或数值结果。

限制类别：

| 类别 | 含义 |
|---|---|
| 物理 | 由体系对称性/物理定义决定，换代码也消不掉（如金属无带隙、PT 体系 SOC 分裂不适用） |
| 数值 | 截断/插值/收敛误差，可通过更密网格、更大窗口、官方 hr.dat 降低 |
| 数据-环境 | 输入数据缺失、外部可执行文件缺失、历史 run 不可复现 |
| 接口约定 | 框架显式拒绝/如实返回的状态（NEEDS_INPUT、BLOCKED、NOT_VALIDATED 等） |

证据层级：**当前证据** = `outputs/MAT_C/`、`outputs/Pt/`、`outputs/benchmarks/`
（冻结版本的 validate/benchmark 输出）；**历史证据** = `*_verify/`、
`outputs/_tests*/validate_pre_freeze_*`、`pt_audit.json`、日期化报告
（`PT_*`、`STAGE_*`）。历史证据保留原样，不与当前结论混用。

---

## 1. 当前 validate 状态

### 1.1 MAT_C — `outputs/MAT_C/validate.md` / `.json`

汇总：**PASS=26, WARN=2, FAIL=0, BLOCKED=0, SKIP=0**。

| ID | 检查 | 状态 | 证据 | 类别 | 含义 / 影响 | 解决条件 |
|---|---|---|---|---|---|---|
| W-01 | `spn_spin_sum_rule` | **WARN** | `eig(ΣS²)∈[0.719,3.000]` | 物理+数据 | 输入 VASP LWRITE_SPN 的赝波函数近似 + 156 维 Wannier 窗未覆盖全部自旋权重（文件为 192 带基）。自旋纹理/PST 只能是半定量 | 提供自旋完备基/更大 Wannier 窗，或明确接受半定量；不能靠放宽容差解决 |
| W-02 | `spin_wannier_sum_rule` | **WARN** | `eig(ΣS²)∈[2.786,3.000]` | 物理+数据 | 旋转到 Wannier 基后更接近 3，但仍缺窗口外自旋权重；与 W-01 同源 | 同 W-01 |
| N-01 | `spin_wannier_hermiticity_offgrid` | **PASS（携带 NOT_VALIDATED）** | detail = `NOT_VALIDATED: shifted-mesh alias fallback (off-grid \|S-S†\| = 4.26e-02); grid values are exact but off-grid spin physics is not validated` | 数值/后端 | **PASS 仅指 DFT 网格上**；离网格的自旋算符物理未验证。禁止用离网格自旋做定量结论 | 换无位移网格 + WS/ndegen 后端，或提供官方变换文件；在此之前按未验证处理 |

### 1.2 Pt — `outputs/Pt/validate.md` / `.json`

汇总（2026-10-23 冻结复跑，当前代码）：**PASS=24, WARN=4, FAIL=0, BLOCKED=0,
SKIP=0**。旧文件记录 23 PASS/4 WARN（phase-2 之前的 validate 输出，缺
`spin_wannier_hermiticity_offgrid` 行），已原样保留为
`outputs/Pt/validate_pre_freeze_2026-10-23.md/.json`（见 H-F-02）。

| ID | 检查 | 状态 | 证据 | 类别 | 含义 / 影响 | 解决条件 |
|---|---|---|---|---|---|---|
| W-03 | `wannier_centres` | **WARN** | `tau source = wannier90.chk centres` | 数据来源 | 无 `wannier90_centres.xyz`，中心从 chk 读取（等价、仅来源不同）；不影响已通过的 H/自旋检查 | 提供 `wannier90_centres.xyz` 可消除（可选） |
| W-04 | `static_gap` | **WARN** | `gap = -2.6952 eV`（路径上无隙） | 物理 | fcc Pt 是金属，无带隙；如实标注，不是数值错误 | 不适用（换半导体/绝缘体材料才可能有 gap） |
| W-05 | `spn_spin_sum_rule` | **WARN** | `eig(ΣS²)∈[0.333,3.000]` | 物理+数据 | QE `pw2wannier90` 赝波函数/PAW 近似；wannier 窗不完整。自旋纹理半定量 | 提供自旋完备/更高质量 spn；接受半定量 |
| W-06 | `spin_wannier_sum_rule` | **WARN** | `eig(ΣS²)∈[2.918,3.000]` | 物理+数据 | 旋转后接近 3，仍非严格 3；与 W-05 同源 | 同 W-05 |

> 冻结复跑新增（PASS，非登记项的 NOT_VALIDATED）：
> `spin_wannier_hermiticity_offgrid` = PASS，`max|S(k)-S(k)†| off-grid = 6.66e-16`
> （WS/ndegen 后端，已做离网格验证）；这正是 Pt validate 从旧 23 PASS 变为
> **24 PASS** 的唯一原因。

---

## 2. 当前 benchmark 状态

### 2.1 Benchmark 7：fcc Pt — `outputs/benchmarks/pt/report.md` / `.json`

汇总：**PASS=13, WARN=5, FAIL=0, BLOCKED=0, SKIP=0**（`benchmarks_verify/pt/`
的 9 PASS / 1 WARN 是更早版本的副本，见 §2.5）。

| ID | 检查 | 状态 | 证据 | 类别 | 含义 / 影响 | 解决条件 |
|---|---|---|---|---|---|---|
| W-07 | `pt_hr_reconstruction` | **WARN** | 后端标签：grid-consistent WS/ndegen reconstruction；`official-hr comparison pending` | 数据-环境 | 公开数据无官方 `wannier90_hr.dat`，H(R) 由 chk+eig 重建（网格上精确、网格间为 Fourier 插值） | 在 Linux/HPC 用 `restart=plot` + `write_hr=.true.` 生成官方 hr.dat（recipe 见 `PT_INTERPOLATION_REPORT.md`）后重新比较 |
| W-08 | `pt_kramers_offgrid` | **WARN** | 离网格 δ_PT：median **0.433 meV**，max **4.54 meV**（k=[-0.1027,-0.3645,0.0031]） | 数值 | 严格 PT 对称晶体的离网格 Kramers 残差应恒为 0；这些 meV 值是 4×4×4 网格 Fourier 插值误差，**不是物理 PT 破缺**。不得据此声称简并 PASS | 官方 hr.dat/更密网格 + 离网格对比；在此之前保持 WARN |
| W-09 | `pt_quantitative_status` | **WARN** | 官方 hr.dat 缺失、`Pt_band.dat` 不能复现、离网格 Kramers 为数值残差 | 数据-环境 | 发布级别结论：Pt 目前**只能作软件接口/错误检测 benchmark**，不得用于定量 SOC/Floquet 材料结论 | 官方 hr.dat + 带结构复现 + 收敛证据齐备后才能升级 |
| W-10 | `pt_pst_gauge_invariance` | **WARN**（语义 = **NOT_APPLICABLE**） | 随机 U(2) 测试：PST 轴 dot 最低 **0.21**，collinearity 0.368–0.413 | 物理 | PT 对称非磁体系的 Kramers 简并使单带 PST 规范依赖：PST 轴/共线性随子空间旋转任意改变。Pt 没有可定义的持久自旋织构 | 对非简并/非中心体系才定义单带 PST；Pt 上不适用（代码已走 NOT_APPLICABLE 分支） |
| W-11 | `pt_band_interpolation_vs_wannier90` | **WARN** | index-aligned 593 点：median **54.1 meV**，max **1141.8 meV** | 数据-环境 | 与 `Pt_band.dat` 的差异无法用插值实现解释；参考 run 可能使用不同 Wannier 设置（如 `use_ws_distance`、解纠缠窗口）。旧 nearest-reference 指标（median 33.7 / max 773.8 meV）曾记为 PASS，已撤回（见 H-PASS-01） | 官方 hr.dat 或同设置参考带；在此之前保持 WARN |
| NA-01 | `pt_soc_splitting_not_applicable` | **PASS（语义 = NOT_APPLICABLE）** | "PT-symmetric non-magnetic static Pt: SOC spin splitting is NOT APPLICABLE (Kramers pairs must be degenerate). `soc` reports delta_PT and inter-doublet gaps, no spin-paired splitting." | 物理 | Pt 的 SOC 分裂量在该对称性下无定义；CLI `soc` 只输出 δ_PT 与双带间距（`outputs/Pt/soc_splitting.npz` 的 `note` 字段再次声明）。旧的 "48.8/62/126 meV SOC splitting" 是插值假象，已废弃 | 不适用；换非中心体系才讨论 SOC 自旋分裂 |

### 2.2 Benchmark 6：MAT_C — `outputs/benchmarks/mat_c_spin/report.md` / `.json`

汇总：**PASS=10, WARN=0, FAIL=0, BLOCKED=0, SKIP=0**。无非 PASS 项。
注意其中两条是 informational（`mat_c_kramers_degeneracy`: MAT_C 无空间反演，Kramers
简并本就不期待；`mat_c_adjacent_spin_antisymmetry`: 无 Kramers 配对），不要当成
"Kramers 简并已通过"的证据。

### 2.3 解析模型 benchmark（`outputs/benchmarks/`）

`rashba`（6 PASS）、`rashba_dresselhaus`（5 PASS）、`floquet_rashba`
（8 PASS）全部 PASS，无非 PASS 状态。

### 2.4 MAT_B（外部数据，归档证据）— `outputs/benchmarks/mat_b/report.md` / `.json`

汇总：**PASS=6, WARN=2, FAIL=0**。**注意**：`mat_b` 不在
`floquet_soc/benchmarks/__init__.py::BENCHMARKS` 注册表中，仓库也没有 MAT_B 的
config/数据，因此这是**历史运行证据，无法用当前仓库 CLI 复现**，只作记录。

| ID | 检查 | 状态 | 证据 | 类别 | 含义 / 影响 | 解决条件 |
|---|---|---|---|---|---|---|
| W-12 | `mat_b_spn_quality` | **WARN** | spn eig range `[-1.431,+1.431]`，sum-rule `[0.636,6.132]` | 数据 | 赝波函数 .spn（非正交、非自旋完备）→ 自旋纹理仅半定量 | 提供正确的 Wannier 基 .spn |
| W-13 | `mat_b_band_polarization_bound` | **WARN** | max per-band `\|<σ>\|=1.226 > 1` | 数据 | 同上，Pauli 界被违反 | 同 W-12 |

### 2.5 历史 / 验证副本（不得与当前证据混用）

| ID | 来源 | 状态 | 证据 | 说明 |
|---|---|---|---|---|
| H-W-01 | `outputs/MAT_C_verify/validate.md/.json` | **WARN**（历史） | `spin_wannier_trs = 2.000` | 旧 TRS 判据 `max|eig S(-k)+eig S(k)|` 的错误结果；修正后当前值为 **0.0017 PASS**。该副本保留作审计轨迹，不得引用 2.000 |
| H-W-02 | `outputs/MAT_C_verify/` | WARN（历史，重复项） | `spn_spin_sum_rule ∈ [0.719,3.000]`（旧文本） | 与 W-01 同源；汇总 24 PASS / 3 WARN |
| H-W-03 | `outputs/MAT_C_verify/` | WARN（历史，重复项） | `spin_wannier_sum_rule ∈ [2.786,3.000]` | 与 W-02 同源 |
| H-W-04 | `outputs/Pt_verify/validate.md/.json` | WARN ×4（历史，重复项） | 同 W-03…W-06 | phase-2 中间验证副本（TRS 判据已修正，但 WS/ndegen 与 off-grid 检查尚未包含）：23 PASS / 4 WARN；冻结复跑为 **24 PASS / 4 WARN**（见 §1.2） |
| H-W-05 | `outputs/benchmarks_verify/pt/report.md/.json` | WARN（历史） | `pt_hr_reconstruction`（旧措辞）；该版本整体 9 PASS / 1 WARN | 更早版本的 benchmark；band 比较当时记为 PASS（见 H-PASS-01），已被最终 13 PASS / 5 WARN 取代 |
| H-PASS-01 | `outputs/benchmarks_verify/pt/report.md` | **撤回的 PASS**（历史） | `pt_band_interpolation_vs_wannier90` = PASS，nearest-reference median 33.7 meV / max 773.8 meV | 最终验收改用 index-aligned 指标：median 54.1 meV / max 1141.8 meV → **WARN（W-11）**。旧 PASS 已撤回，不得引用 |
| H-W-06 | `outputs/_tests/validate_pre_freeze_2026-10-23.md/.json`（冻结前副本） | WARN（历史） | `spn_pauli_eigenvalue_bound`：eig range `[-1.632,+1.632]`（违反 Pauli 界） | 旧（2026-01）run 的 .spn 数据质量问题；当前 MAT_C 新 run 该检查已是 PASS |
| H-W-07 | 同上 | WARN（历史） | `spn_spin_sum_rule ∈ [0.541,7.962]` | 同上（旧 run 的赝波函数数据） |
| H-B-01 | 同上 | **BLOCKED**（历史） | `spin_operator_wannier_basis`：spn 为 192 带基而 H 为 156 带基，缺 chk/u.mat/u_dis.mat/amn/mmn | 2026-10-22 用户提供同 run 的 `wannier90.chk/eig` 后解除（见 STAGE_A_REPORT §10） |
| H-B-02 | 同上 | **BLOCKED**（历史） | `spin_texture_wannier`：缺失变换文件时拒绝猜测带序 | 同 H-B-01，已解除 |
| H-F-01 | `outputs/pt_audit.json`（phase-1 审计，无 token 字段） | 历史数值 | `kramers_offgrid` median **67 meV** / max **0.89 eV**；`kramers_mesh` max **7.9e-8 eV**；`inter_doublet_gap_meV` max 22.37 eV | 插值修复前的数值；现已被 phase-2 的 W-08 取代（median 0.43 meV / max 4.54 meV）。归档证据，不得引用 |
| H-F-02 | `outputs/Pt/validate_pre_freeze_2026-10-23.md/.json`、`outputs/Pt/pst_pre_freeze_2026-10-23.npz`（冻结前副本） | 历史文件 | Pt validate 旧文件：**23 PASS / 4 WARN**、旧 TRS 判据文本、`ndegen [1,1]`、`H_W-H_hr = 2.19e-14 eV`；Pt pst.npz 旧 run：base collinearity 0.3965、axis dot min 0.345 | 冻结前磁盘上的旧证据（validate 生成于 phase-2 之前；pst 为更早 run）。冻结复跑后当前文件为 24 PASS / 4 WARN（validate）与 base 0.4003 / axis dot 0.285（pst）；**结论不变**（Pt PST 仍 NOT_APPLICABLE）。旧文件保留供审计，不得引用旧计数 |

---

## 3. 收敛 / 未量化状态

| ID | 状态 | 来源 | 证据 | 类别 | 含义 / 影响 | 解决条件 |
|---|---|---|---|---|---|---|
| U-01 | **UNCONVERGED** | `PHOTON_TRUNCATION_REPORT.md`；`outputs/Pt/converge.npz`；`RELEASE_VALIDATION.md` §5/§6；CLI `converge` 输出 | `m_sp=16`：max per-state deficit **1.00**，2 个态 `D_i>1e-3`；`m_sp=32/48`：max deficit `3.9e-14`，0 个态；`accepted_m_sp = 32`；`n_deficit_gt_1e3_m = [2, 0, 0]` | 数值 | 光子窗截断：m_sp=16 时目标能窗内 2 个态几乎丢失全部光子权重。任何 `D_i>1e-3` 的态**不得**用于光子分辨谱/自旋谱权重/PST 类求和；`m_sp=32` 只是当前 Pt/MAT_C 设置的收敛选择，不是普适默认 | 每个材料重跑 deficit 检查；用 `accepted_m_sp` 或更大窗口；受影响态排除 |
| U-02 | 未量化（光子分辨） | `outputs/MAT_C/converge.npz`（旧格式） | 仅含 `status=['PASS']`，**没有** `w_deficit_*` / `accepted_m_sp` 字段；`outputs/MAT_C/` 无 `spectrum.npz` | 数据/数值 | MAT_C 的"收敛 PASS"只覆盖 n_step 与旧版 m_sp 全局量；MAT_C 的光子分辨光谱未做过 deficit 检查 → 记为**未量化**，不等于已收敛 | 用当前 `converge` 重新跑 MAT_C 生成 deficit 字段，并按 U-01 判据处理 |
| U-03 | 近似（数值/定义） | `README.md` 已知限制；`outputs/MAT_C/spin_floquet.npz`；`STAGE_B_REPORT.md` §5 | overlap 匹配纯度 median **0.996**，`>0.8` 占 **88.9%**（即 11.1% 的 k 点纯度 <0.8） | 数值 | 近简并 Floquet 态在 Schur 分解下会混合；低纯度点的单态结论不可靠 | 做简并子空间投影，或剔除低纯度点后再统计 |
| U-04 | **WARN（近似 Ising-like）** | `MAT_C_PST_REPORT.md`；`README.md`；`RELEASE_VALIDATION.md` §5；`outputs/MAT_C/pst.npz` | M=(0.9570,0.0401,0.0029)，collinearity 0.9570；gauge axis dot min 0.998、collinearity spread **0.038**；bootstrap 0.9421–0.9730；near-Γ 0.865 vs far 0.964 | 物理/规范 | MAT_C PST 轴稳定但共线性有 3.8% 规范涨落（近 TRIM 简并）；只能作为**近似** 2D Ising-like 参考，不是精确 PST 常数 | 更大 k 网格、去简并子空间定义、明确规范后重新评估 |

---

## 4. 接口 / 输入状态

| ID | 状态 | 来源 | 证据 | 类别 | 含义 / 影响 | 解决条件 |
|---|---|---|---|---|---|---|
| NI-01 | **NEEDS_INPUT** | `STAGE_C_REPORT.md` §2/§4；`README.md`（Stage C）；`RELEASE_VALIDATION.md` §7；`NEW_MATERIAL_GUIDE.md` §5；`observables/soc_splitting.py::soc_off_difference` | SOC on/off 两套 run 的 win/hr/centres 哈希不一致或文件缺失时返回 NEEDS_INPUT，拒绝"伪减法" | 接口约定 | `H_SOC = H(λ=1)-H(λ=0)` 只在同基组/同规范下有意义；缺输入时框架显式拒绝而不是给错误数字 | 提供同基组、同规范的 SOC-off run（win/hr/centres 一致） |
| B-01 | **BLOCKED** | `PT_HAMILTONIAN_REPORT.md`；`PT_INTERPOLATION_REPORT.md`；`PT_PHASE2_REPORT.md`（Remaining 1）；`PT_ACCEPTANCE_REPORT.md`（Blocked/external）；`RELEASE_VALIDATION.md` §11.1；`README.md` | 官方 Pt `wannier90_hr.dat` 不存在：本机无 wannier90 可执行文件，公开 tutorial 数据也没有 hr.dat | 数据-环境 | 官方插值对比、离网格 Kramers/带结构定量验证全部依赖该文件；Pt 因此停留在 interface benchmark（W-09） | 在 Linux/HPC 上执行 `restart = plot` + `write_hr = .true.` 生成 hr.dat（recipe 见 `PT_INTERPOLATION_REPORT.md`），再跑 Hamiltonian/带结构/Kramers/PST 对比 |
| B-02 | **BLOCKED（代码路径，未触发）** | `floquet_soc/cli.py::_pst_not_applicable` | Pt `pst` 分支在 DFT k-mesh 缺失时打印 `BLOCKED: no DFT k-mesh available for the gauge test` 并返回 2 | 接口约定 | 保留显式拒绝语义；当前 Pt 数据含 win kpoints，故未触发 | 提供含 k 网格的 win/chk |
| B-03 | **BLOCKED（历史，已解除）** | `STAGE_A_REPORT.md` §4/§8 | `.spn`（192 带基）→ Wannier（156 带基）旋转缺 `wannier90.chk`/`u.mat`/`u_dis.mat`/`amn`/`mmn` | 数据-环境 | 2026-10-22 同 run 的 chk/eig 到位后解除；当前 validate 中 `spin_operator_wannier_basis` 为 PASS | 已解决，保留历史记录 |
| NV-01 | **NOT_VALIDATED** | `NEW_MATERIAL_GUIDE.md` §1；`RELEASE_VALIDATION.md` §6；§1.1 N-01 | 有位移 k 网格的 `chk+eig` alias 回退：网格值精确、离网格物理 `NOT_VALIDATED`（自旋算符离网格 Hermiticity 检查直接标 NOT_VALIDATED） | 数值/后端 | 任何 shifted-mesh 材料都不得用离网格结果做定量结论 | 换无位移网格（WS/ndegen 重建）、提供官方 hr.dat，或对具体材料做离网格实测验证 |

---

## 5. 报告层 audit trail（`PT_*` / `STAGE_*` / `MAT_C_*` / `PHOTON_*` / 根目录 md）

> 这些是日期化历史报告，保留原文与原始数字；其中若干计数已被最终验收取代
> （本表逐条注明）。最终结论以 §1–§4 与 `RELEASE_VALIDATION.md` 为准。

| 报告 | 状态 / 结论 | 说明 |
|---|---|---|
| `PT_ACCEPTANCE_REPORT.md` | Level 1 **PASS**；Level 2 **PARTIAL**（MAT_C PASS / Pt WARN）；Level 3 **PASS**；Level 4 **NOT YET**；Pt Benchmark **13 PASS / 5 WARN**；官方 hr.dat **BLOCKED** | 发布级最终结论；Level 4 "NOT YET" 是发布定性（Pt 定量验证未完成），不是测试失败 |
| `PT_PHASE2_REPORT.md` | 历史 "PASS=14 / WARN=3"；**BLOCKED** hr.dat；Remaining limitations 1–5 | 数字为 phase-2 中间结果；冻结版最终 13 PASS / 5 WARN（报告内已加冻结说明）。限制 1–5 仍然有效（hr.dat、参考带设置、离网格 Kramers、MAT_C PST 规范、m_sp 每材料重验） |
| `PT_PHYSICS_AUDIT.md` | 历史 "PASS=14 / WARN=3"；**BLOCKED** hr.dat；SOC/PST **NOT_APPLICABLE**；旧 "48.8/62/126 meV" 已废弃 | 报告内已加冻结说明（最终 13/5）；审计问答 1–6 保留 |
| `PT_KRAMERS_REPORT.md` | 修复前 **FAIL**（median 67 meV / max 0.89 eV）→ 修复后离网格 **WARN 级**（median 0.43 meV / max 4.54 meV）；DFT 网格 PASS | FAIL 是历史数值；当前状态见 W-08。容差 rationale（DFT 1e-6 eV；离网格 median<1 meV、max<10 meV 因 4×4×4 截断）保留 |
| `PT_GAUGE_INVARIANCE_REPORT.md` | 单带 PST 判定 **FAIL**（历史）→ 现在 **NOT_APPLICABLE**；MAT_C PST 规范涨落 | Pt 单带 PST 轴 dot 最低 0.345、invariant spin mean 0.0024；MAT_C 轴稳定 0.998 / 共线性 spread 0.038（见 U-04） |
| `PT_HAMILTONIAN_REPORT.md` | WS/ndegen 修复说明；官方 hr.dat **BLOCKED**；后端标签 "Grid-consistent WS/ndegen reconstruction (Hermitian); official-hr comparison pending" | 见 W-07；修复前非 Hermiticity 1.27 eV 为历史 |
| `PT_INTERPOLATION_REPORT.md` | 官方 hr.dat **BLOCKED**；各插值约定对比表中所有重构都无法复现 `Pt_band.dat`；旧 alias 的"更接近参考"是假象（非 Hermitian/破坏 PT） | 见 W-07/W-11；包含 Linux/HPC 生成 hr.dat 的 recipe |
| `MAT_C_PST_REPORT.md` | MAT_C PST **WARN（近似 Ising-like）** | 见 U-04；数据文件路径已修正为 `outputs/MAT_C/pst.npz` |
| `PHOTON_TRUNCATION_REPORT.md` | `m_sp=16` → 2 个态 **UNCONVERGED**（D_i≈1.0）；`m_sp=32/48` 收敛；production `[n_step=160, m_sp=32]` | 见 U-01；包含 npz 字段清单（`w_deficit_max_m`、`n_deficit_gt_1e3`、`accepted_m_sp`） |
| `STAGE_A_REPORT.md` | 历史 **BLOCKED**（自旋算符/纹理，§4/§8）已被 §10 取代；`.spn` 数据质量 **WARN**；历史测试 18 项 | BLOCKED 记录保留；当前状态 PASS（H-B-01/H-B-02 已解除）。历史 "25 PASS" 是加 off-grid 检查之前的计数，现为 26 |
| `STAGE_B_REPORT.md` | 全部解析检查 PASS；数据近似 ~1e-3；micromotion 差异 8.9e-3（如实报告）；匹配纯度 caveat；25 k 演示网格 | 自旋结论按半定量使用（W-01/W-02）；低纯度点见 U-03；25 k 仅为演示规模 |
| `STAGE_C_REPORT.md` | 解析验证 PASS；SOC on/off **NEEDS_INPUT**；MAT_C 无 Kramers 简并（相关检查视为 N/A）；MAT_C 分裂/PST 半定量 | 见 NI-01、NA（Kramers）；历史 PST 数字 0.945 与最终 0.9570 因网格不同，以最终输出为准 |
| `STAGE_D_REPORT.md` | Pt validate 23/4；Pt benchmark 历史 9/1（nearest 指标）；MAT_C 历史 25 PASS；`static_gap` WARN；m_sp 收敛说明 | 历史计数已被冻结复跑的 **Pt validate 24/4**、**MAT_C validate 26/2**、**Pt benchmark 13/5** 取代（报告内已加冻结说明）；其余限制仍有效 |
| `RELEASE_VALIDATION.md` | §5 WARN 清单、§6 未定量验证（含 `D_i>1e-3` UNCONVERGED 规则）、§7 token policy、§11 已知未解决限制 1–5 | 发布主文档；本登记表与它互补（本表逐条给出来源与解决条件） |
| `NEW_MATERIAL_GUIDE.md` | 新材料的硬性 gate：0 FAIL、WARN 必读、shifted-mesh `NOT_VALIDATED`、PST 规范测试（axis dot<0.99 或 spread>1e-2 → WARN/N/A）、光子 deficit `D_i<1e-3` 否则 UNCONVERGED、`NEEDS_INPUT` 时不得伪减法 | 后续研究必须遵守；所有非 PASS token 必须继续保留 |
| `README.md` | Benchmark 矩阵 + 已知限制（Pt 插值/金属、近简并处理、bcc Fe 候选） | 口径与 `RELEASE_VALIDATION.md` 一致 |
| `benchmarks_data/Pt/README.md` | Pt 数据来源/授权 + hr.dat 缺失说明；参考带偏差已更新为最终 index-aligned 数字 | 数据再分发仅用于框架验证，授权见上游仓库 |

---

## 6. npz / 元数据中内嵌的状态

| 文件 | 字段 | 值 / 含义 |
|---|---|---|
| `outputs/Pt/pst.npz` | `note` | `PST NOT_APPLICABLE: gauge-dependent single-band spins in Kramers-degenerate PT system` |
| `outputs/Pt/pst.npz` | `system_type` | `pt_nonmagnetic`；含 `gauge_collinearity`、`gauge_axis`、`gauge_invariant_spin` 证据 |
| `outputs/Pt/pst_pre_freeze_2026-10-23.npz` | 旧 run 证据 | 冻结前 `pst.npz` 原样副本（base collinearity 0.3965 / axis dot 0.345）；结论同为 NOT_APPLICABLE，见 H-F-02 |
| `outputs/Pt/soc_splitting.npz` | `note` | `Kramers residual / inter-doublet gaps; SOC spin splitting is not defined for a PT-symmetric non-magnetic system`；含 `kramers_delta`、`inter_doublet_gaps` |
| `outputs/Pt/converge.npz` | `n_deficit_gt_1e3_m`, `w_deficit_max_m`, `accepted_m_sp`, `status` | `[2,0,0]`；`[1.0, 3.9e-14, 3.9e-14]`；`32`；`PASS`（PASS 指整体判据，m_sp=16 的 2 个态仍为 UNCONVERGED，见 U-01） |
| `outputs/MAT_C/converge.npz` | `status` | `PASS`（旧格式，无 deficit 字段 → 光子分辨未量化，见 U-02） |
| `outputs/MAT_C/spin_floquet.npz` | `purity` | overlap 匹配纯度（median 0.996；低纯度点见 U-03） |
| `outputs/MAT_C/pst.npz` | `gauge_coll_spread`, `gauge_axis_dot_min`, `gauge_invariant_mean_norm` | 0.038 / 0.998 / 0.035（近似 Ising-like，见 U-04） |
| `outputs/MAT_C/validate.json`、`outputs/Pt/validate.json` | `checks[].status` | 与 §1 一致；`summary` 保留 WARN 计数 |

---

## 7. 状态统计与测试 skip

冻结验收（`RELEASE_TEST_RESULTS.txt`）：**Ran 74 tests, OK (skipped=2)**，
0 failure、0 error。skip 项：

| ID | 状态 | 测试 | 原因 | 类别 | 解决条件 |
|---|---|---|---|---|---|
| SKIP-01 | **SKIP** | `test_spin_wannier.TestCheckpoint.test_read_wannier_spn_dispatch` | 原文写“依赖 `C:\Users\15756\Desktop\wannier90.spn`”，**该描述已过期**（v0.2.0 复核：`tests/` 下已无任何 `C:\`/`Users`/`Desktop` 路径；现状用 `FLOQUET_SOC_FORMATTED_SPN` 环境变量提供 formatted fixture，未设置时 skip） | 数据-环境 | 给出 fixture 或生成脚本；恢复前需同步更新断言（当前 MAT_C spn 为 formatted，旧断言期待 `vasp-binary-spn`） |
| SKIP-02 | **SKIP** | `test_stage_b.TestMAT_CRegression`（setUpClass） | 跨引擎参考 `outputs/_tests_b/old_engine_ref.npz` 缺失（需 `gen_old_engine_ref.py` 生成，脚本未随仓库提供） | 数据-环境 | 在具备旧引擎参考的机器上重新生成参考 npz 后解 skip |

登记条目统计（不重复计 §5 报告中与 §1–§4 同源的引用）：

| token | 当前证据 | 历史/副本证据 | 合计登记条目 |
|---|---|---|---|
| WARN | 14（W-01…W-13 + U-04） | 7（H-W-01…H-W-07） | 21 |
| NOT_APPLICABLE | 2（NA-01、W-10 语义） | 0 | 2 |
| NOT_VALIDATED | 2（N-01、NV-01） | 0 | 2 |
| UNCONVERGED | 1（U-01） | 0 | 1 |
| BLOCKED | 2（B-01、B-02） | 1（B-03） | 3 |
| NEEDS_INPUT | 1（NI-01） | 0 | 1 |
| FAIL | 0 | 2（PT_KRAMERS 修复前、PT_GAUGE 单带 PST） | 2 |
| SKIP | 2（SKIP-01/02） | 0 | 2 |
| 撤回的 PASS（单独记录） | 0 | 1（H-PASS-01） | 1 |
| **合计** | **24** | **11** | **35** |

说明：W-10 作为一行 WARN 记录，同时承载 NOT_APPLICABLE 语义（在两个 token 列
各计一次）；`outputs/Pt_verify` 的 4 个 WARN 与当前 Pt validate 完全同源，计入
H-W-04；`benchmarks_verify/pt` 的 1 个 WARN 计入 H-W-05。

---

## 8. 使用规则（冻结声明）

1. 引用任何数值前先读本表；WARN 不得表述为 PASS，"未量化/近似"不得表述为"已验证"。
2. 历史证据（`*_verify/`、`_tests*/validate_pre_freeze_*`、`pt_audit.json`、
   日期化 `PT_*`/`STAGE_*` 报告）只作审计轨迹；与当前证据冲突时以 §1–§4 为准。
3. 已被取代/撤回的旧结论（H-W-01 的 TRS=2.000、H-PASS-01 的带比较 PASS、
   `pt_audit.json` 的 67 meV 离网格 Kramers、STAGE_A 的 BLOCKED）**禁止再引用**。
4. 新增材料必须按 `NEW_MATERIAL_GUIDE.md` 执行；产生的非 PASS 状态必须继续以
   WARN/NOT_APPLICABLE/UNCONVERGED/BLOCKED/NEEDS_INPUT token 保留，不得用全局
   PASS 计数掩盖。
5. 本快照冻结后如需修改代码/数据，必须新开分支并打新 tag（如
   `v0.1.1-rc1`），不得在 `v0.1.0-rc1` 上就地修改。

---

## 9. v0.2.0-rc1 新增证据（2026-10-26 工作树）

> 本节只登记 v0.2.0-rc1 新增功能产生的证据。§1–§7 的历史条目**不变**：旧材料结论
> （MAT_C/Pt 的 WARN、UNCONVERGED、BLOCKED）一条都没有被升级。

| ID | 状态 | 来源 | 证据 | 类别 | 含义 / 解决条件 |
|---|---|---|---|---|---|
| NEW-01 | **PASS（解析）/ WARN（真实材料）** | `observables/soc_decomposition.py`、`floquet.py soc_decompose`、`tests/test_soc_decomposition.py`（43 项） | analytic 对（Rashba α=0.1 vs α=0）：`H_SOC` 与解析 α(σ×k) 差 **0.0**；slope 与 2α\|k\| 差 **3.5e−18**；R² **1.0**；Δ(λ=0)=**0.0**；soc_fraction **1.0**；CLI 实测 `soc_decompose --config-on/--config-off` → status=OK、method=lambda_decomposition | 数值/接口 | **真实材料 λ 分解仍缺 SOC-off run**：`basis_guard` 只证明结构一致（nw/lattice/Rlist/H 形状），规范一致只能由 `soc_off_difference` 的 win/hr/centres 哈希证明；缺 SOC-off 数据时只给 `spin_projected_split`，自旋不完备即 NOT_VALIDATED |
| NEW-02 | **WARN（无真实文件）** | `core/u_mat.py`、`WannierModel.from_u_mat`、`tests/test_u_mat.py`（27 项） | `v(u.mat)` 与 `chk["v_matrix"]` 差 **0.0**；`from_u_mat` 与 `from_chk_eig` 的 H(k) 在 37 个 k 点差 **0.0**；`u_unitarity 8.9e−14`、`u_dis_isometry 9.1e−15`；formatted/unformatted 各 3 种 header 变体 + 严格元素数校验 | 数据-环境 | 仓库无任何真实 `seedname_u.mat`：字节序与 `u_dis` 行序靠「与 `read_chk` 同构 + 合成 round-trip」验证；拿到真文件后按同一测试口径复核。**不得**据此声称真实 u.mat 已验证 |
| NEW-03 | **PASS 6/6** | `benchmarks/kane_mele.py`、`tests/test_kane_mele.py`（11 项） | Δ(K)=Δ(K′)=**0.259807621135 eV = 3√3λ_SO**（rel err 0）；[H,σ_z]=0（λ_R=0）与 3.0e−2（λ_R=1e−2）；TRS **0.0**；Dirac 线性 3√3（R²=1.0）；Floquet 静态恢复 **2.22e−16**；Sambe vs 演化 **1.547e−13**（非互易点） | 解析 benchmark | 规格原式（NN sin 项）在 Dirac 点恒为 0、打不开能隙；实现用**次近邻 Haldane 项**，docstring 注明 λ_SO 与 λ_SO^H 差 2 倍。上游无 `graphene_KaneMele` 数据，故为解析实现 |
| NEW-04 | **PASS（Pt 实测）** | `core/symmetry.py`、`floquet.py symmetry`、`tests/test_symmetry.py`（20 项） | Pt（chk+eig）：`n_kpts=7`、`kramers_points=3`、`pairs=5`、T-Kramers max dev **2.76e−9**、median **5.8e−11** → PASS；无 −k 配对时返回 `n_pairs=0` 且 `dev=inf`（结构上不可能 PASS） | 物理 | 只做了 TRIM 识别 + T-Kramers 量化；**§5.4 的“点群允许项枚举”未实现**，该项仍为 WARN/GAP |
| NEW-05 | **WARN（结论降级）** | `observables/soc_scan.py --semantic`、`_semantic_scan.py`、`_semantic_report.py`、`tests/test_soc_decomposition.py` | MAT_C Γ/X/S 价带对/导带对劈裂 **0.11–0.41 meV**、Pt **精确 0.0**；全部 < `floquet_match_tol`=5 meV；分类为 `symmetry_forced_exact`（Pt）/`symmetry_forced_residual`（MAT_C）；三维度分离：matching_quality=**PASS**（overlap=w_main=1.0）、label_determinacy=**WARN**、subspace_validity=**WARN** | 物理/语义 | TRIM 或 PT 体系上带边对分裂由对称性强制，0.1–0.4 meV 是插值残差（与 W-08 同源），**不得**称 SOC 劈裂；真实劈裂需在非 TRIM 点测。本层取代“删除 `outputs/`”的做法：不删除、不掩盖，逐条标注可引用级别 |
| NEW-06 | **PASS（实现）/ WARN（运行时未验证）** | `.github/workflows/ci.yml`、`tools/debt_monitor.py` | CI 3 个 job（test/validation-report/token-consistency）；`debt_monitor` 真实仓库 **102 文件 / 23346 行 → P1=4 / P2=108 / P3=12**；`mat_c_spin` 是唯一私有数据依赖，CI 显式跳过 | 工程 | 本机无 GitHub runner：YAML 只做 parse + 内联脚本实跑；首次 push 后核对实际行为 |
| NEW-07 | **PASS（有记录）** | `benchmarks_data/materials/MANIFEST.json`、`tools/fetch_wannier_data.py --verify-existing` | `benchmarks_data/Pt` 与上游 `wannier-tutorials@1ea0739` 的 `data_Pt` **10/10 IDENTICAL**（SHA256）；`wannier-tutorials` **无 LICENSE 文件、README 无许可声明**；`wannier_tools` = GPL-3.0 | 数据-许可 | 上游数据许可状态如实记录：**不**把上游文件随包分发；再分发以上游作者条款为准 |
| NEW-08 | **PASS 374 / SKIP 4 / FAIL 0** | `python -m pytest -q`（2026-10-26） | 34 个测试文件、374 passed / 4 skipped；新增测试文件 8 个（u_mat 27、config_schema 33、soc_decomposition 43、kane_mele 11、symmetry 20、validation_protocol 38、debt_monitor 9、fetch_data 14） | 回归 | 4 个 skip 即 SKIP-01/02 与两个真实数据 skip；无新增 skip |

**v0.2.0-rc1 未升级的任何旧状态**：W-01…W-13、U-01…U-04、N-01、NV-01、NI-01、
B-01/B-02、NA-01 全部保持原 token。新增功能没有“修复”旧材料的物理结论，只新增了
工具与语义层级。


---

## 2026-12-24 整改批次新增状态（不改上方冻结表）

| 项目 | 状态 | 证据/来源 |
|---|---|---|
| BiSb PRB 109,125101 静态 Γ 隙 | PASS（0.395 eV vs 0.37 eV） | `outputs/BiSb/paper_repro_2026-12-24/reference_diff.csv` |
| BiSb 论文 A_F=0.6 的 Chern=±1 | FAIL（当前 ħω=8 eV van Vleck 给 |C|=2，手性与论文所述相反） | 同上；`reproduction.json` |
| BiSb ħω=8 eV 有效模型拓扑准入（A_F=0.5/0.6） | UNCONVERGED（FHS 链路奇异值 0.11–0.19/0.63，连续隙 0.02–0.06 eV） | `outputs/BiSb/paper_repro_2026-12-24/topology_admission.json` |
| BiSb 历史 ħω=0.8 eV、γ=0.10、24×24 算例 | 已复跑；当前实现给出 C=-1、无 k 点 m=0 候选数不足（旧 -13 未再现；见报告） | `outputs/BiSb/historical_case_gamma0.10_hw0.8_2026-12-24.json` |
| MAT_B 旧 η 扫描（ħω=1.5 eV） | 已用包内实现重算，但 van Vleck 高频条件不满足（ΔE≫ħω），仅作方法边界记录，不作物理结论 | `outputs/MAT_B/verdict_2026-12-24/verdict.json` |
| MAT_D 旧 η 扫描 | 同上；另外旧脚本的 MAT_A 中心来源错误已去除，新材料结果与原日志不可逐值比较 | `outputs/MAT_D/remediation_2026-12-24/summary.json` |
| MAT_B/MAT_D 数据文件 | MAT_B `.win` 在原始 hr 目录缺失，借用同晶胞 `MAT_B/xy/wannier90.win`（晶胞与 488 WF 一致）；MAT_B2/MAT_B3/MAT_B4/MAT_B5/MAT_B6 在 `scan_all_gaps.py` 标 MISSING | `outputs/MAT_B/scan_all_gaps_2026-12-24.json` |
| `export_dressed` `wt.in` 下游 | NOT_VALIDATED（未运行 WannierTools/下游计算） | `outputs/_baseline_2026-12-24/export_toy_check3/validation.json` |

## 2026-12-25 第二轮（手性约定更正 + 精确定位）

| 项目 | 状态 | 证据/来源 |
|---|---|---|
| 手性映射 | 已更正：论文右手 η=−1 ↔ `Drive(sign=+1)`；上表 12-24 的“手性相反”为标签错误 | `docs/ROUND2_REPORT_2026-12-25.md` §0 |
| BiSb 静态 Γ 隙 | 0.3950 eV（论文 0.37，+0.025 eV） | `outputs/BiSb/round2_2026-12-25/export_AF0.6_right_v2/validation.json` |
| BiSb van Vleck 临界 A_F | 闭隙在 ≈0.44 与 0.54–0.55（连续全 BZ 最小化，非 0.5）；A_F=0.5 最小 10.0 meV（右）/20.4 meV（左） | `outputs/BiSb/round2_2026-12-25/gapmin_af.csv` |
| BiSb van Vleck Chern | 右：−1(0.47–0.52)→0(0.54)→+1(0.55–0.58)→+2(0.59–0.60)；左反号；nk=24/36/48 一致 | `outputs/BiSb/round2_2026-12-25/scan_af_nk{24,36,48}.csv` |
| 论文 A_F=0.6 C=+1（右） | DIFFERS：本计算 C=+2（符号正确；幅值 2 vs 1） | `docs/ROUND2_REPORT_2026-12-25.md` §2.1 |
| 精确演化 vs van Vleck（Γ） | 一致到 4–24 meV（A_F=0.5 右 129.7 vs 133.5 meV；A_F=0.6 右 52.0 vs 66.8 meV；Bessel p8≡p24） | `outputs/BiSb/round2_2026-12-25/exact_evolution.json` |
| 精确演化 vs van Vleck（Γ 外口袋） | 不一致：van Vleck 近 Γ 口袋 10.0 meV，精确 U(T) 162.7 meV；深带折叠单光子共振 | 同上 |
| 精确 Chern | 未给出：折叠谱无全局准能隙，Sambe m=0 选态不稳定（M=2/3/4、nk=12/18 不一致） | `outputs/BiSb/round2_2026-12-25/floquet_crosscheck.json` |
| 导出 effective_hr.dat 回读 | PASS（最大矩阵元差 4.62e−14 eV、路径带差 5.51e−14 eV；nrpts=1089） | `outputs/BiSb/round2_2026-12-25/export_AF0.6_right_v2/validation.json` |
| `wt.in` 下游 | NOT_VALIDATED（WannierTools 未安装） | 同上 |
| 第二轮旧图恢复 | 完成（Sz 彩图 / 2×3 Fig3 / 风格对比三联图） | `outputs/BiSb/round2_2026-12-25/figs/` |


## 2026-12-25 第三轮（Wannier90→有效模型→WannierTools 全流程、C=1→2 机制、分级策略）

| 项目 | 状态 | 证据/来源 |
|---|---|---|
| WannierTools 下游 `wt.in` | **VALIDATED**：WT `wt.x`（gfortran 16.2.0 + OpenBLAS 0.3.34，sha256 `d6e807ce…f6f`）实际运行 6 个任务（A_F=0/0.56/0.60 × bulk+slab）全部 returncode=0，总 447.3 s | `outputs/BiSb/round3_2026-12-25/wt_runs.json` |
| WT vs Python 能带 | PASS：K–M–Γ–K 183 点最大差 1.6–3.8 neV；WT 输出相对 E_F（偏移 = −E_F = 1.56970 eV） | `comparison_summary.json` |
| WT WCC / FHS Chern | PASS：WT WCC 漂移 −0.989 / −2.000 ⇒ C = 0 / +1 / +2（A_F=0/0.56/0.60）；FHS 同值 | 同上；`docs/ROUND3_REPORT_2026-12-25.md` §1.2 |
| WT vs Python Berry 曲率 | PASS：61×61 网格逐点相关 1.00000，相对 L2 4.7e−5–1.3e−4（补 Wannier 中心 τ 项后重合）；原始积分 0.494/1.932 为欠采样值，两者相同 | 同上 |
| 边缘态（WT 30 层 slab） | BS 侧 |E−E_F|<0.05 eV 态数 27/71/52（权重>0.5），TS 侧无；A_F=0 有非拓扑表面态（净穿越 0） | `AF*_right/wt_slab/slabek.dat`、`comparison.json` |
| C=1→2 机制 | 闭合点 A_F*=0.587222，k*=(0.98007,0.02838)；带 10/11 自旋极化 ⟨S_z⟩ 翻转（轨道字符不变）；Ω_z(k*)·Δ²≈±0.8 eV²Å² 反号，|Ω|∝Δ^{−1.96}；两口袋各 +1/2 ⇒ ΔC=+1 | `mechanism/closure.json`、`mechanism.json`、`characters_vs_af.csv` |
| 分级计算策略 | 已实现 `floquet_soc/workflows/tiered.py`（fast 15 / standard 31 / candidate 61+FHS / critical Nelder–Mead / exact Sambe+演化），5 项测试通过；临界点 31 网格 19.7 meV→61 网格 13.8 meV→critical 9.3 µeV | `tiers.json`、`tests/test_tiered.py` |
| C(A_F) 121 网格复核 | 61 网格在 A_F=0.50 给 −1（max plaquette 129°）、0.54 给 0 而 121 网格给 −1（167°，未收敛）；0.55–0.58 +1、0.59–0.62 +2 经 121 网格复核；0.50–0.53 为 −1 | `tiers_step_highres.json`、`tiers_step_highres2.json` |
| 第三轮图与报告 | 5 张 PNG 图 + 报告（文献复现/软件数值正确性/有效模型物理适用性分别评价） | `outputs/BiSb/round3_2026-12-25/figs/`、`docs/ROUND3_REPORT_2026-12-25.md` |

## 2026-12-25 第四轮（MAT_A / MAT_A：圆偏振光诱导 Floquet 拓扑）

| 项目 | 状态 | 证据/来源 |
|---|---|---|
| MAT_A 模型加载 | PASS：156 自旋 Wannier，112 占据，静态 Y 隙 87.66 meV 与历史一致；`wsvec_use_ws_distance=false` | `configs/mat_a.json`、`outputs/MAT_A/round4_2026-12-25/summary.json` |
| MAT_A 静态直接隙分布 | 最小 88.4 meV，中位 833.3 meV，最大 1221.7 meV（12×12） | 同上 `static_direct_gap` |
| ℏω=8 eV 右手相图（FHS） | **−1 (A_F=0.36–0.37) → +1 (0.38–0.405)**，≤0.35 与 ≥0.41 为 0；0.39：41 网格 C=+1 gap 6.41 meV plaq 48.6°；0.36：41 网格 C=−1 gap 9.32 meV plaq 15.2°；0.37：21/31/41 全 −1 | `topology_fhs_hw8_*.json`、`summary.json` |
| ℏω=1.5 eV 右手 | 0.20–0.22 → **+2**（21/31/41 网格一致，0.20 gap 6.2–7.7 meV）；≤0.19 → 0（0.19 nk31 gap 7.13 meV） | `topology_fhs_hw1.5_*.json` |
| ℏω=0.6 eV 右手 | 0.14–0.15 → **+2**（41 网格 0.14：gap 11.19 meV plaq 57.8°）；0.17 → **−1**（21/31/41 一致，plaq 78–124°，较软）；0.16、0.18、0.20 → 0 | `topology_fhs_hw0.6_*.json` |
| 旋向反号 | sign=−1：8 eV/0.39 → −1；8 eV/0.37 → +1；1.5 eV/0.20 → −2；0.6 eV/0.14 → −2 | `probe/sign_minus_hw*.json`、`summary.json` |
| van Vleck 阶数 | nq=2 与 nq=3 在 4 个确认点完全一致（带隙差 <0.3 meV） | `probe/nq3_hw*.json` |
| 无 τ 对照 | ℏω=8/A_F=0.39：去 τ → C=0（gap 96.1 meV，Y 隙 251.5 meV），含 τ → +1（gap 6.4 meV）；ℏω=1.5/A_F=0.20：去 τ 仍 +2 但 gap 30.2 vs 6.2 meV；去 τ 复刻旧窗口 η=0.05–0.12、nk=8 → 全 0（与 2026-12-11 旧记录一致），η≥0.14 出现 \|C\|=1,2 | `probe/no_tau_check.json`、报告 §3.4 |
| 旧“Chern 恒 0”记录 | 已解释：旧扫描止于 η=0.12（相变在 η≈0.13 无 τ / 0.16 含 τ）+ nk=8 欠分辨 + 无 τ + commutator 顺序反手性；**不是无拓扑** | 报告 §0.3、§3.4 |
| 数值检查 | 厄米 9e−15，G 周期 2.6e−15，解析 vs 数值相位 2e−14 | `summary.json` |
| 报告与图 | 报告 + 2×2 总结图（带隙图 + 三频率 C(A_F)） | `docs/ROUND4_MAT_A_REPORT_2026-12-25.md`、`outputs/MAT_A/round4_2026-12-25/figs/mat_a_floquet_chern_summary.png` |
| 边界 | 仅 van Vleck 有效模型（未做精确 Sambe/演化）；未做 WannierTools/边缘态；ℏω=0.6 eV 低于典型直接隙（展开不受控）；0.3/1.0/2.5/4.0 eV 未做 FHS | 报告 §5 |
