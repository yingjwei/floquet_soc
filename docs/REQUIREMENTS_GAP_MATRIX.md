# 需求–代码差距矩阵（floquet_soc v0.2.0-rc1 工作区）

> 判定口径：**PASS** = 有独立 benchmark/数值容差；**WARN** = 有实现与内部自洽检查，但缺独立验证或输入；**GAP** = 未实现；**N/A** = 明确不在当前阶段。
> 证据以仓库代码/测试/`floquet.py` 命令为准，不以“图看起来合理”为依据。
> v0.2.0-rc1 变更行以 **⟨v0.2⟩** 标注；数字全部来自本工作区实跑（命令见证据列）。

| 规格条目 | 当前状态 | 证据 | 缺口 / 下一步 |
|---|---|---|---|
| 2 输入解析：win/hr/centres | **PASS** | `core/wannier.py`；`tests/test_stage_a.py`；`validate` | — |
| 2 输入解析：spn 基组识别 | **PASS** | `core/spin_operator.py::read_wannier_spn` 读 VASP 记录；`num_bands != num_wann` → `vasp-bands` | — |
| 2 变换文件：`.u.mat`/`.u_dis.mat` | **PASS（合成等价）/ WARN（无真实文件）** **⟨v0.2⟩** | 新增 `core/u_mat.py`（formatted + unformatted 双探测）、`WannierModel.from_u_mat`、`spin_operator.resolve_transform_files`（显式 config → seedname 派生 → `wannier90.*`）；`tests/test_u_mat.py` 27 项：`v(u.mat)` 与 `chk["v_matrix"]` 差 **0.0**、`from_u_mat` 与 `from_chk_eig` 的 H(k) 在 37 个 k 点差 **0.0**、`u_unitarity 8.9e−14` | 仓库里没有任何真实 `seedname_u.mat`：字节布局靠多 header/记录变体探测 + 明确报错兜底；`u_dis` 行序按与 `read_chk` 同构实现（合成 round-trip 验证）。拿到真实文件后按同一测试口径复核 |
| 2 自旋旋转 `S_W=v†S v` | **PASS（三材料验证）** | MAT_C 156、Pt 18、MoSSe 34；H_W−H_hr ≤2.3e−5 eV；离网格厄米 ≤1.1e−15；旋转路径现在有 `chk` 与 `u.mat(+u_dis)` 两种，`metadata.v_source` 记录用了哪种 | 磁性子空间自旋算符仍未测 |
| 2 自旋矩阵检查 | **PASS** | `validate_spin_matrices`：厄米、实对角、特征值界、ΣS²；u.mat 路径新增 `u_mat_unitarity`/`_isometry`/`u_mat_hamiltonian_consistency` 等 9 项检查 | 自旋算符来源/哈希已由 `provenance` 记录 |
| 2 与 DFT 自旋交叉验证 | **WARN** | `MOSSE_DFT_SPIN_COMPARE.md`：方向 RMS 0.0082、Sz corr 0.9991；能量偏移 −3.5 meV；DFT \|S\|≤0.78 | 需确认 DFT 输出归一化；K′ 不在 DFT 网格。`validation/protocol.py::TOLERANCES` 已把这些数字登记为容差，但该维度**故意不注册**幅度容差（宁缺不编数） |
| 3 方法 A 直接演化 | **PASS** | `solvers/evolution.py`；`tests/test_stage_b.py` | — |
| 3 方法 B Sambe | **PASS** | `solvers/sambe.py`；与 A 对照测试；新增用 Kane–Mele 在**非互易**驱动下对照（1.5e−13 eV） | 高维截断自动选择可加强 |
| 3 方法 C 高频有效 | **PASS（有适用条件）** | `solvers/effective.py`；收敛 benchmark | 低频/强共振自动拒绝策略需显式化 |
| 3 ε_F / Ē_F / E_eff 区分 | **PASS（代码/文档）** | `spectral.py`、`floquet_spin.py` 返回分字段 | 报告层需统一避免混称 |
| 4 驱动接口 | **PASS（Peierls）** | `drives/peierls.py`：ω、E0/γ、linear/circular/elliptical、φ、e1/e2、sign | `drives/custom.py`、onsite/hopping 调制、周期 Zeeman、H_drive(t) 未实现 |
| 4 参数批量扫描 | **PASS（部分）** | `scan`、`converge`、`floquet_points` | 扫描结果统一 schema/图集需完善 |
| 5.1 SOC-related splitting | **WARN** | `soc`、`soc_splitting.py`、Rashba benchmark | 自动区分 SOC/轨道杂化/光子复制未实现；报告只能用“spin-related spectral splitting” |
| 5.2 静态/Floquet 自旋纹理 | **PASS** | `spin_texture`、`spin_floquet`；Rashba benchmark；micromotion 平均 | 多带近简并子空间表示已有 `reliable` 标记 |
| 5.2 spin-resolved A^{S_i} | **PASS（实现）** | `spin_spectral_density`；带符号/非负分离 | 缺独立解析 benchmark（建议加 2-band 磁模型） |
| 5.3 PST 指标/旋转 | **PASS** | `pst.py`、Rashba/RD benchmark；主轴本征矢 | 缺真实材料 PST 对照（无可靠 DFT 自旋纹理覆盖） |
| 5.4 有效 SOC 项/对称性约束 | **WARN** **⟨v0.2⟩** | 高频 `H_eff`、Rashba 拟合已实现；新增 `core/symmetry.py::kramers_points / trs_partner_deviation / symmetry_breaking_report` 与 `floquet.py symmetry`：Pt 实测 T-Kramers 残差 max **2.76e−9**（5 个 {k,−k} 对，含 3 个 TRIM）→ PASS | 点群允许项枚举、Dresselhaus/高阶拟合模板、磁交换分离仍未实现（本项**未闭环**） |
| 5.5 SOC-on/off 与 λ 分解 | **PASS（解析）/ WARN（真实材料无 SOC-off run）** **⟨v0.2⟩** | 新增 `observables/soc_decomposition.py`（`basis_guard` / `soc_matrix` / `lambda_scan` / `spin_projected_split` / `decompose`）+ `floquet.py soc_decompose`；analytic 对：`H_SOC` 与解析 α(σ×k) 差 **0.0**、slope 与 2α\|k\| 差 **3.5e−18**、R² **1.0**、Δ(λ=0)=0、soc_fraction 1.0；`tests/test_soc_decomposition.py` 43 项 | 真实 λ 分解需要同基组 SOC-off Wannier run：`basis_guard` 只证明结构一致，规范一致要靠 `soc_off_difference` 的 win/hr/centres 哈希；缺 SOC-off 数据时只能用 `spin_projected_split`（自旋不完备即 NOT_VALIDATED，绝不报 OK） |
| 5.x < 5 meV 间隙材料的语义精度 | **PASS（实现）/ WARN（结论降级）** **⟨v0.2⟩** | 新增 5 类语义分类（`single_band_valid` / `symmetry_forced_exact` / `symmetry_forced_residual` / `near_degenerate_subspace` / `insufficient_evidence`）+ 三维度分离（matching_quality / label_determinacy / subspace_validity）+ `soc_scan --semantic` 写 `soc_scan_semantic.md`；MAT_C 实测 Γ/X/S 的价带对/导带对劈裂 0.11–0.41 meV 全部 < 5 meV，Pt 为**精确 0.0**（PT 强制 Kramers） | 该层的产出是**结论降级**而不是结论升级：TRIM（或 PT 体系）上带边对的分裂由对称性强制，测到的 0.1–0.4 meV 是插值残差，不得称 SOC 劈裂；真实 SOC 劈裂需去非 TRIM 点测。取代了旧的「删除 `outputs/` 目录」做法 |
| 6 Benchmark 1（无 SOC 自旋简并） | **PASS** | `benchmarks/spin_degenerate.py` 3/0 | — |
| 6 Benchmark 2（Rashba） | **PASS** | `benchmarks/rashba.py`；ΔE=2αk、自旋锁定 | — |
| 6 Benchmark 3（Rashba+RD） | **PASS** | `benchmarks/rashba_dresselhaus.py`；PST/PSH | — |
| 6 Benchmark 4（Kane–Mele） | **PASS 6/6** **⟨v0.2⟩** | 新增 `benchmarks/kane_mele.py`（注册进 `BENCHMARKS`，`floquet.py benchmark --which kane_mele` exit 0）；带隙 Δ(K)=Δ(K′)=**0.259807621135 eV = 3√3λ_SO**（rel err 0）、[H,σ_z]=0（λ_R=0）、TRS 0.0、Dirac 线性 3√3（R²=1）、Floquet 静态恢复 2.2e−16、Sambe vs 演化 1.5e−13 | 规格原式（NN 的 sin 项）在 Dirac 点恒为 0、打不开能隙；实现改用**次近邻 Haldane 项**并在 docstring 说明归一化（λ_SO vs λ_SO^H 差 2 倍）。上游 tutorial 里**不存在** `graphene_KaneMele` 数据，故本 benchmark 为解析实现 |
| 6 Benchmark 5（磁性 SOC） | **PASS** | `benchmarks/magnetic_soc.py` 4/0（Γ 交换 2M、有限 k SOC） | 多带磁性 Wannier 仍缺（上游 `bcc_Fe` 只有 QE 输入，无 hr/chk/eig/spn） |
| 6 Benchmark 6（MAT_C 真实 Wannier） | **PASS/WARN** | `benchmarks/mat_c_spin.py`；MAT_C 回归 | 156 轨道全量开销大，CI 用小 kmesh |
| 6 Benchmark 7（跨材料） | **PASS（Pt）** | `benchmarks/pt.py`；18 Wannier、chk+eig；`benchmarks_data/Pt` 与上游 `2022_05_Trieste/DAY2_WBERRI/advanced/spin_hall/data_Pt` **逐文件 SHA256 一致（10/10 IDENTICAL）** | 还需一个不同轨道数/点群材料做“无需改核心”验证 |
| 7 数值检查 1–15 | **PASS（多数）** | `validate`、stage A–D tests、benchmark reports；`validation/protocol.py` 把 16 项容差登记成可审计注册表 | 光子扇区归一化/折叠规范不变性需单列回归；近简并统一用子空间 |
| 8 架构目录 | **PASS** **⟨v0.2⟩** | `core/drives/solvers/observables/workflows/benchmarks/validation/tools/tests`；新增 `core/config_schema.py`、`core/u_mat.py`、`observables/soc_decomposition.py`、`benchmarks/kane_mele.py`、`validation/{protocol,report}.py`、`tools/{debt_monitor,fetch_wannier_data}.py` | `drives/custom.py` 仍缺；`observables/soc_fitting.py` 未独立 |
| 8 CLI 命令 | **PASS** **⟨v0.2⟩** | 新增 `soc_decompose`、`symmetry` 两个子命令，`soc_scan --semantic`；全部走 `--config` | 命令统一 `--config` schema 文档化已由 `docs/DEVELOPER_GUIDE.md` 覆盖 |
| 8 元数据/可复现 | **PASS（新增）** | `floquet.py provenance`：版本、config/输入 SHA256、numerics、spin source；`benchmarks_data/materials/MANIFEST.json` 记录上游 repo/commit/license/校验结果（`python tools/fetch_wannier_data.py --dry-run --verify-existing`） | provenance 仍需注入所有 JSON 输出 |
| 9 阶段 A 验收 | **PASS（带 WARN）** **⟨v0.2⟩** | 见 `PHASE_A_ACCEPTANCE.md`；其 §4 的 `.u.mat/.u_dis.mat 兼容 = GAP` 已被 `core/u_mat.py` 关闭（合成等价证据见本表第 3 行） | DFT 幅度归一化；真实 u.mat 文件 |
| 9 阶段 B | **PASS（解析+Rashba）/ WARN（MAT_C,Pt）** | `PHASE_B_ACCEPTANCE.md`、`PHASE_B_SUBSPACE_AND_BENCHMARKS.md` | MAT_C/Pt 单带标签不可用（已由 5.x 语义层接管）；磁性 Wannier 缺 |
| 9 阶段 C | **WARN（真实材料）** **⟨v0.2⟩** | SOC splitting/PST/Rashba 拟合 + 新增 SOC-on/off λ 分解（解析 PASS）+ Kramers/T-Kramers | 真实材料 λ 分解缺 SOC-off run；点群允许项枚举缺 |
| 9 阶段 D | **WARN → 大幅收窄** **⟨v0.2⟩** | 多 benchmark（8 个，含 Kane–Mele）、CLI、scan/converge、新增 `.github/workflows/ci.yml`（3 job）与 `validation/report.py` 统一 PASS/WARN 报告 | 跨材料第二例仍缺；CI 运行时未在本机验证（无 runner） |

## §10 长期维护机制（v0.2.0 新增，不在原规格编号内）

| 条目 | 状态 | 证据 | 备注 |
|---|---|---|---|
| 编码标准 | **有** | `CODING_STANDARDS.md`（501 行）：命名、依赖方向（含实测偏差 D-1…D-7）、docstring 四段式、token 词表、测试要求、禁止清单 | 偏差 D-1…D-7 是**现存**问题，逐条给了文件:行号 |
| 开发者指南 | **有** | `docs/DEVELOPER_GUIDE.md`（610 行）：架构、三条 MINIMAL 输入路径、新增 benchmark/observable/check 流程、API 示例、8 类坑、发布检查单 | 命令均实跑过 |
| 技术债务监控 | **有** | `tools/debt_monitor.py`：真实仓库 102 文件 / 23346 行 → P1=4 / P2=108 / P3=12，exit 1（P1>0）；`--max-p1` 可配 | 已知 P1：`cli.py` 2107 行、`core/wannier.py` 1146 行、`tests/test_stage_a.py` 18 行重复块、`spin_plot.py` 吞异常 4 处 |
| CI/CD | **有（未在 runner 上验证）** | `.github/workflows/ci.yml`：`test`（矩阵 + junit artifact）、`validation-report`（benchmark + 债务扫描 + artifact）、`token-consistency`（`outputs/` 不存在时 exit 0） | `python -m floquet_soc.benchmarks` 无 `__main__.py`，CI 用内联 `BENCHMARKS` 调用；`mat_c_spin` 是唯一私有数据依赖，CI 显式跳过 |
| 数据获取自动化 | **有** | `tools/fetch_wannier_data.py`：默认 dry-run、逐文件 `git show` 提取（Windows 下 `:` 文件名使整树 checkout 失败）、按材料校验 required files、写 MANIFEST（含 license） | 上游实测：`data_Pt` 存在且与仓库内一致；`graphene_KaneMele`/`bcc_Fe` **不存在**（后者只有 QE 输入）→ 登记为 `absent-upstream` 而非静默跳过 |
| 数据许可 | **已知且有记录** | `wannier-tutorials`：**无 LICENSE 文件、README 无版权/许可声明** → MANIFEST 记 "none declared upstream"，不随包分发；`wannier_tools`：GPL-3.0（MANIFEST 记传染性提示） | 仓库现有 `benchmarks_data/Pt` 即来自前者，来源与字节一致性已记录 |

## 下一阶段优先级（按规格顺序）

1. **真实 `.u.mat` 验证**：拿到带 `write_u_matrices` 输出的 run（或在上游找一个真文件），按 `tests/test_u_mat.py` 的口径复核 byte layout 与 `u_dis` 行序。
2. **真实 SOC-off Wannier run**：λ 分解在真实材料上目前只能返回 `NEEDS_INPUT`（同基组/同规范要求）；有匹配的 SOC-off run 后 `soc_decompose --config-on/--config-off` 即可直接出 λ 表。
3. **磁性 Wannier 材料**：`bcc_Fe` 上游只有 QE 输入（`2022_05_Trieste/DAY1_W90/ex6`），需要自己跑 wannier90；这是 Benchmark 5 多带版的唯一缺口。
4. **点群允许项枚举（5.4）**：从高频 `H_eff` 出发按点群枚举允许项；Rashba/Dresselhaus/高阶拟合做成可配置模型。
5. **跨材料第二例**：选不同轨道数/点群 Wannier 数据（候选：`Weyl3D_hr.dat`、`silicon_hr.dat`、`WSe2_1Tprime`），验证只改 config。
6. **CI 运行时验证**：本机无 runner，YAML 只做了 parse + 内联脚本实跑；首次 push 后核对 3 个 job 的实际行为。
7. **债务 P1 清理**：`cli.py`/`wannier.py` 的模块拆分（`debt_monitor` 已把它们排到最前）。
