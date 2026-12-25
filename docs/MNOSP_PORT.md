# mNOSP_NLOSimulPack → Python 移植说明

**来源**：`https://github.com/J1an2hou/mNOSP_NLOSimulPack`（西安交通大学 周健课题组，
*Nonlinear optics based simulations from Wannier/TB models*）。
本工作区把其中与 Floquet 拓扑、非线性光学读出相关的核心物理能力移植为
`floquet_soc/mnosp/` Python 包，并接入现有 `floquet.py run` 工作流。

> 引用要求（上游 README）：使用该套函数请引用其 BPV、Floquet engineering
> （*Nano Lett.* **24**, 7311）、spin accumulations、orbitronics 系列工作。

---

## 1. 为什么移植

两条动机，对应本次会话的两个问题：

1. **修 Sambe 路线绕不开的架构缺陷**。Sambe 扩展光子空间需要识别 m=0 光子副本，
   且 Kubo 公式的能量分母必须与速度算符所属矩阵一致。仓库里的
   `Magnus_Hk.m` / `Hk_TimeAve_v2.m` 走的是 **van Vleck 有效哈密顿量**路线，
   始终在原始 Wannier 基里工作，天然没有副本识别与能量口径问题。
2. **补齐"弱光读出"半边**。此前代码库只有 Berry 曲率/陈数/边缘态，
   没有 BPVE、位移电流、注入电流、SHG、光致自旋力矩 —— 这正是周健
   Floquet 论文"强光写入 + 弱光读出"闭环里缺失的部分。

---

## 2. 文件映射表

| MATLAB 文件 | Python 位置 | 说明 |
|---|---|---|
| `MatFuncts/generalized_bessel.m` | `mnosp/bessel.py::generalized_bessel` | `exp(-i n φ) J_n(ρ)` |
| `MatFuncts/FloPhase_ave.m` | `mnosp/bessel.py::floquet_phase_components` | 全部 q 分量的 Peierls 相位，流式时间积分 |
| `MatFuncts/Magnus_Hk.m` | `mnosp/van_vleck.py::van_vleck_hk` | 一阶 1/ω 有效哈密顿量 |
| `MatFuncts/Hk_TimeAve_v2.m` | `mnosp/van_vleck.py::van_vleck_hamiltonian` | `H_eff` 及其一阶、二阶 k 导数 |
| `Wan2Bands.m` / `Wan2Optics.m:buildHk` | `mnosp/kinematics.py::build_hk` | H(k)、dH/dk、d²H/dk² 解析式 |
| `calc_vmn.m`, `calc_rmn_omn.m`, `calc_wmn.m` | `kinematics.py` | 速度、Berry 联络、二阶导矩阵元 |
| `calc_rdk.m`, `calc_Imn.m` | `kinematics.py` | 协变 k 导数、位移电流被积函数 |
| `delta_funct.m`, `PV_inverse.m`, `comm.m`, `voigt.m` | `kinematics.py` | 洛伦兹展宽、主值、对易子、Voigt 索引 |
| `find_FermiLevel.m` | `mnosp/fermi.py::find_fermi_level` | 按价电子数二分定位 E_F |
| `band_gap.m`, `band_gap_EF.m` | `mnosp/fermi.py` | 直接/间接带隙、有限温度 E_F |
| `ShiftCurrent.m`, `calc_nle_shift.m` | `mnosp/responses.py::shift_current` | 常规(LPL)/磁(CPL)位移电流 |
| `InjectCurrent.m`, `calc_nle_inj.m` | `mnosp/responses.py::injection_current` | 注入电流（charge/spin） |
| `SHG_tensor.m` | `mnosp/responses.py::shg_tensor` | i 型(T-even)/c 型(T-odd)，三重循环已向量化 |
| `bpv_vgauge_voltage.m` | `mnosp/responses.py::bpv_voltage` | 非周期方向速度规范 BPV |
| `OptSpintork_inj.m`, `OptSpintork_shift.m` | `mnosp/spin_torque.py` | 光诱导自旋力矩（注入型/位移型） |
| `calc_sp.m`, `calc_torque_sp.m` | `mnosp/spin_torque.py` | 自旋算符、`T = [s,H]/(iħ)` |
| `getwanhr_layer.m` | `mnosp/layer.py::layer_projectors` | `_centres-layer.xyz` 层标签 → 投影算符 |
| `Polarization_Wilson.m`, `_layer.m` | `mnosp/layer.py` | Berry 相极化 / 层分辨（诊断性） |
| `BandEnk2Spectrum.m` | `mnosp/spectrum.py` | 洛伦兹展宽 ARPES 谱，**只输出 PNG** |
| `k_mesh_BZ.m`, `k_path_highsym.m` | `mnosp/kmesh.py` | BZ 网格 / 高对称路径 |

### 未移植（及理由）

| 类别 | 代表文件 | 理由 |
|---|---|---|
| 表面格林函数 / 递归自能 | `SpectralFunct_SemiInf*.m`, `Floquet_Recursive_SelfEnergy.m`, `BPV_GreenFuct.m` | 依赖 slab 主哈密顿量 `BlockHam_*` 组装，属独立子系统；现有 `observables/edge.py` 已覆盖纳米带边缘谱 |
| 轨道磁矩 / 现代极化理论 | `calc_orb_*.m`, `calcOrbMoment_MT_v2.m` | 需要轨道角动量算符表（`orbital_seq`），本工作区无对应输入 |
| TB 建模辅助 | `TB_*.m`, `readlattice.m`, `rotate_latt.m`, `J_angular.m` | 现有 `WannierModel` 已直接读 `.win`/`_hr.dat`/centres |
| 磁阻尼 / SOT / 平面霍尔 | `GilbertDamping.m`, `SOTtorkance_proj.m`, `PlanarHall.m`, `SpinOrbPumping*.m` | 与当前 Floquet/SHC 目标无关 |
| 画图脚本 | `plotting_*.m` | 已用项目出版风格（`plot_style.py`）重写 |
| `MatFuncts/main.m` | 无 | 仅为参数模板；由 `configs/inputs/*.in` 与 `calc = mnosp` 取代 |

---

## 3. 与 MATLAB 不一致 / 需要留意的约定

1. **索引全部 0-based**。MATLAB 的 `direct = [a,b,c,d]` 用 1–3；Python 用 0–2，
   第 4 列 `d` 仍按 1–3 传入后内部减 1。
2. **规范（gauge）**。`WannierModel.Hk` 用 `exp(2πi k·R)`；MATLAB `buildHk` 用
   `exp(i (R·a - (τ_i-τ_j))·b_k)`，两者差一个 k 依赖幺正变换。
   `build_hk(..., include_centres=True)` 提供 MATLAB 口径；默认与 `model.Hk` 一致，
   保证解析导数是 H(k) 的精确导数。
3. **`generalized_bessel.m` 注释笔误**。文件头写 `J_n(0,a) = i^n j_n(a)`，
   实际代码 `cart2pol(0,a) → φ=π/2` 给出 `(-i)^n j_n(a)`。移植遵循**代码**，
   并加了负值阶与幅值恒等式的测试。
4. **`FloPhase_ave.m` 签名不同步**。`Hk_TimeAve_v2.m` 以 10 个参数调用它，
   而仓库里 `FloPhase_ave.m` 只接受 7 个。为避免继承这个歧义，
   `floquet_phase_components` 直接对 `H(k,t)` 做时间平均（与 `peierls.py` 约定一致），
   解析 Bessel 形式保留为 `analytic=True` 的交叉校验。
5. **对易子方向（2026-12-24 修正）**。`Magnus_Hk.m` 的 `H_q` 用共轭时间相位，
   所以它把一阶项写成 `[H_{-q}, H_q]/(qω)`；本移植的 `H_q`
   （`floquet_phase_components` 用 `exp(-iqωt)` 投影）是
   `H(t) = Σ_q H_q e^{+iqωt}` 的系数，正确的一阶项是
   `[H_q, H_{-q}]/(qħω)`，与 `solvers/effective.py` 及独立基准
   `tests/reference/floquet_reference.py` 一致。早期移植直接照抄 MATLAB
   的次序，使对易子整体反号（圆偏振手性翻转）；2026-12-24 已改正并由
   回归测试锁定。两种次序**不是** “q→−q 等价”，交换会整体反号。
6. **`find_FermiLevel` 依赖 k 网格覆盖真实带边**。BiSb 的带边在 Γ；
   用不含 Γ 的 Monkhorst–Pack 12×12 网格会得到虚假的 0.654 eV 间接带隙，
   含 Γ 的网格给出正确的 0.3827 eV 直接带隙。`calc = mnosp` 用 `mesh2d`（含 Γ）。
7. **层分辨 Wilson loop 不可信**。`Polarization_Wilson_layer.m` 原文有作者
   BIG WARNING：层投影方案可能不正确。移植保留该行为但仅作诊断；
   单层（`lproj = I`）必须严格还原无投影结果，已写入测试。
8. **只输出 PNG**。所有绘图（`spectrum.plot_spectrum`、`run_calc_mnosp`）强制
   `.png`，PDF/SVG 一律拒绝。

---

## 4. 用法

### 4.1 输入文件工作流（推荐）

```bash
python floquet.py run configs/inputs/bisb_monolayer_optics.in \
    --outdir outputs/BiSb_optics
```

`configs/inputs/bisb_monolayer_optics.in` 是模板。关键键：

```
calc          = mnosp
opt_nk        = 5 5          # 含 Gamma 的 k 网格
opt_eta       = 0.05         # 展宽 (eV)
opt_hv_min    = 0.1
opt_hv_max    = 3.0
opt_n_hv      = 30
opt_ne        = 12           # 价电子数 → 自动定位 E_F
opt_solver    = static       # 或 van_vleck（光缀饰能带）
```

`calc = mnosp` 输出 `optics.npz` 与 4 张 PNG（位移电流、注入电流、SHG、
光致自旋力矩），并给出 `mnosp.md` 报告。

### 4.2 Floquet 拓扑里用 van Vleck 求解器

```
topo_solver   = van_vleck
topo_n_harm   = 1           # 用作 van Vleck 的 nq
n_step        = 120         # 时间积分点数，越大越准但越慢
```

`hamiltonian_fn(..., solver="van_vleck")` 已注册；`chern_states`、
`berry_curvature_mesh` 等无需改动即可使用（它不在扩展光子空间，
所以 `eigenpairs` 的 raw 本征值就是物理能量）。

### 4.3 直接 Python API

```python
from floquet_soc.mnosp.fermi import find_fermi_level
from floquet_soc.mnosp.kinematics import band_kinematics
from floquet_soc.mnosp.responses import shift_current

mu, gap = find_fermi_level(Enk, ne_per_cell=12)      # 不假设 E_F = 0
kin = band_kinematics(model, k, eta=0.05, ef=mu)
hv = np.linspace(0.1, 3.0, 60)
direct = np.array([[0, 0, 0], [0, 0, 1]])           # LPL / CPL
sigma = shift_current(kin, hv, direct)                # (ndir, nhv, nlayer)
```

---

## 5. 本次修复的两个 bug（回归证据）

| bug | 根因 | 修复 | 证据 |
|---|---|---|---|
| Sambe Berry 求和规则 FAIL | `_kubo_sum` 用 `Ebar = E - ħω⟨m⟩` 作分母，但速度算符来自原始 Sambe 矩阵；Ebar 不是其本征值，制造 `|ΔE| ~ 1e-6` 伪近简并，把厄米性残差放大约 1e10 倍 | 新增 `eigenpairs_full` 返回 raw eigenvalues；`berry_curvature_mesh` / `spin_curvature_mesh` 的 Kubo 用 raw ev，`energies` 仍保留 Ebar 作能量轴 | 修复前某 k 点 Berry 曲率出现 ±3414，修复后 O(1)；BiSb 9×9 求和规则从 0.0758 降到 **−2.8×10⁻⁷ (PASS)** |
| `topo_pmax` 从未生效 | `fourier_components` 硬编码 `pmax = n_harm`，`hamiltonian_fn` / `effective_hamiltonian` 也未向下传递 | `fourier_components(..., pmax=None)` 独立控制 Fourier 截断，`n_harm` 只管光子块数；三条路径贯通 | 新测试断言 `pmax=7` 返回 ±7 阶分量，且强驱动下 `pmax=1` 与 `pmax=6` 的 Sambe 矩阵显著不同 |

---

## 6. BiSb 实测（本次会话）

`D:/Floquet/test` 的 Wannier 数据（26 WF，149 个 R 向量，a = 4.228 Å）：

- `find_fermi_level(Wannier 能带, ne=12)` → **E_F = −1.5708 eV**，
  Γ 点直接带隙 **0.3827 eV**（VBM −1.7649 / CBM −1.3821），与用户判断一致。
- 静态 Chern = 0；Sambe 求和规则 −2.8×10⁻⁷；van Vleck（ħω=8 eV, nq=1）
  C = 0、求和规则 7.5×10⁻¹²，与静态一致。
- `calc = mnosp` 输出 7 组二阶响应谱全部有限；位移电流在 ~0.4 eV
  （带边）出现共振峰，物理上合理。

### 仍需注意

- Sambe 的 AHC 在弱驱动/近简并参数区仍可出现非物理大值（如 82 e²/h）；
  求和规则 PASS 只证明 Kubo 口径自洽，**不等于该参数区的物理结果可信**。
  谈复现请用 van Vleck 与 Sambe 交叉验证，并做 ħω / kA 收敛扫描。
- `wannier90.spn` 仍缺失：自旋陈数、SHC、层分辨自旋响应无法定量。
  所有自旋类响应目前用 `kron(I_orb, σ/2)` 的解析 Pauli 算符，属模型级估计。
- SHG 的纯带间三重循环已向量化为 `(l,n,m)` 张量，26 WF 可在分钟级完成；
  但混合项含 `1/(o-ω)`，展宽 `eta` 过小时仍会有数值尖峰。


---

## 7. self_energy 三文件调用者与分块消元对照（2026-12-24）

- `mnosp/self_energy.py`：唯一被 `observables/topology.py::hamiltonian_fn(solver="self_energy")`
  调用的自能实现（`cached_recursive_self_energy`，在 Wannier 基下迭代，`E` 取排序后的
  本征值）；`tests/test_self_energy.py` 直接测 `recursive_self_energy_hamiltonian` 与缓存版一致。
- `mnosp/self_energy_basis.py`：把 `H_{+-1}` 旋转到 `H0` 本征基后再迭代（修正 MATLAB
  把本征值对角阵与 Wannier 基矩阵混用的规范问题）。当前无生产调用者，仅由
  `tests/test_self_energy.py::TestSchurComplementEquivalence` 锁定其与显式 Schur 方程一致。
- `mnosp/self_energy_fixed.py`：把分辨能固定为裸 `E0`（不随迭代更新），用于 BiSb 上
  原本征值排序跳变造成的 0.17 eV 不连续问题；当前无生产调用者，仅由同一测试类验证
  （收敛解满足对 `±1` 光子扇区做分块消元后的嵌套 Schur 方程；注意该三扇区表达式
  本身非显式厄米，实现取 `(S+Sdag)/2`，测试按此比较）。
- 分块消元形式：`F_mn = H_{m-n} + m*hw*delta`；令 `P={0}, Q={+1,-1}`，
  `Sigma = H1 (E-hw-H0-S1)^-1 H_-1 + H_-1 (E+hw-H0-S_-1)^-1 H1`，
  `S1 = H_-1 (E-H0-Sigma)^-1 H1`，`S_-1 = H1 (E-H0-Sigma)^-1 H_-1`。
  `nsc=1` 的 basis/fixed 输出与用 `peierls_fourier_components(pmax=1)` 手搭的嵌套
  resolvent 在 1e-8 内一致（新测试）。
