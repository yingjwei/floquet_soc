# 拓扑诊断指南（TOPOLOGY_GUIDE）

本文档定义 `topology` / `edge` / `scan_topology` 三个计算的物理口径、单位、
符号约定与已知限制，并给出与两篇交错磁论文
（*Nano Lett.* **2026**, 26, 12171 — Fe₂Te₂O；*Nano Lett.* **2026**, 26,
11827 — V₂SSeO）的逐项对应。

## 1. 计算什么

| 量 | 定义 | 单位 | 论文对应 |
|---|---|---|---|
| Chern 数 C | Fukui-Hatsugai 方格求和，占据态 | 无量纲 | 两篇的 QAH 判据 |
| Berry 曲率 Ω(k) | Kubo，速度算符 v=∂H/∂k 有限差分 | 分式坐标下无量纲 | 两篇 Fig 的 Ω(k) 分布 |
| AHC σ_xy(E) | 累计 Chern C(E) | e²/h | 论文 Fig S5 / Fig 3b |
| 自旋 Chern C_s | Prodan 投影自旋算符 P·s_z·P 分扇区 | 无量纲，C_s=(C₊−C₋)/2 | 11827 的 QSH 判据 |
| SHC σ^S_xy(E) | 自旋流算符 J_x^S={v_x,s_z}/4 的自旋 Berry 曲率 | e/2π（论文口径 σ^S_xy=(e/2π)C_s） | 11827 Fig 4b |
| 边缘谱 A(k,E) | 半无限纳米带迭代 Green 函数（Sancho-Rubio） | 1/eV | 两篇的手性/螺旋边缘态 |

## 2. 三个求解器（论文方法对应）

| solver | 哈密顿量 | 适用 | 论文 |
|---|---|---|---|
| `static` | H(k)，不加光 | 静态基准 | 11827 的 SOTI 基线 |
| `effective` | van Vleck H_eff = H₀ + Σ_{n≥1}[H_n,H_−n]/(nħω)（含二阶） | 高频 ħω ≫ 带宽 | 12171（ħω=12 eV） |
| `sambe` | 扩展空间 Floquet 矩阵，物理态按平均能量 Ē=⟨H_F−ħωN_ph⟩ 选 | 任意频率（精确） | 11827（ħω≈0.15–0.19 eV） |

`edge` 计算的 `effective` 链由光子分量 [H_p,H_−p] 在 R 盒上的**精确 FFT 卷积**
得到实空间 H_eff(R)；`sambe` 链的层矩阵携带全部光子指标（dim = n_w·(2n_h+1)）。
Wannier 中心（τ）用于修正层归属（同 WannierTools 的成带约定）。

## 3. 符号与数值约定

- k 一律为**分式坐标**：网格积分权重 Δk=1/n，Chern 即无量纲绕数，无晶格常数因子。
- Chern 号符号与 Kubo 曲率 F=−2Im⟨∂ₓu|∂_yu⟩ 一致（已与 QAH d 矢量的几何
  skyrmion 绕数三方交叉验证，见 `tests/test_topology.py`）。
- 自旋算符统一取 Pauli 标度（本征值 ±1）：analytic 的 S=σ/2 自动 ×2，
  wannier90.spn 本身即 Pauli 标度。SHC 用论文的 {v,s_z}/4 定义，输出 e/2π 单位。
- 近简并对（|E_n−E_m|<1e-8）在 Kubo 和中跳过（0/0 无定义，连续极限零测度）。
- s_z 守恒性判据：Prodan 自旋隙 `spin_gap` 在报告中给出；无自旋隙时
  `spin_chern` 报 WARN，C_s 不可当拓扑数引用。

## 4. 与两篇论文的逐项对应

| 论文工作 | 输入文件（模板） | 关键关键字 |
|---|---|---|
| Fe₂Te₂O：椭圆光 TCI→QAH（C=±1 随 θ/π、kA 切换） | `configs/inputs/fe2te2o_template.in` | `topo_solver=effective`、`kA`、`theta_deg`、`scan_param=theta_deg` |
| Fe₂Te₂O：手性边缘态（有效模型） | 同上 `edge` 块 | `edge_solver=effective` |
| V₂SSeO：SOTI→QAHI→QSHI（ħω 驱动，C_s=1） | `configs/inputs/v2sseo_template.in` | `topo_solver=sambe`、`scan_param=hw`、`topo_spin=.true.` |
| V₂SSeO：螺旋边缘态（全 Floquet 纳米带） | 同上 `edge` 块 | `edge_solver=sambe` |

## 5. 有意不做的（"没必要算"清单）

- **WCC/Wilson loop**：与直接 Chern 数冗余，只作论文确认，不实现。
- **镜面 Chern 数**：需要用户提供镜面算符（轨道宇称），接口留到有 Fe₂Te₂O
  真实数据时再定；自旋 Chern 已覆盖两篇的 Floquet 相判定。
- **角态（nanoflake）**：SOTI 诊断，主流软件（WannierTools）同样不做。
- **解析 TB benchmark 注册**：只作测试夹具（`tests/`），不进 BENCHMARKS；
  生产路径一律走 Wannier90 输入。
- **phonon/磁各向异性/自旋分辨 DFT 能带**：DFT 层物理，不在 Wannier 输入内。

## 6. 已知限制

1. 拓扑积分是 **2D** 的（kz=0 平面）：Pt 等 3D 体系不要用 `topology`/`edge`。
2. Pt 类无 hr.dat 的重建模型（chk+eig 路径）在 DFT 网格间是 Fourier 插值，
   `edge` 的实空间链无意义；只允许 `static`/`effective` 的 bulk 量。
3. `sambe` 代价随 (n_w·(2n_h+1))³ 增长：156 轨道、n_harm=3 的 `edge` 不建议
   一次跑完，先用小 `edge_nk`/`edge_nE` 试参数。
4. `edge` 的 Sancho-Rubio 每次 (k,E) 约 60 次 (n_w·span)³ 迭代（48 轨道约
   0.2 s/点）：`edge_nk`×`edge_nE`=3000 约 10 分钟。先用 `edge_nk=31`、
   `edge_nE=101` 定位边缘模，再加密确认。k 点并行是后续计划（走现有
   `_kchunk` 子进程架构，沙箱禁 ProcessPoolExecutor）。
5. hr.dat 无 −R 配对时（罕见），边缘链条不厄米，validate 会先报
   `H_R_hermiticity` WARN。
