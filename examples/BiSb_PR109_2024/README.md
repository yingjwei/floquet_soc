# BiSb_PR109_2024：西交周健课题组 PRB 109, 125101 (2024) 单层结构

本目录收录真实 DFT(PBE)+Wannier90 含 SOC 模型（26 个旋量 Wannier 函数、173 个原始 R 点）的**输入、参考输出与图**（Floquet-SOC 0.4.7）。论文参考：Yang, Miao, Li, Zhou, Zhang, *Phys. Rev. B* **109**, 125101 (2024)；静态 Γ 点直接带隙约 `0.37 eV`，`hw = 8 eV`、`A_F ≈ 0.5 1/Ang` 附近带隙闭合。

## 目录内容与可复现性

| 路径 | 内容 |
| --- | --- |
| `floquet.in` | 主算例输入：`hw = 8 eV`、`kA = 0.5 1/Ang`、`pmax = 5`、`m_sp = 32`、`n_step = 200`、`use_ws_distance = false`（显式）、路径 `K-M-G-K` |
| `data/wannier90.win`、`data/wannier90_centres.xyz` | 晶格、轨道与 Wannier 中心（小文件） |
| `results/bands_comparison.png` 等 | 主算例静态/光场能带图与数值、`gap_report.csv`、`result.json`、`run.log` |
| `precision_check/` | `root = ../data`；`floquet.in` 显式 `use_ws_distance = false`，`floquet_wsvec.in` 显式 `use_ws_distance = true`；`results/` 与 `results_wsvec/` |
| `exact_check/` | `root = ../data`、显式 `use_ws_distance = false`，局部 Γ/K 精确求解输入与结果 |

所有子算例均显式配置 `use_ws_distance`，不依赖压缩包中是否存在 `wannier90_wsvec.dat`；显式 `false` 优先于自动发现。图中横轴均为高对称点标签 `K / M / Γ / K`，静态为黑色虚线、光场为红色实线。

偏振手性统一定义：`A(t)=A0[e1 cos(ωt)+e2 cos(ωt+φ)]`，`φ=sign×π/2`；传播 `+k̂`（右手基底 `e1×e2=k̂`），迎光沿 `-k̂` 观察：`sign=+1` 顺时针右旋、`sign=-1` 逆时针左旋；不得互换 `sign` 或陈数匹配论文。

## 分层实测结果（0.4.7）

### 1. 软件代数正确性与 HR 导出一致性

v0.4.7 解耦了显式 `pmax` 与 Sambe 光子空间 `m_sp`：所有一阶 van Vleck 路径（能带、扫描、HR 导出、独立回读、收敛检查、诊断）均以同一 `pmax` 截断。HR 导出回读**全部 PASS**（未降低 `1e-8 eV` 矩阵 / `1e-6 eV` 谱阈值）：

| 配置 | `max_matrix_abs_diff_ev` | `max_spectral_abs_diff_ev` |
| --- | --- | --- |
| 主算例，`use_ws_distance=false`，pmax=5 | `3.113e-14` | `3.375e-14` |
| 强制回归，`use_ws_distance=true`，pmax=5，m_sp=32，n_step=200 | `3.908e-14` | `3.286e-14` |
| `precision_check/results_wsvec`，pmax=8，n_step=400 | `3.198e-14` | `3.29e-14` |

零场恢复 `0.0 eV`；静态 Hermiticity `2.22e-15 eV`；`ndegen` 全为 1 且 R/-R 配对；导出前记录磁盘/峰值内存估算与严格零 R 块诊断，默认保持 `decimals=15` 精度、不做有损截断。

### 2. 谐波截断收敛性

- 固定 `pmax=5/8/12`，改变 `m_sp=3/8/32`：`H_eff(k)` 与静态有效 HR 的变化为 `0.0 eV`（完全独立）。
- `pmax` 与 `pmax+2` 为真实独立计算，且随 `pmax` 增大单调收敛（`use_ws_distance=true`）：`1.523e-4 → 1.641e-5 → 9.813e-7 eV`（对应 pmax=5/8/12）；关闭 wsvec 时同样非零收敛。
- 强驱动下 `pmax=5` 的 Bessel 尾仍较大，谐波截断未收敛（`harmonic_truncation = FAIL`）。

### 3. 高频近似物理有效性（与代数验证分离）

- 静态 Γ 直接带隙 `0.395045 eV`（论文约 `0.37 eV`）；主算例光场路径最小直接带隙 `0.110039 eV`（wsvec 开启的强制回归为 `0.10989640228610154 eV`）。
- 局部 Γ 点精确求解：Sambe（`n_harm=32, pmax=64`）vs 时间演化 `MATCHED`（`8.835e-5 eV`）；时间演化 vs 一阶 van Vleck 最大差 `0.457767 eV`（阈值 `0.002 eV` → **FAIL**）。
- `physics_validity = NOT_VALIDATED`：在 `A_F=0.5 / hw=8 eV` 强驱动下一阶高频近似不可靠，与 `HighFrequencyWarning` 一致。低光子截断 Sambe（`n_harm=3`）物理权重泄漏到边界，`sambe_match_status = UNVERIFIED`，不得写作 MATCHED。

## 大数据文件说明

以下文件未随仓库分发（可从 `floquet_soc_v0.4.7_test_systems.zip` 的 `systems/BiSb_PR109_2024/` 取回）：

- `data/wannier90_hr.dat`（5.85 MB）、`data/wannier90_wsvec.dat`（5.62 MB）
- `results/wannier90_hr.dat`（约 54.5 MB）、`precision_check/results*/wannier90_hr.dat`、`exact_check/results/wannier90_hr.dat`

`result.json` 中的 `output_files` 如实保留完整运行时清单；补入对应 `data/` 文件后即可按 `floquet.in` 重新运行。
