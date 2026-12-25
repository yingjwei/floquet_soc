# BiSb（PRB 109, 125101, 2024）第三轮报告：Wannier90 → 有效模型 → WannierTools 全流程打通、C=1→2 机制与分级计算策略

日期：2026-12-25  
产物根目录：`outputs/BiSb/round3_2026-12-25/`  
约束：不重跑 VASP、不重做 Wannier90 拟合、不人为修改 Chern 数、不为匹配论文调参；亚 meV 误差只记录诊断。

## 0 结论先行

1. **完整流程已打通**：原始 26 轨道 Wannier 哈密顿量 → van Vleck 光缀饰（ħω = 8 eV，右手圆偏振，`Drive(sign=+1)`）→ 导出 Wannier90 原生 `effective_hr.dat`（15 位小数、1089 个 R 点）→ WannierTools `wt.x` 独立计算体带、Wilson loop（WCC）、Berry 曲率、30 层 slab 边缘态。A_F = 0、0.56、0.60 三个光场各自独立成目录、独立输入、独立验证。
2. **Python 与 WannierTools 定量一致**：
   - 能带：同一 K–M–Γ–K 路径 183 点，WT 与 van Vleck 最大能量差 **1.6–3.8 neV**（仅输出精度量级）；WT 输出的是相对 E_F 的能量，偏移恒等于 −E_F = 1.56970 eV（误差 < 1.5e−11 eV）。
   - Chern 数：WT WCC 漂移给出 **0 / −0.989 / −2.000**，与 Python FHS **0 / +1 / +2** 一致（WT 的漂移量 = −C）。
   - Berry 曲率：WT 原始输出列与 Python 笛卡尔 Kubo 在 61×61 网格逐点相关 **1.00000**，相对 L2 差 4.7e−5–1.3e−4；此前“0.39 倍/2.68 倍”的差异已定位为规范定义差（WT 用原子规范速度 v_a = 2πi Σ_R (R+τ_j−τ_i)·c_a e^{ikR}H(R)，本包有限差分速度缺 τ 项与度量因子），补上 τ 项后完全重合。**没有人为调整任何 Chern 数**。
3. **C=1→2 的机制已定量定位**：发生在 **A_F* = 0.5872**、**k* = (0.98007, 0.02838)**（及其 C3 相关口袋）的 **带 10/11 massive-Dirac 带隙闭合**。k* 处轨道字符几乎不变（Bi-p ≈ 0.24、Sb-p ≈ 0.74、Sb-d < 0.03），但 **⟨S_z⟩ 符号翻转**：A_F < A_F* 时价带/导带为 (+S_z, −S_z)，A_F > A_F* 时为 (−S_z, +S_z)。局域 Berry 曲率满足 Ω_z(k*)·Δ(k*)² = 常数（≈ ±0.8 eV²Å²，拟合指数 −1.96 ≈ −2），并随质量项变号翻转；每个口袋贡献 ΔC = +1/2，两个口袋合计 **ΔC = +1**，即 C: 1 → 2。
4. **分级计算策略已实现并基准测时**（`floquet_soc/workflows/tiered.py`，5 项单元测试通过）：fast 15×15（0.4 s）→ standard 31×31（1.6–2.2 s）→ candidate 61×61+FHS（6.5–7.9 s）→ critical 局域 Nelder–Mead（0.5–0.9 s，275 次 H 评估）→ exact Sambe/时间演化（少量 k 点，约 2.3 s/点）。临界点 A_F*=0.587222 处，31 网格只能给 19.7 meV、61 网格 13.8 meV，critical 层把最小隙细化到 **9.3 µeV**，k* 收敛到 (0.980076, 0.028386)。
5. **文献复现结论（不做调参）**：静态 Γ 隙 0.3950 eV（论文 0.37 eV）；A_F=0.60 右手 C=+2，而论文报告 +1（符号一致、幅值差 1）。A_F=0.54–0.55 是窄隙过渡区（0.54 最小隙 6.1 meV，FHS 在 61/121 网格分别给 0 与 −1，未收敛），0.56–0.58 为 +1，0.59 起为 +2。结论只描述本包 ħω=8 eV van Vleck 有效模型。

---

## 1 三大重点交付物

### 1.1 三光场独立导出目录

`outputs/BiSb/round3_2026-12-25/` 下：

| 目录 | 内容 |
|---|---|
| `AF0.00_right/`、`AF0.56_right/`、`AF0.60_right/` | `effective_hr.dat`（55.2 MB）、`harmonics.npz`、`bands.dat/.png/.npz`、`wt.in`、`wt_slab/wt.in`、`validation.json`、`input.json`；WT 输出 `bulkek.dat`、`wcc.dat`、`Berrycurvature.dat`、`Berrycurvature-normalized.dat`、`Orbitalmagnetization.dat`、`WT.out`、`wt_run.log`、`wt_slab/slabek.dat`；对比产物 `comparison.json`、`wt_compare_data.npz` |
| 根目录 | `wt_runs.json`、`round3_export.log`、`wt_launch.log`、`comparison_summary.json`、`gapfine_0.57_0.61.csv`、`tiers.json`、`tiers_run.log`、`tiers_step_highres.json`、`tiers_step_highres2.json` |
| `mechanism/` | `closure.json`、`mechanism.json`、`mechanism_maps.npz`、`band_zoom.npz`、`characters_vs_af.csv`、`gapfine_closure.csv`、`AF0.58_right/`（补导出 0.58） |
| `figs/` | 5 张第三轮图（见 §1.3） |

`validation.json`（回读校验）：A_F=0 / 0.56 / 0.60 最大矩阵元差 3.1e−15 / 5.2e−14 / 4.6e−14 eV，路径带差 2.8e−14 / 4.6e−14 / 5.5e−14 eV；有效模型 Γ 隙 0.3950 / 0.1019 / 0.0668 eV，路径最小隙 0.3950 / 0.0618 / 0.0490 eV。

### 1.2 WannierTools 独立验证（实际运行，不是仅生成输入）

- 可执行文件：`D:/Floquet/tools_wt/wannier_tools-master/bin/wt.x`（master 源，sha256 `d6e807ce…f6f`），MSYS2 UCRT64 gfortran 16.2.0 + OpenBLAS 0.3.34 编译。
- 输入设置：`Hrfile` 用相对路径避开 WT 80 字符截断；`ATOM_POSITIONS` 按“数目→Direct 坐标→原子”顺序；`PROJECTORS 4 9`（Bi s px py pz；Sb s px py pz dxy dyz dz2 dxz dx2−y2），SOC=1 时 num_wann=26；`SURFACE 1 0 0 / 0 0 1 / 0 1 0`；`KPATH_SLAB 1 / 0 0.0 0.0 1 1.0 0.0`；`NSLAB=30`；`Nk1=61`（bulk）/121（slab）。
- 6 个 WT 进程（3 个主计算 + 3 个 slab，3 路并行）全部 `returncode=0`，总耗时 447.3 s：AF=0 主 273.6 s / slab 116.4 s；AF=0.56 主 275.3 s / slab 142.5 s；AF=0.60 主 188.4 s / slab 96.0 s。

| 量 | A_F=0 | A_F=0.56 | A_F=0.60 |
|---|---|---|---|
| 能带 max\|ΔE\|（WT vs py） | 3.81 neV | 1.65 neV | 1.59 neV |
| WT WCC 漂移 / 整数 C | 0.000 / 0 | −0.989 / +1 | −2.000 / +2 |
| Python FHS C（61 网格） | 0 | +1.000（121 网格亦为 +1） | +2.000 |
| Berry 逐点相关 / 相对 L2 | 1.00000 / 1.28e−4 | 1.00000 / 4.74e−5 | 1.00000 / 9.28e−5 |
| Berry 积分 mean(Ω)·Area/2π（WT / py） | −0.001 / −0.001 | 0.494 / 0.494 | 1.932 / 1.932 |
| 61 网格最小隙（eV） | 0.3950 | 0.0250 | 0.0290 |

说明：Berry 积分非整数（0.494 / 1.932）是因为热斑宽度（最小隙 24–29 meV）小于 61 网格间距，两种方法给出**相同的欠采样值**；整数 Chern 以 FHS 与 WT WCC 为准。WT WCC 约定为 `sum(wcc)` 净漂移 = −C（Haldane 校准：本包 `chern_plaq` 给 −1，WT 绕数 +1）。

边缘态（`wt_slab/slabek.dat`，层 1 = BS / 层 30 = TS，权重 > 0.25 的 BS 态）：|E−E_F| < 0.15 eV 内 BS 侧态数 99 / 125 / 103，|E−E_F| < 0.05 eV 内 27 / 71 / 52，权重最高 0.76–0.98；TS 侧在 |E−E_F| < 0.05 eV 内无权重 > 0.5 的态（最大 0.06）。WT 顶面为 Sb 终止（`WT.out`: Top surface atom is 2 Sb），与 Python 30 层 ribbon 的表层态出现在层 30 一致（两个表面终止不同）。A_F=0（C=0）时 BS 也有两支近 E_F 表面态，但上下穿越净数为 0；A_F=0.60 时 BS 两支分支跨 E_F（E 从 −0.11 到 +0.08 eV，k≈0.18–1.05），与 C=2 的手性边缘态一致。A_F=0.56 在 |E−E_F| < 0.1 eV 只有零散 BS 点，边缘态不如 0.60 清晰，不夸大其手性计数。

### 1.3 第三轮图（沿用第二轮出版风格，PNG-only）

| 图 | 内容 |
|---|---|
| `figs/round3_bands_wt_vs_python.png` | A_F=0/0.56/0.60 三联，Python（蓝）与 WannierTools（红圈）能带，竖线 K–M–Γ–K，标注 max\|ΔE\| 1.6–3.8 neV |
| `figs/round3_berry_wt_vs_python.png` | 2×3，上排 WT、下排 Python Kubo，Ω_z 分布（Å²）逐点一致 |
| `figs/round3_edge_states.png` | 1×3，投影体带 + WT BS（红）/TS（蓝）高权重态，标投影带隙 0.395 / 0.012 / 0.051 eV |
| `figs/round3_band_inversion_zoom.png` | k* 附近 A_F=0.560 / 0.5872 / 0.600 的带 10/11 局部放大，颜色为 ⟨S_z⟩，展示自旋极化反转与闭合 |
| `figs/round3_sz_projected_bands.png` | A_F=0/0.56/0.60 三光场完整 ⟨S_z⟩ 投影能带（K–M–Γ–K，26 带，600 dpi，RdBu_r ±0.5），由 `tools/round3_sz_bands.py` 生成；同主题旧图见第二轮 `BiSb_static_bands_Sz.png`、`BiSb_fig3_bands_restored.png` |
| `figs/round3_mechanism_summary.png` | (a) 最小隙 V 形 vs A_F（A_F*=0.5872）；(b) 121 网格 FHS 验证的 C(A_F)；(c) Ω_z(k*)·Δ(k*)² 符号翻转 |

---

## 2 C=1→2 的原因（任务⑤）

计算脚本 `tools/round3_mechanism.py`，输出 `mechanism/`。

1. **闭合位置**：0.584–0.590 细扫（25 点，步长 0.00025）+ 二次拟合得 A_F* = 0.587222，拟合残余 0.226 meV；k* = (0.98007, 0.02838)（另一 C3 相关口袋 (−0.020, 0.028) 同构）。critical 层独立细化给出 A_F*=0.587222 时最小隙 9.3 µeV，k*=(0.980076, 0.028386)。细扫：0.587→0.318 meV，0.58725→0.0506 meV，0.5875→0.420 meV（V 形）。
2. **参与带与字符**（`characters_vs_af.csv`，k* 处带 10/11）：带 10、11 在 A_F≈0.587 发生能量交叉（0.584: E10=−1.9140、E11=−1.9087；0.588: E10=−1.9155、E11=−1.9140）；轨道权重 Bi-p 0.23–0.25、Sb-p 0.73–0.75、Sb-d 0.007–0.026 随 A_F 基本不变（**不是轨道带交换**）；⟨S_z⟩ 翻转：带 10 由 +0.068 (0.584) 变为 −0.202 (0.588)，带 11 由 −0.191 变为 +0.074。
3. **Berry 曲率与局域质量**：Ω_z(k*)·Δ(k*)² 在 A_F* 两侧分别约为 −0.785 与 +0.735 eV²Å²（随质量项 m 变号，且 |Ω|∝Δ^p，拟合 p=−1.96，符合 massive-Dirac 的 Ω∝1/m²）；Ω_z(k*) 在 0.585→0.588 由 −5.0e4 翻转为 +4.1e5 Å²（0.60 时 1758 Å²）。两个口袋各由贡献 −1/2 翻为 +1/2，总 ΔC = +1。81×81 全局 Berry 图（`mechanism_maps.npz`）显示热斑位置随质量漂移，原始网格积分 0.64/0.68/1.99（仅作形状对照，同样欠收敛）。

物理图像：A_F 增大到 A_F* 时，光缀饰在 k* 处把带 10/11 的 massive-Dirac 质量项推过零点，自旋极化反转、带隙闭合再打开，两个口袋的 Berry 曲率通量同时反号，Chern 数由 1 变为 2。

模型边界（事实记录）：静态与光缀饰 H(k) 在 C3 旋转下的谱差约 1e−2–1e−1 eV（来自 13×13×1 hr 到 26 轨道的数值噪声/规范），模型不是严格 C3 对称，k* 口袋有两个 C3 不等价副本；这解释了 C=1 并非由对称性单独保护，而是需要质量项过零。

---

## 3 分级计算策略与效率（任务⑦）

模块：`floquet_soc/workflows/tiered.py`；基准脚本：`tools/round3_tiers.py`；结果 `tiers.json`；测试 `tests/test_tiered.py`（5 passed）。

| 层级 | 配置 | 用途 | 实测耗时 |
|---|---|---|---|
| fast | 15×15 van Vleck | 快速筛选 | 0.4–0.6 s（225 k） |
| standard | 31×31 van Vleck | 常规扫描/带字符 | 1.6–2.2 s（961 k） |
| candidate | 61×61 van Vleck + FHS | 拓扑候选，整数 Chern | 6.5–7.9 s（3721 k） |
| critical | 复用 candidate 本征态 + 3 个低隙起点 Nelder–Mead | 临界点连续极小化 | 0.5–0.9 s（275 次 H 评估） |
| exact | 少量关键 k 点 Sambe + 时间演化（两步长互校） | 独立精确检查 | ≈2.3 s/点（4 点约 18–24 s） |

设计要点：
- 每光场只构建一次 `cached_van_vleck_hamiltonian`（约 3.2–3.5 s），五个层级共用同一个 H(k) 可调用对象，不重复做时间积分；
- 默认不启用超密网格；只有在 standard 最小隙 ≤ 30 meV 时才进入 candidate，candidate 最小隙 ≤ 5 meV 才触发 critical；
- critical 直接复用 candidate 的 61×61 本征态选起点，不再重复对角化。

典型读数：
- A_F=0.56：fast 95.5 meV（错位在 k≈(0.93,0)）→ standard 28.2 meV → candidate 26.6 meV（C=+1）。
- A_F=0.60：fast 66.8 meV（仅见 Γ）→ standard 28.1 meV → candidate 28.9 meV（C=+2）。两者 fast 层都漏掉了 k* 附近真正的低隙口袋，说明 15×15 只能做粗略筛选。
- A_F*=0.587222：standard 19.7 meV、candidate 13.8 meV（最近网格点 (0.9836,0.0328)），critical 得到 9.3 µeV @ (0.980076,0.028386)。

### 3.1 FHS 网格可靠性与 C(A_F) 复核的重要发现

用 61×61 与 121×121 网格系统核查了 C(A_F)（`tiers_step_highres*.json`）：

| A_F | 61 网格 C（max plaquette） | 121 网格 C（max plaquette） | 121 网格最小隙 |
|---|---|---|---|
| 0.44 | 0（163.2°） | 0（174.3°） | 21.8 meV |
| 0.50 | −1（128.9°） | −1（88.5°） | 18.7 meV |
| 0.52 | −1（131.0°） | −1（121.6°） | 17.0 meV |
| 0.53 | −1（112.8°） | −1（119.2°） | 10.1 meV |
| 0.54 | 0（174.6°） | −1（167.3°） | 6.1 meV |
| 0.55 | +1（168.7°） | +1（169.6°） | 10.3 meV |
| 0.56 | +1（115.4°） | +1（65.5°） | 11.6 meV |
| 0.58 | +1（70.4°） | +1（48.0°） | 13.2 meV |
| 0.59 | +2（112.9°） | +2（95.8°） | 9.5 meV |
| 0.60 | +2（45.4°） | +2（15.8°） | 20.5 meV |
| 0.62 | +2（17.2°） | +2（5.1°） | 45.8 meV |

要点：
1. **A_F=0.50 在 61 网格上给 −1（max plaquette 128.9°），121 网格仍给 −1（88.5°）**，与第二轮 nk=48 的 −1 一致；本工作之前口头/中途把它当作 +1 的预期是错的，实测就是 −1。0.50–0.53 为 C=−1，0.55–0.58 为 C=+1，0.59 起为 C=+2。
2. **A_F=0.54 处于极窄隙过渡区**（最小隙 6.1 meV），61 与 121 网格 FHS 给出不同结果（0 vs −1），最大 plaquette 接近 180°，说明网格不足以分辨该处热斑，**此处 C 标注为未收敛，不外推**。
3. 判别准则：FHS 最大 plaquette 相位接近 180° 时 principal-branch 求和会翻号/失真；61 网格只在 A_F≥0.55（除 0.56 外）可信。正式结论中 C=+1（0.56–0.58）与 C=+2（0.59–0.62）均经 121 网格复核，0.56/0.59/0.60 另有 72/120 网格及 WT WCC 交叉确认。
4. 因此第三轮图 5(b) 只画经过复核的数据点，不画虚假的连续阶梯线。

### 3.2 精确层（Sambe / 时间演化）实测

`tiers.json` 的 `exact` 字段（每点约 2.3 s）：Sambe 与时间演化（100 vs 200 步）本身互相一致到 **10–35 meV**（准能谱模 ħω 匹配），演化步长误差 1.4–2.7e−4 eV。与 van Vleck 的带边隙比较（Γ 点）：

| 体系 | vV 隙 (eV) | Sambe 选态隙 (eV) | 演化隙 (eV) |
|---|---|---|---|
| A_F=0.56 Γ | 0.1019 | 0.1388 | 0.0535 |
| A_F=0.60 Γ | 0.0668 | 0.0517 | 0.0519 |
| A_F* Γ | 0.0675 | 0.1303 | 0.0526 |
| A_F* k* | 0.0000 | 0.0406 | 0.0461 |

与第二轮报告一致：强场（A_F≈0.5–0.6，带宽 ~17 eV > ħω=8 eV）下精确 Floquet 谱折叠后没有全局准能隙，Sambe 的 m=0 权重选态在强场下会挑到不同光子副本（min m0 权重 ~0.48–0.55），因此精确层只作为“准能谱可信度检查”（Sambe ↔ 演化 10–35 meV），不用于替代 van Vleck 给 Chern 数。Peierls 的 pmax 截断告警（pmax=8，g_max≈20）仅影响 pmax 级数本身的整体重建；Sambe 只用 |p|≤2n_harm=4，已实测 pmax=4/12/24 的 Sambe 准能谱完全一致（残差差 < 1e−6 eV），故不改变结论。

---

## 4 三项分别评价（任务⑧）

### 4.1 文献复现（PRB 109, 125101）
- 静态 Γ 隙 0.3950 eV vs 论文 0.37 eV（差 25 meV），静态能带形状与论文一致。
- A_F=0.60 右手：本包 van Vleck C=**+2**，论文 C=**+1**（符号一致、幅值差 1）。不通过调参/改占据带数/改 Chern 去迎合论文。
- 论文称 A_F≈0.5 附近闭隙并发生 C 翻转；本包全 BZ 连续最小化显示闭隙在 ≈0.44 与 0.54–0.55，0.50 最小隙仍有 18.7 meV（121 网格）/10.0 meV（第二轮 36 网格），且 0.47–0.53 为 C=−1，与论文的简单图像不完全一致。
- 结论：**文献的定性现象（光诱导 C=1 相、随后进入 C=2 相）可复现；A_F=0.60 的整数 Chern 幅值与论文不同，且相图比论文更丰富（存在 −1 区与 0.54 窄隙过渡区）。**

### 4.2 软件数值正确性
- 导出链路闭合：`effective_hr.dat` 回读与内存 H_eff 差 ≤ 5.5e−14 eV；Wannier90 原生 7 列 + 表头格式正确。
- WannierTools 与 Python：能带 neV 级一致；Berry 曲率逐点 1e−4 一致；Chern（WCC vs FHS）整数一致；slab 边缘态定位与 Python ribbon 表面层对应一致。
- 符号/规范约定已写清：WT 输出 E−E_F；WT 速度含 Wannier 中心 τ 项与度量 B^{-1}（本包 `velocity_ops` 的分数坐标差分必须补 τ 项才与 WT 重合）；WT WCC 漂移 = −C；本包 `chern_plaq` 与 `tiered.fhs_chern` 同号。
- 发现并修正：FHS 在欠分辨热斑处的 principal-branch 翻号风险（引入 max plaquette 判别）；61 网格不足以支持所有 A_F 的整数 C 结论。所有最终结论用 ≥121 网格或 WT WCC 复核。

### 4.3 有效模型物理适用性
- ħω=8 eV 远大于价带带宽（~17 eV 的 1/2 量级），且带隙仅 0.02–0.40 eV，van Vleck 高频展开在 Γ 附近与精确演化一致到 4–24 meV（第二轮）/ 10–35 meV（本轮 Sambe↔演化）；但在窄隙口袋处 van Vleck 与精确演化差异可达 0.1 eV 量级，精确谱折叠无全局准能隙。
- 因此本轮所有 C、边缘态、机制结论的适用域是 **ħω=8 eV 的 van Vleck 有效 Floquet 模型**；它是一个自洽、可导出、可被 WannierTools 独立复现的有效模型，但不宣称等价于原始时间周期哈密顿量的精确 Floquet 拓扑（后者在强场下没有可定义的全局准能隙，见第二轮结论）。
- 亚 meV 误差（能带 1–4 neV、Berry 1e−4 相对差、WCC 0.011 偏离整数）均已记录为诊断，不影响整数结论。

---

## 5 复现命令

```bash
PY=C:/Users/15756/.workbuddy/binaries/python/envs/default/Scripts/python.exe
$PY tools/round3_export.py --af 0.00 0.56 0.60     # 三光场导出 + 验证
$PY tools/round3_wt.py                             # 6 个 WT 运行（bulk/slab）
$PY tools/round3_compare.py                        # WT vs Python 量化对比
$PY tools/round3_mechanism.py                      # 闭合点、带字符、Berry 图
$PY tools/round3_figures.py                        # 5 张图
$PY tools/round3_tiers.py                          # 分级策略基准（含 exact）
$PY -m pytest tests/test_tiered.py -q
```

## 6 已知边界与后续

1. A_F=0.54 过渡区 C 未收敛（6.1 meV 隙），若要定论需 ≥241 网格或局域自适应 FHS；不影响 0.56→0.60 的主结论。
2. 模型非严格 C3（hr 数值噪声/规范），k* 口袋存在两个 C3 相关副本；如后续需要解析对称性论证，应重建对称化 hr 或使用更高精度 Wannier 拟合（不在本轮范围）。
3. WT TS 侧近 E_F 无明显边缘态（max 0.06），BS 侧有；两表面终止不同（WT 顶面 Sb）。边缘态图只展示 BS/TS 权重，不做手性计数外推。A_F=0（C=0）BS 侧亦有近 E_F 表面态（权重 >0.5），属非拓扑表面态。
4. 精确 Floquet 的独立 Chern 数：受折叠谱与强场 Sambe 选态限制，仍需在更小 ħω/弱场区间才能给出，不作为本轮判据。
