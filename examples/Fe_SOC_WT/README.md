# Fe_SOC_WT：真实第一性原理 bcc Fe + SOC

本目录收录 bcc Fe 含自旋轨道耦合的真实 Wannier90 算例的**输入、参考输出与图**（Floquet-SOC 0.4.7）。数据来自 WannierTools 官方 Fe 示例（与 Wannier90 tutorial 17 同体系 DFT+SOC 结果）：`a = 2.87 Ang`、`NumOccupied = 8`、`E_F = 9.1839 eV`、16 个旋量 Wannier 函数。Fe 是金属，本算例用于检验真实材料的代数自洽性与第三方交叉核对，不要求绝缘带隙或非零陈数。

## 目录内容

| 路径 | 内容 |
| --- | --- |
| `floquet.in` | 完整中文注释输入，圆偏振 `hw = 20 eV`、`kA = 0.05 1/Ang`、高对称路径 `G-H-N` |
| `data/wannier90.win` | 晶格、轨道与占据信息（355 B） |
| `results/bands_comparison.png` | 静态（黑色虚线）与光场（红色实线）能带对比，横轴为高对称点标签 `G / H / N` |
| `results/bands_static.dat`、`bands_effective.dat`、`bands_data.npz` | 静态与光场能带数值数据 |
| `results/gap_report.csv`、`result.json`、`run.log` | 带隙报告、完整运行元数据、运行日志 |

## 实测结果（0.4.7）

- `check` / `run`：**PASS**
- `G-H-N` 路径最小直接带隙：静态 `2.3368 meV`，光场 `1.9321 meV`
- 零场恢复：`0.0 eV`；静态 Hermiticity：`8.91e-15 eV`
- 随机 k 点导出 HR 傅里叶重建 vs k 空间 `H_eff`：`3.09e-12 eV`
- 与仓库外独立编译 WannierTools（gfortran + OpenBLAS）的 Γ 点 16 带最大差：`4.96e-10 eV`
- `output_files` 与磁盘一致：True

## 大数据文件说明

为避免仓库和安装包过大，以下数据文件**未随本目录分发**：

- `data/wannier90_hr.dat`（17.5 MB，输入含 SOC 实空间哈密顿量）
- `results/wannier90_hr.dat`（680 MB，光场有效哈密顿量导出结果）

`result.json` 的 `output_files` 如实保留完整运行时清单，因此会列出未在仓库中出现的导出 HR 文件。如需重跑 `floquet-soc check floquet.in` / `floquet-soc run floquet.in --outdir results`，请从 `floquet_soc_v0.4.7_test_systems.zip` 的 `systems/Fe_SOC_WT/` 取回 `data/wannier90_hr.dat` 放入本目录 `data/` 下；`results/wannier90_hr.dat` 可由 `run` 重新生成。
