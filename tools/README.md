# tools/ — 仓库外维护脚本

这些脚本**不属于 Python 包**（`pyproject.toml` 只打包 `floquet_soc*`）。
旧轮次（第二轮及更早）的出图/扫描/复现脚本已全部清理（归档于
`D:/Floquet/_archive_old/2026-12-25/tools/`，git 历史可追溯），
这里只保留第三轮 BiSb（PRB 109, 125101）全流程脚本、第四轮 MAT_A（MAT_A）
Floquet 拓扑脚本与仍在维护的通用工具。

运行前把仓库根目录放进 `PYTHONPATH`：

```powershell
$env:PYTHONPATH = "D:\Floquet\floquet_soc"
export PYTHONPATH=/path/to/floquet_soc          # bash
```

## 第三轮 BiSb 全流程（Wannier90 → van Vleck → WannierTools）

| 脚本 | 作用 |
|---|---|
| `round3_export.py` | 对指定 A_F 导出独立目录：`effective_hr.dat`、`wt.in`、`wt_slab/wt.in`、`bands.dat/.png/.npz`、`validation.json`、`input.json` |
| `round3_wt.py` | 并行调用本机 WannierTools `wt.x`（bulk + 30 层 slab），写 `wt_runs.json` |
| `round3_compare.py` | WT 与 Python 定量对比：能带、WCC Chern、Berry 曲率、slab 边缘态 → `comparison.json`、`comparison_summary.json` |
| `round3_mechanism.py` | C=1→2 机制：闭隙点/临界 k*、带 10/11 自旋与轨道字符、Ω_z(k*) 质量签名、Berry 图数据 |
| `round3_tiers.py` | 五级策略基准（fast/standard/candidate/critical/exact）→ `tiers.json` |
| `round3_figures.py` | 第三轮 5 张图（能带对比、Berry 对比、边缘态、带反转放大、机制总图） |
| `round3_sz_bands.py` | 三光场 ⟨S_z⟩ 投影能带（K–M–Γ–K，600 dpi） |
| `plot_style_round2.py` | 第三轮图共用的出版绘图样式（`apply` / `tok` / `save`，PNG-only） |

```bash
PY=C:/Users/15756/.workbuddy/binaries/python/envs/default/Scripts/python.exe
$PY tools/round3_export.py --afs 0,0.56,0.60 --out outputs/BiSb/round3_2026-12-25
$PY tools/round3_wt.py
$PY tools/round3_compare.py
$PY tools/round3_mechanism.py
$PY tools/round3_figures.py
$PY tools/round3_sz_bands.py
$PY tools/round3_tiers.py
```

输出与报告：`outputs/BiSb/round3_2026-12-25/`、`docs/ROUND3_REPORT_2026-12-25.md`。

## 第四轮 MAT_A（MAT_A）圆偏振光拓扑

模型配置：`configs/mat_a.json`（`root = D:/VIIN/MAT_A/wannier`，156 自旋 Wannier，112 占据，`wsvec_use_ws_distance=false`）。

| 脚本 | 作用 |
|---|---|
| `mat_a_floquet_scan.py` | 多进程扫 (ħω, A_F) 的 van Vleck 全局最小直接隙（nk 网格 + Nelder–Mead 细化）→ `floquet_vv_scan.json/.csv` |
| `mat_a_floquet_topology.py` | 流式 FHS Chern 数（112 占据带）+ 最大 plaquette 相位 + 最小直接隙；CLI `--hw --af --nk --nq --sign --jobs --out` |
| `mat_a_gapmap.py` | ħω=8 eV、A_F=0.39 的 61×61 直接隙图 → `gapmap_hw8_af0.39_nk61.npz` |
| `mat_a_no_tau_check.py` | 对照实验：Peierls 相位去掉 Wannier 中心位移 τ（旧约定），含旧窗口 η=0.05–0.12 复刻 → `probe/no_tau_check.json` |
| `mat_a_make_summary.py` | 汇总全部 `topology_fhs*.json` → `summary.json` |
| `mat_a_plot_chern.py` | 2×2 总结图（带隙图 + 三频率 C(A_F)），PNG-only |
| `mat_a_export_effective.py` | 导出光缀饰有效 Wannier 哈密顿量（`wannier90_hr.dat`、`effective_hr.npz`、`wt.in`、`wt_slab/wt.in`、回读验证）→ `export/<hw>_AF<af>/` |
| `mat_a_global_gap.py` | 逐点计算最小直接隙、价带顶/导带底与**间接隙**（判断是否为有隙陈绝缘体）→ `indirect_gap_scan.json/.csv` |

```bash
PY=C:/Users/15756/.workbuddy/binaries/python/envs/default/Scripts/python.exe
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY tools/mat_a_floquet_topology.py \
    --hw 1.5 --af 0.20 --nk 21,31,41 --jobs 3 \
    --out outputs/MAT_A/round4_2026-12-25/topology_fhs_hw1.5_af0.20_conv.json
$PY tools/mat_a_make_summary.py && $PY tools/mat_a_plot_chern.py
```

输出与报告：`outputs/MAT_A/round4_2026-12-25/`、`docs/ROUND4_MAT_A_REPORT_2026-12-25.md`。

## 通用工具（仍在维护）

| 脚本 | 作用 |
|---|---|
| `debt_monitor.py` | 技术债扫描（纯标准库 ast+pathlib+json），CI 引用；`--root . --json artifacts/debt.json --md artifacts/DEBT.md`；P1 数超 `--max-p1` 时 exit 1 |
| `fetch_wannier_data.py` | 上游 Wannier 数据获取（默认 `--dry-run`，`--apply` 才写盘），`floquet_soc` CLI 引用 |
| `wannier_tr_audit.py` | Wannier 时间反演审计，`floquet_soc` CLI 引用 |
| `find_unused_defs.py` | 列出库内无人引用的顶层定义（名字级，需人工筛） |

## 约定

- 脚本只写 `outputs/` 等被 `.gitignore` 忽略的目录，不往源码树写文件。
- 新脚本先在本文件登记一行。
- CI（`.github/workflows/ci.yml`）仍引用 `debt_monitor.py` 与 `tests/test_fetch_data.py`。
