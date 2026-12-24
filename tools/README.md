# tools/ — 仓库外维护脚本

这些脚本**不属于 Python 包**（`pyproject.toml` 只打包 `floquet_soc*`），
用于出图、批量扫描与第三方体系交叉验证。运行前把仓库根目录放进 `PYTHONPATH`：

```powershell
$env:PYTHONPATH = "D:\Floquet\floquet_soc"      # Windows PowerShell
export PYTHONPATH=/path/to/floquet_soc          # bash
```

## 出图（四个结构）

| 脚本 | 作用 |
|---|---|
| `make_figures.ps1` | 对 PbNV / Pt / MoS2-1Tp / MoSSe 依次跑 `bands` → `floquet_bands` → `spin_static` → `soc`，输出到 `figures_review/<材料>/` |
| `rerun_floquet_bands.ps1` | 只重跑 `floquet_bands` + 平均能量对照（改参数后快速迭代用） |
| `plot_dressed_bands.py` | 从 `floquet_bands.npz` 画「静态带 + 逐态平均能量 Ē(k)」对照；标签与 `ne` 从同名 `.json` 读，不在控制台敲 Γ（Windows 控制台会把它改成别的字） |
| `rerender_floquet_bands.py` | 用当前绘图代码重画已有的 `floquet_bands.npz`（不重算，改样式时用） |

## 扫描

| 脚本 | 作用 |
|---|---|
| `plot_scan_maps.py` | 多材料 (ħω, γ) 扫描图，一行一个材料、每行独立色标 |
| `plot_scan_analysis.py` | 扫描结果的趋势/切片分析图 |
| `scan_grid_parallel.py` | 并行跑 (ħω, γ) 网格扫描，落 `scan.npz` + `scan_points.csv` |
| `scan_valley_splitting.py` | 谷间/谷内准能量分裂扫描（MoSSe 用） |

## 第三方体系

| 脚本 | 作用 |
|---|---|
| `reproduce_prb109_125101.py` | 用包内 API 复现 Yang et al., PRB 109, 125101 (2024) 的 BiSb 结果并输出 `reference_manifest.json` / `reference_diff.csv`（配置 `configs/bisb_prb109.json`，输出到独立 `outputs/BiSb/<run_id>/`；缺项标 `NEEDS_INPUT`，不调参） |
| `validate_thirdparty_1tpmos2.py` | WannierTools `MoS2-1Tp` 示例的自洽性校验（静态能隙 vs 上游 E_FERMI、折叠极限、Sambe vs 演化算符） |

## 代码体检

| 脚本 | 作用 |
|---|---|
| `find_unused_defs.py` | 列出「顶层定义但全仓库无人引用」的函数/类（名字级、保守；测试类会被误报，需人工筛） |
| `debt_monitor.py` | 技术债扫描（纯标准库 ast+pathlib+json）：函数 >60 行、类 >300 行、模块 >600/>900 行、≥8 行重复块、TODO/FIXME/XXX/HACK、吞异常、库内 `print`、硬编码绝对路径、缺 `from __future__`、分支复杂度 >15；输出 P1/P2/P3 与 JSON/Markdown 报告 |

```powershell
python tools/debt_monitor.py --root . --json artifacts/debt.json --md artifacts/DEBT.md
# P1 数量 > --max-p1（默认 0）时 exit 1；CI 里 P1 只转成 warning annotation，不阻断构建
python tools/debt_monitor.py --root . --max-p1 99 --top 20   # 放宽门禁（本地/发布前）
```

## 数据获取

| 脚本 | 作用 |
|---|---|
| `fetch_wannier_data.py` | 把上游 Wannier 教程数据取到 `benchmarks_data/`：默认 `--dry-run`（不联网、不写盘），`--apply` 才 clone/抽取；逐文件用 `git show HEAD:<path>` 抽取（Windows 上含 `:` 的文件名无法整树 checkout），绝不删已有目录；写 `benchmarks_data/materials/MANIFEST.json`（含 license/redistribution_note）；`--verify-existing` 对 `benchmarks_data/Pt` 做 provenance 比对（blob id + sha256） |

```powershell
python tools/fetch_wannier_data.py --dry-run                     # 计划（默认为此）
python tools/fetch_wannier_data.py --dry-run --verify-existing   # Pt 与上游比对，只读
python tools/fetch_wannier_data.py --apply --materials MoS2-1Tp   # 实跑：clone/抽取 + MANIFEST
```

上游事实（已实测，registry 以实测为准，不是工单里的旧路径）：

- `wannier-developers/wannier-tutorials` 按年份/工作坊组织，**没有** `examples/`；
  `graphene_KaneMele`、`bcc_Fe` 在上游不存在 → 登记为 `absent-upstream` 并给出真实替代路径
  （`2022_05_Trieste/DAY1_W90/ex6` 只有 QE 输入，属 inputs-only，不可当 Wannier benchmark）。
- `wannier_tools` 提供 `examples/MoS2-1Tp`、`examples/WSe2-1Tp`，`hr.dat` 以 `.tar.gz` 打包，GPL-3.0。
- 上游 `wannier-tutorials` **没有 LICENSE 文件**、README 也无许可声明：MANIFEST 里如实记为
  "none declared upstream"，再分发状态未定义，不得直接 vendor 进发布物。

## 约定

- 脚本只写 `figures_review/`、`runs/` 或 `outputs/`（都在 `.gitignore` 里），
  **不往源码树里写文件**。两个例外有明确边界：`debt_monitor.py` 只在给定
  `--json/--md` 时写报告；`fetch_wannier_data.py` 默认 dry-run，只有 `--apply`
  才写 `benchmarks_data/_upstream/`、`benchmarks_data/materials/`。
- 新脚本先在这里登记一行，避免下次又出现「不知道这个文件干嘛的」。
- CI（`.github/workflows/ci.yml`）：`test` 矩阵跑 pytest 并上传 junit artifact；
  `validation-report` 只跑不依赖私有材料的 benchmark（`pbnv_spin` 需要仓外 `../../PbNV`，
  已显式 skip）+ `debt_monitor.py`，上传 `artifacts/`；`token-consistency` 在
  `outputs/` 不在仓库时打印 `skipped: outputs/ not in repository` 并 exit 0。


## 输出整理

| 脚本 | 作用 |
|---|---|
| eorganize_outputs.py\ | 把散落的运行产物（runs/、batch_*、test_output*、figures_review/、.workbuddy/demo_out/）整理进单一 outputs/ 树：材料 -> 性质子文件夹（outputs/<材料>/<性质>/），每个子文件夹自含输入（provenance 记录的 config / run.json 记录的输入文件）+ 输出 + 图；碰撞用 __<来源子目录> 后缀命名，绝不覆盖。默认 --dry-run，--apply 执行移动并清理空目录 |

\\powershell
python tools/reorganize_outputs.py --dry-run     # 计划（默认）
python tools/reorganize_outputs.py --apply       # 执行移动 + 清理空目录
\