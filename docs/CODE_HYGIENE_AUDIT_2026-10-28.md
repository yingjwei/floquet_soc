# 代码卫生审计（2026-10-28）

范围：`floquet_soc/`（66 个模块、17 612 行）+ 仓库根目录 + `tools/`。
方法：静态 AST 扫描（重复定义 / 未用导入 / 裸 except / 超长函数 / 死函数）、
`CODING_STANDARDS.md` 里 D-1…D-7 逐条实测、导入副作用实测、全量测试。

## 结论一句话

**代码本身是干净的**（0 未用导入、0 裸 `except`、0 TODO/FIXME、`import floquet_soc`
0.8 ms 且不拉 matplotlib），但有 **1 个红测试**、**86% 的工作未提交**、
**1.5 GB 外部仓库躺在树里**、以及若干已登记但未整改的层次倒置。

修复后全量：**419 用例，0 失败，4 skip**。

## 1. 静态扫描（干净项）

| 项 | 结果 |
|---|---|
| 文件 / 行数 | 66 / 17 612 |
| 未使用导入 | **0** |
| 裸 `except:` | **0** |
| TODO / FIXME / XXX / HACK | **0** |
| 重复顶层定义 | 1 处，假阳性（`core/config_schema.py` 里 11 个 dataclass 各自的 `from_dict` classmethod） |
| 超过 120 行的函数 | 13 个，前三是 `cli.py::build_parser`（274）、`core/wannier.py::from_u_mat`（191）、`core/u_mat.py::infer_window`（187） |
| 单行 >100 字符 | 仅 `cli.py`（42 行），其余模块 0 |
| 顶层函数/类全仓无人引用 | 14 个，合计 125 行（占 0.7%） |

14 个死函数：`find_transform_files`、`spin_texture_from_spn`、`check_bool`、
`peierls_sample`、`periodic_spin_texture`、`pst_change`、`occupied_gap_warning`、
`spectral_map`、`kfrac_to_cart`、`bz_polygon_2d`、`band_eigenbasis`、
`spin_polarization_magnitude`、`spin_momentum_locking_angle`、`parameter_scan`。
多数是 2–27 行的小工具，删或留都不影响可读性，但"没人调用"这件事本身需要一次决断。

## 2. 导入卫生（意外之处）

```
import floquet_soc                     -> 0.8 ms，不加载 matplotlib / cli / benchmarks
from ...core.model_factory import ...  -> 同上
```

核心层对 `cli` 的依赖全是**函数内延迟导入**，所以 `import` 本身是干净的；
只有走到 `build_model(kind="analytic")` 才会把 `benchmarks` 拉进来。这比
`CODING_STANDARDS.md` 的措辞（读起来像导入期就成环）要好。

## 3. 红测试与它挖出的三个 bug

`tests/test_topology.py::TestChernNumber::
test_effective_and_sambe_reduce_to_static_at_zero_drive` **FAIL**：
γ=0 时 Sambe 路径给出 C=0 而不是 −1。逐层剥开是三个叠加的错误，
全在 `observables/topology.py`（新模块，未提交）：

1. **`eigenpairs` 求 ⟨m⟩ 时把本征矢当成了行**
   `np.einsum("i,ji,ji->j", ...)` 收缩的是矩阵的**行**，而 `np.linalg.eigh`
   的本征矢是**列**。结果 `Ebar` 计算的是"第 j 个分量的光子数"，不是"第 j 个
   本征态的光子数"，`Ebar` 整体错乱（实测 Γ 点算出 ±0.43 而静态能级是 ±2.40）。
   正确写法 `"i,ij,ij->j"`。这个错误在 `hw` 恰好为 1 时**看不出来**，
   因为下面第 2 条也一起错了。
2. **减去的 ⟨m⟩ 漏乘 ħω**。`Ebar = E_sambe − ħω⟨m⟩`，而代码里只减了 ⟨m⟩。
   只在 `ħω = 1` 时偶然正确 — 恰好是所有现有测试用的值。
3. **简并光子复制品的选择**。Sambe 谱里每个 Floquet 带有 `2n_harm+1` 个复制品；
   γ=0 时它们严格简并，`eigh` 返回跨光子块的任意混合（实测权重 0.92/0.08），
   按能量排序在 k 之间挑到不同混合 → 占据投影子不连续 → Chern 数被抹成 0。
   修法：在每个简并子空间内对角化 m=0 投影算符（`_resolve_sambe_m0`），
   并在**旋转之后**重算 `Ebar`（Ebar 依赖态的光子数，先算后转会张冠李戴）；
   选态时先把候选集限制在 m=0 权重 ≥ 0.5 的态里，再按能量取前 `n_occ`。

修复后：γ=0 通过，且与 static / effective 两条路在 γ≤0.06 时逐位一致（都是 −1）。
新增回归用例 `test_zero_drive_sambe_matches_static_at_nonunit_hw`，
在 ħω = 0.7 / 1.0 / 2.3 三个频率上验证 `Ebar` 退化回静态能级（≤1e−9）。

### 还没修好的边界

γ 增大到 m=0 权重跌破 0.5 时（例如 ħω=0.8 eV、γ=0.10，576 个 k 点里有 12 个），
光子复制品的身份识别失效，Chern 数会给出 −13 这种非物理整数。
现在**会抛 `TopologyWarning`** 并说明改用 `solver="effective"`，不再静默返回错数。
根因是共振区 Floquet 态跨光子边带混合，属于方法适用边界而不是实现 bug；
真正的解法是在准能量间隙内做投影子连续化（Rudner 的 winding 形式），工作量另计。

## 4. `CODING_STANDARDS.md` 的 D 登记表是否还准

不准。行号漂移 + 漏登新偏差，已在该文件补写 `2.3.1 2026-10-28 复核` 一节：

- **D-4 已修复**：`tools/scan_grid_parallel.py` 里 `from floquet_soc.cli import _plot_scan`
  引用的函数**早就不存在**，该脚本跑到出图必炸 `ImportError`。改成
  `cli_plotting.plot_scan` 后，用 `outputs/MAT_C/scan/scan_points.csv` 的真实 13 行
  数据跑通（116 KB PNG）。
- **D-5 已修复**（同层绝对导入已消失）。
- **D-1 扩大**：`core → benchmarks` 除 Rashba 两个类外新增 `kane_mele`（`model_factory.py:139`）。
- **D-3 新增一处**：`workflows/run_input.py:34` 也 `from ..cli import drive_from_cfg`。
- **D-6 新增一处**：`observables/edge.py:357` 的进度 `print`。
- **D-8（新）**：`tools/batch_spin_texture.py:20` 直接导入 `cli.cmd_spin_texture`，
  与 D-4 同类（工具脚本调命令层内部函数）。

## 5. 仓库卫生

| 项 | 状态 |
|---|---|
| `__pycache__` / `*.pyc` 入库 | 无（0 个） |
| `outputs/` `runs/` 入库 | 已忽略 |
| 未提交改动 | **159 文件 / +11 266 −7 525**，其中已暂存 144、未暂存 37、未跟踪 114 |
| 版本 vs 提交 | `VERSION` 已是 `0.2.0-rc1`，但最后一次 commit 还停在 `v0.1.6-rc1` — **两个发布周期没落盘** |
| 树里的 1.5 GB 外部仓库 | `wannier90-test/`（完整 wannier90 克隆，1 629 文件）会随 `git add -A` 一起入库。已在 `.gitignore` 加规则 |
| 根目录杂物 | `_gh_probe/`（GitHub API 探测脚本与 JSON）、`debt_report.json/md`、`github_structure_test_report.json`、`test_github_structure*.py`、`AGI_*_PROMPT.md`、`Floquet.lnk`：均已加入 `.gitignore`，是否删除等确认 |
| `thirdparty/MoS2-1Tp` | 5.1 MB 第三方验证数据（含 5.2 MB `wannier90_hr.dat`），目前未跟踪。若要进版本库建议走 LFS，或保留在 `.gitignore` 里由 `docs/THIRDPARTY_VALIDATION_1TPMOS2_2026-10-26.md` 记录下载地址 |

## 6. 建议的处理顺序

1. **提交**。159 个文件的改动没有任何版本边界，回滚和 review 都无从下手；
   建议按 0.1.7 → 0.2.0 拆成几个提交。
2. **`cli.py` 还是 2 169 行**，`build_parser` 单函数 274 行。`cli_plotting.py`
   拆出去之后剩下的是命令实现，可以按 `cmd_*` 分组继续拆。
3. **14 个死函数**：要么接进 CLI/测试，要么删。
4. D-1/D-3 的层次倒置：把 `drive_from_cfg` / `numerics_from_cfg` 迁到
   `core/model_factory`，`kpath_from_cfg` / `resolve_kmesh` 迁到 `core`，
   就能一次性消掉 D-1、D-2、D-3、D-8 的根因。
