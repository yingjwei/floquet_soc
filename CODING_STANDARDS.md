# 编码规范（CODING_STANDARDS）

适用对象：`floquet_soc/`、`tests/`、`tools/` 下的全部 Python 代码，以及 `configs/`、`docs/`
中被代码读取的键名与状态 token。

本文件只写**本仓库实际执行**的规则，每条规则都附「怎么核查」。规则与代码冲突时，按
第 2.3 节登记为已知偏差，然后改代码或改本文件——两边各说一套视为缺陷。

配套文档：[DIRECTORY.md](DIRECTORY.md)（文件放哪）、[docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md)
（怎么改）、[docs/CONFIG_REFERENCE.md](docs/CONFIG_REFERENCE.md)（配置键）、
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)（异常与退出码）。

> 文中出现的 `wannier90.win` / `wannier90_hr.dat` / `wannier90.chk` / `wannier90.eig` /
> `wannier90.spn` / `wannier90_wsvec.dat` / `wannier90_centres.xyz` 是**材料输入数据文件名**，
> 由 config 的 `root` + `files` 指向，不属于仓库内容（仓库内只有 `benchmarks_data/Pt/`
> 与 `thirdparty/MoS2-1Tp/` 的样本）。
>
> 文中 `文件.py:行号` 形式的引用是 **v0.2.0-rc1 快照**。行号会随代码漂移，核查时以
> 「文件 + 符号名」为准；若行号对不上而符号仍在，属于正常漂移，改本文件即可。
> （`validation/` 包在 v0.2.0 已拆成 `judgement → tolerances → protocol → report`
> 四层，旧名由 `protocol.py` re-export。）

## 0. 提交前必须跑的命令

```bash
python -m pytest -q                     # 单元测试；配置见 pyproject.toml [tool.pytest.ini_options]
ruff check floquet_soc tests            # 与 .github/workflows/ci.yml 一致；需 pip install -e ".[dev]"
python tools/debt_monitor.py --root .   # P1/P2/P3 债务扫描；退出码由 --max-p1 控制
python floquet.py status                # 模块状态表（floquet_soc/cli.py::STATUS）
```

`ruff` 来自 `pyproject.toml` 的 `dev` extra（`ruff>=0.1`），CI 里该步骤是
`continue-on-error: true`（只报告、不阻塞），但这不改变本规范。当前机器上
`python -c "import ruff"` 尚未安装，跑之前先 `pip install -e ".[dev]"`。

## 1. 命名

### 1.1 模块与文件

模块名 `snake_case`、全小写、名词短语；一个模块一个主题，不建 `utils.py` 之类的垃圾抽屉。

| 实例 | 位置 |
|---|---|
| `model_factory.py` / `spin_operator.py` / `spin_wannier.py` | `floquet_soc/core/` |
| `soc_splitting.py` / `spin_texture_map.py` / `floquet_points.py` | `floquet_soc/observables/` |
| `parallel.py` / `converge.py` / `scan.py` | `floquet_soc/workflows/` |
| `dft_spin.py` / `protocol.py` / `report.py` | `floquet_soc/validation/` |
| `test_<topic>.py`（如 `test_wsvec_flags.py`） | `tests/` |

### 1.2 类

`PascalCase`。异常类一律以 `Error` 结尾；数据/报告类用名词。

```
WannierModel            core/wannier.py
ValidationReport, Check core/validation.py
Drive                   drives/peierls.py
RashbaModel             benchmarks/rashba.py
WannierSpinOperator     core/spin_wannier.py:50
WannierInputError, HermiticityError            core/wannier.py:59,63
WannierCheckpointError                         core/chk.py:28
SpinInputError, MissingTransformError          core/spin_operator.py:39,43
WannierSpinOperatorError                       core/spin_wannier.py:31
UMatError                                      core/u_mat.py:69
DriveConfigError, TruncationWarning            drives/peierls.py:27,31（警告类以 Warning 结尾）
ConfigSchema, FilesConfig, DriveConfig …       core/config_schema.py
ValidationProtocol, Tolerance, CheckResult     validation/{protocol,tolerances}.py
（v0.2.0 起 validation 包拆成 judgement → tolerances → protocol → report 四层，
`validation/protocol.py` 继续 re-export 旧名字，导入路径不断）
```

测试类用 `Test<被测对象>`，方法用 `test_<行为>`，与 `unittest` 的发现规则一致
（例：`tests/test_ws_grid.py` 的 `TestWsSupercell.test_odd_grid_15x15`）。

### 1.3 常量

模块级常量 `UPPER_SNAKE`；私有常量再加前导下划线。

| 实例 | 位置 |
|---|---|
| `PASS, FAIL, WARN, BLOCKED, SKIP` | `core/validation.py:9` |
| `SPIN_HALF, SIGMA` | `core/spin_operator.py` |
| `BENCHMARKS` | `benchmarks/__init__.py:8` |
| `STATUS` | `cli.py:1648`（`status` 子命令的表） |
| `HERE, DEFAULT_OUT` | `cli.py:66,70` |
| `_KNOWN_TOP_LEVEL_KEYS, _KNOWN_SUBKEYS` | `core/config_schema.py`（`core/model_factory.py:15-19` re-export） |
| `TOLERANCES` | `validation/tolerances.py`（v0.2.0 拆出；`validation/protocol.py` 仍 re-export） |
| `NON_PASS, STATUSES, SUMMARY_ORDER, SEVERITY` | `validation/judgement.py`（同上，`protocol.py` re-export） |

禁止把常量散在函数体里当字面量用；一个值被两处以上读到就提成常量，并让两处都引用它
（`target_bands()` 是「VBM/CBM 只有一个定义」的正面例子，见 `observables/floquet_points.py:99-116`）。

### 1.4 私有成员

只在模块内部用的函数/类/变量加 `_` 前缀。

```
cli.py:  _spin_status_wannier, _jobs_for, _parallel_ok, _load_spin_or_exit,
         _pst_not_applicable, _reciprocal_basis, _resolve_rashba_anchor,
         _soc_window, _pst_bands, _lattice_from_cfg, _nw_from_cfg
core/cache.py:  _content_hash, _cache_key, _evict, _atomic_write
workflows/parallel.py:  _worker（仅由隐藏子命令 _kchunk 调用）
```

跨模块使用私有名是缺陷：`cli.py` 的 `_plot_scan` 曾被 `tools/scan_grid_parallel.py:176`
引用，而该函数已随绘图拆分迁到 `cli_plotting.plot_scan`，现在这一行是失效导入
（见第 2.3 节 D-4）。工具脚本要复用 CLI 逻辑时，让 `cli.py` 暴露公开接口，或直接从
`core` / `observables` 取函数。

### 1.5 CLI 子命令

规则：**子命令用 `snake_case`，处理函数叫 `cmd_<子命令>`，`snake_case` 与子命令字符一一对应**。
选项旗标用 `kebab-case`（`--n-step`、`--m-sp`、`--kmesh-n`、`--mask-split`、
`--inplane-ratio`、`--nk-seg`），argparse 自动把连字符转成 `args.n_step` 这类属性。

权威清单是 `cli.py::build_parser()`；下表为写作时的实测结果（20 个，其中 `_kchunk` 隐藏）：

| 子命令 | 处理函数 | 行号 | 用途 |
|---|---|---|---|
| `validate` | `cmd_validate` | 190 | 解析输入 + 数值检查 + 自旋算符状态 |
| `bands` | `cmd_bands` | 295 | 静态能带（npz + png） |
| `spin_static` | `cmd_spin_static` | 328 | 静态自旋纹理网格 |
| `spin_texture` | `cmd_spin_texture` | 772 | 通用自旋纹理图（`--mode full/window`） |
| `dft-spin-check` | `cmd_dft_spin_check` | 735 | 与 DFT 自旋纹理表对照 |
| `provenance` | `cmd_provenance` | 720 | 版本 / 配置哈希 / 输入 sha256 |
| `export_dressed` | `cmd_export_dressed` | 666 | 把光缀饰 `H_p(R)` 写成 `wannier90_hr_p<p>.dat` |
| `floquet_points` | `cmd_floquet_points` | 599 | 指定 k 点的带分辨 Floquet 自旋 |
| `floquet_bands` | `cmd_floquet_bands` | 549 | 静态带 vs 准能量/谱函数 |
| `soc_scan` | `cmd_soc_scan` | 510 | α_R / Δ_spin / PST 随 γ 扫描 |
| `benchmark` | `cmd_benchmark` | 1611 | 解析模型 benchmark（`--which`） |
| `_kchunk` | `cmd_kchunk` | 1638 | 隐藏 worker：算一个 k 块并写 npz |
| `status` | `cmd_status` | 1688 | 模块状态表 |
| `spectrum` | `cmd_spectrum` | 872 | 谱函数 A(k,E) |
| `spin_floquet` | `cmd_spin_floquet` | 934 | 周期平均自旋纹理 |
| `soc` | `cmd_soc` | 1035 | SOC 相关带分裂 / Kramers 诊断 |
| `pst` | `cmd_pst` | 1325 | 持久自旋纹理分析 |
| `rashba` | `cmd_rashba` | 1180 | 带边对的线性 Rashba 拟合 |
| `scan` | `cmd_scan` | 1478 | 驱动参数扫描（`--track` 可选） |
| `converge` | `cmd_converge` | 1533 | `n_step` / `m_sp` 收敛 |

**唯一例外**：`dft-spin-check` 用连字符（历史命令名，`cmd_dft_spin_check` 用下划线，
`python floquet.py dft-spin-check --help` 是权威）。新增子命令一律 snake_case，
不要再扩大这个例外。

行号会随 `cli.py` 演进而漂移；重新核对用：

```bash
python -c "import floquet_soc.cli as c; print(sorted(c.build_parser()._subparsers._group_actions[0].choices))"
python floquet.py <子命令> --help
```

第一条直接打印 `build_parser()` 注册的全部子命令（实测输出即上表的 20 个名字）。

### 1.6 输出目录与 `--config` / `--outdir` 约定

- 每个计算型子命令都有 `--config`（`required=True`）与 `--outdir`（`default=None`）。
- `--outdir` 缺省时回落到 `DEFAULT_OUT/<name>/<static|floquet|dressed|…>`，
  `DEFAULT_OUT = $FLOQUET_SOC_OUT` 或 `./runs`（`cli.py:70`）。
- 状态打印风格：先一行 `<命令名>: <关键参数>`，再逐项缩进细节，最后 `-> <产物路径>`。
  照 `cmd_floquet_points`（`cli.py:620,649-661`）与 `cmd_benchmark`（`cli.py:1630-1633`）写。
- 阻塞类失败统一打印 `BLOCKED: <原因>` 并 `return 2`（`_load_spin_or_exit`，
  `cli.py:488-506`）。

## 2. 模块职责与依赖方向

### 2.1 分层

```
core        数据与不变量：win/hr/chk/eig/spn/wsvec 解析、WannierModel、H(k)、
            自旋算符、缓存、溯源、config schema、ValidationReport
drives      周期驱动：A(t)、Peierls H(k,t)、贝塞尔截断守卫
solvers     求解器：U(T) 演化、Sambe 交叉验证、van Vleck、态匹配
observables 观测量：自旋纹理、谱函数、SOC 分裂、PST、Rashba 拟合、Floquet 点
workflows   多 k / 多参数流程：scan、converge、parallel
benchmarks  解析模型 + 真实材料 benchmark（注册在 BENCHMARKS）
validation  交叉验证：DFT 自旋对照（dft_spin）、验证协议与报告渲染（protocol/report）
cli         参数解析与命令实现（cli.py）、绘图适配（cli_plotting.py）
tools       仓库外维护脚本，不打包
tests       unittest 测试
```

### 2.2 允许方向（实测）

| 包 | 允许 import | 实测到的跨包依赖 |
|---|---|---|
| `core` | 标准库、numpy/scipy、自身子模块 | 仅 `core/config_schema.py`（同层） |
| `drives` | 标准库、numpy、scipy | 无 |
| `solvers` | `drives`、同包 | `solvers/evolution.py:33` → `drives.peierls`；`solvers/sambe.py:24` → `.evolution` |
| `observables` | `solvers`、`drives`、`plot_style`、同包 | `observables/floquet_bands.py:22-24`、`floquet_spin.py:42`、`floquet_points.py:23-24`、`soc_scan.py:26-31` |
| `workflows` | `core`、`observables`、`solvers`、`drives` | `workflows/scan.py:14-16`、`converge.py:14`、`parallel.py:33,35-38` |
| `benchmarks` | `core`、`drives`、`solvers`、`observables`、`plot_style` | `benchmarks/floquet_rashba.py:27-36` 等 |
| `validation` | 标准库、`core.validation`、`observables`（仅 `dft_spin`） | `validation/protocol.py:46` → `core.validation`；`validation/report.py:50` → `.protocol`；`validation/dft_spin.py:30` → `observables.spin_plot` |
| `cli` | 全部 | `cli.py:22-64` |
| `tests` | 全部，惯例通过 `floquet_soc.cli` 取 `load_config` / `build_model` / `main` | 例：`tests/test_stage_a.py:16` |
| `tools` | 全部，但只能碰公开名 | 见 2.3 D-4 |

**硬规则（当前代码满足，新代码必须继续满足）**

1. `core` 不得 import `cli`。实测：`core/*.py` 里没有 `from ..cli`（核查命令见 2.4）。
   这条曾是真问题，`core/model_factory.py:1-8` 的 docstring 记录了「`workflows.parallel`
   不得不 `from ..cli import ...`」的历史，迁移后 `load_config` / `build_model` 落在
   `core.model_factory`。`cli.py:77` 仍然 `from .core.model_factory import load_config,
   build_model  # noqa: F401`，那只是**兼容 re-export**：新代码从 `core.model_factory` 导入，
   不要从 `cli` 导入，否则又造出一条 `core → cli` 的隐形依赖。
2. `observables` 不得 import `benchmarks`。实测：`observables/*.py` 里没有
   `from ..benchmarks`。解析模型是 benchmark 的资产，观测量的输入只有 `model` + spin 算符。
3. `solvers` / `drives` 不得 import `observables`、`workflows`、`benchmarks`、`cli`。
   实测成立。
4. `validation` 不得 import `cli`；`protocol` 层不得 import `observables`（保持可被
   benchmark 与 CI 独立复用）。当前 `protocol.py` / `report.py` 干净，`dft_spin.py` 仍需
   绘图栈，属特例，已在 `validation/__init__.py` 里改成惰性导出。
5. `core` 不得反向依赖 `benchmarks`。**当前不满足**，见 D-1。

### 2.3 已知偏差（实测，按需整改；不要假装不存在）

| ID | 偏差 | 位置（写作时实测） | 影响 | 整改建议 |
|---|---|---|---|---|
| D-1 | `core` → `benchmarks`（解析模型类） | `core/model_factory.py:105-106`（`from ..benchmarks.rashba import RashbaModel`、`..benchmarks.rashba_dresselhaus import RashbaDresselhausModel`，函数内延迟导入） | 只 import `core` 的库用户调用 `build_model` 处理 `kind="analytic"` 时会连带拉起 `benchmarks` 包；而 `benchmarks/__init__.py` 又导入 `mat_c_spin`/`pt`，它们反过来 import `cli`（D-2），于是 analytic 配置会顺带拉进 CLI + matplotlib | 把 `RashbaModel` / `RashbaDresselhausModel` 迁到 `core/`（建议新增模块 `core/analytic.py`，写作时尚不存在），`benchmarks/rashba.py` 只做 benchmark 与 re-export；或在 `core` 里放一个「模型工厂注册表」，`benchmarks` 在 import 时注册自己 |
| D-2 | `benchmarks` → `cli` | `benchmarks/mat_c_spin.py:43`（`load_config`）、`:48`（`build_model, kpath_from_cfg`）；`benchmarks/pt.py:35`（`load_config`）、`:68`（`build_model`）、`:156`（`resolve_kmesh`） | benchmark 依赖命令层，`python -m pytest tests/test_stage_d.py` 之类必须先 import `cli`；也让 D-1 变成循环风险 | 改从 `core.model_factory` 取 `load_config`/`build_model`；`kpath_from_cfg`、`resolve_kmesh` 迁到 `core` 或 `observables.spin_plot`（`resolve_kmesh` 只依赖 cfg + lattice） |
| D-3 | `workflows` → `cli` | `workflows/parallel.py:34`（`drive_from_cfg, numerics_from_cfg`） | 并行层把 CLI 的配置读取器当库函数用；子进程入口 `_kchunk` 因此依赖整条 CLI 导入链 | 把 `drive_from_cfg` / `numerics_from_cfg` 迁到 `core/model_factory`（它们只读 `cfg["drive"]` / `cfg["numerics"]`），`cli` 保留同名薄封装 |
| D-4 | `tools` → `cli` 私有名，且已失效 | `tools/scan_grid_parallel.py:122`（`from floquet_soc.cli import DEFAULT_OUT`）、`:176`（`from floquet_soc.cli import _plot_scan`）；`_plot_scan` 在 `cli.py` 已不存在，绘图拆分后叫 `cli_plotting.plot_scan` | 该脚本跑到出图那一步会抛 `ImportError` | 改成 `from floquet_soc.cli_plotting import plot_scan`；`DEFAULT_OUT` 要么在 `core` 里定义，要么脚本自己读 `$FLOQUET_SOC_OUT` |
| D-5 | 同包内用绝对包名而非相对名 | `observables/floquet_spin.py:135`（`from ..observables.spin_texture import spin_texture`）、`observables/soc_scan.py:27-28` | 同层绕行不影响依赖方向，但重命名包时会漏改 | 改成 `.spin_texture` / `.spin_plot` / `.pst` |
| D-6 | 库代码里的 `print` | `observables/spin_texture_map.py:141`（`print(f"figure: {path}")`，函数同时 `return path`） | 库调用方无法抑制输出；CI 日志污染 | 删掉该 `print`，输出交给 `cli`（`cli.py:834` 已有自己的回执） |
| D-7 | 配置键被读取但不在 allowlist | `cli.py:1208` 读 `rashba_fit.fallback_kmax`、`cli.py:1172` 读 `rashba_fit.direction_label`，而 `core/config_schema.py` 的 `rashba_fit` 子键集只有 `anchor/direction/nk/kmax/kmin/step/r2_thr/alpha_ratio_thr/split_r2_thr` | 写进 JSON 会被 `validate_cfg` 拒绝，等于这两个旋钮只能靠代码默认值 | 二选一：把两个键加进 schema + `docs/CONFIG_REFERENCE.md`，或删掉读取并写死 |

偏差登记后必须附整改建议；整改完成时同一条目改为「已修复（版本/日期）」。

### 2.3.1 2026-10-28 复核（实测行号已漂移，补两条新偏差）

逐条重测，与上表的差异：

| ID | 复核结果 |
|---|---|
| D-1 | **仍未修**，且范围扩大。除 `core/model_factory.py:127,128`（Rashba / RashbaDresselhaus）外新增 `:139`（`from ..benchmarks.kane_mele import KaneMeleModel`）。三个都是函数内延迟导入，`import floquet_soc.core` 本身不触发（实测 `import floquet_soc` 0.8 ms，不拉 matplotlib / cli / benchmarks），只有 `build_model(kind="analytic")` 才会。 |
| D-2 | **仍未修**：`benchmarks/mat_c_spin.py:43,48`、`benchmarks/pt.py:35,68,156`，行号与上表一致。 |
| D-3 | **仍未修，且新增一处**：`workflows/parallel.py:34` 之外还有 `workflows/run_input.py:34`（`from ..cli import drive_from_cfg`）。 |
| D-4 | **已修复（2026-10-28）**：`tools/scan_grid_parallel.py` 改成 `from floquet_soc.cli_plotting import plot_scan`，并用 `outputs/MAT_C/scan/scan_points.csv` 的 13 行真实数据跑通出图（116 KB PNG）验证过。注意 `DEFAULT_OUT` 仍在 `cli.py:73`，脚本照旧可以导入。 |
| D-5 | **已修复**：`observables/floquet_spin.py` 与 `soc_scan.py` 里同层绝对导入已消失；现存 `..core` / `..solvers` / `..observables` 都是跨层引用，不属本条。 |
| D-6 | **仍未修**：`observables/spin_texture_map.py:141` 的 `print` 还在，另新增 `observables/edge.py:357` 的进度 `print`。`core/validation.py:77-82` 的 `print` 属于报告打印器，可接受。 |
| D-7 | 未复核（需要逐键对照 `config_schema.py` 与 `CONFIG_REFERENCE.md`）。 |
| **D-8** | **`tools/batch_spin_texture.py:20`**：`from floquet_soc.cli import cmd_spin_texture` —— 工具脚本直接调 CLI 的命令实现（`cmd_*` 是命令层内部函数，不是库 API），与 D-4 同类。建议改为调用底层的 `observables.spin_texture_map` 入口。 |

## 2.4 依赖方向的核查命令

在仓库根目录跑（Windows PowerShell 与 bash 通用，纯标准库）：

```bash
python -c "import pathlib,re; [print(f'{p}:{i}: {l.strip()}') for p in pathlib.Path('floquet_soc').rglob('*.py') for i,l in enumerate(p.read_text(encoding='utf-8').splitlines(),1) if re.search(r'from\s+\.+cli\b', l)]"
python -c "import pathlib,re; [print(f'{p}:{i}: {l.strip()}') for p in pathlib.Path('floquet_soc').rglob('*.py') for i,l in enumerate(p.read_text(encoding='utf-8').splitlines(),1) if re.search(r'from\s+\.+benchmarks\b', l)]"
```

期望（写作时实测）：

- 第一条：`__main__.py:5`（入口，允许）+ D-2 的 5 行（`benchmarks/mat_c_spin.py:43,48`、
  `benchmarks/pt.py:35,68,156`）+ D-3 的 1 行（`workflows/parallel.py:34`），
  另有 `core/model_factory.py:5` 是 docstring 里的文字命中、不是 import。
- 第二条：`cli.py:1612`（命令层，允许）+ `benchmarks/spin_degenerate.py:19`
  （同包内经包名导入，属 D-5 类写法）+ D-1 的 2 行（`core/model_factory.py:105,106`）。

## 3. Docstring 标准

### 3.1 模块级 docstring 四段式

每个模块的第一段 docstring 必须能回答四个问题，缺一即视为未完成：

| 段 | 内容 | 反例 |
|---|---|---|
| 定义 | 这个模块算什么量、符号/单位是什么 | 「工具函数集合」 |
| 约定 | 单位、坐标约定、数组形状、符号（sign）约定 | 只写公式不写单位 |
| 适用条件 | 在什么体系/什么近似下成立 | 「通用」 |
| 已知限制 | 什么情况下结果不可定量、跳过了什么 | 省略 |

### 3.2 范本（照抄结构，不要照抄内容）

- `floquet_soc/core/wannier.py:1-14`：先一句定位，再 `Conventions` 段列 R 向量、
  分数坐标、`H(k) = sum_R H(R) exp(2*pi*i k.R) / ndegen(R)` 三条约定。配套的
  `ws_supercell` docstring（`:23-46`）在 `Notes` 里记录 v0.1.5 的修正、
  错误表现（`max|S-S^dag| ~ 1`）和影响范围——这是「已知限制 + 修正追溯」的样板。
- `floquet_soc/observables/soc_splitting.py:1-34`：`Definitions`（静态/驱动分裂）、
  `Effective SOC fitting`（通用线性模型，不套 Rashba 公式）、`SOC on/off`
  （同基组才能相减，否则 `NEEDS_INPUT`）。一个 docstring 同时给出定义、适用条件和拒绝条件。

补充范本：`observables/floquet_spin.py:1-22`（两条谱密度「符号版/绝对值版必须分开」
写成硬约束）、`observables/floquet_points.py:99-116`（`target_bands` 说明
`num_electrons` 有/无两种分支下标签怎么给，且不把 `band0` 冒充 VBM）。

### 3.3 函数与方法

- 公开函数：一句祈使句 + 参数形状 + 返回 dict 的键。返回 dict 时必须列键名，
  例：`core/spin_operator.py:347-358`（`load_spin_for_model` 列出 `ops/spn/basis/
  status/metadata/checks`，并声明抛 `MissingTransformError`）。
- 返回 dict 的键就是 API：改键名等于改接口，必须同步调用方 + 本文件 + 相关文档。
- 数值函数要写容差出处，例：`core/spin_wannier.py:155-158` 的 `at()`
  写明 `shape (3,nw,nw)`；`hermiticity_offgrid` 写明「必须 ~ 机器精度」。
- 形状/单位写不清楚时，docstring 里加一行 `Returns`/`Parameters` 段，不要靠读者猜。

## 4. 数值诚实与状态 token

这是本仓库最容易出事的地方：代码算得出来 ≠ 结论成立。

### 4.1 两层词表（都在代码里）

1. **报告层**（`core/validation.py`）：`PASS, FAIL, WARN, BLOCKED, SKIP` 五个 token 是
   `Check` 唯一接受的取值（`core/validation.py:9,20-22`，其它字符串直接 `ValueError`）。
   `ValidationReport.add(name, status, detail, value=None, tol=None)` 是唯一入口。
2. **协议层**（`validation/protocol.py`）：在报告层之上补 `NEEDS_INPUT`、`NOT_VALIDATED`、
   `UNCONVERGED`、`NOT_APPLICABLE`（`:63-70`），并提供 `NON_PASS`、`STATUSES`、
   `assert_token_consistency()`（`:817`）与 `cross_validate()`（`:718`）。
   `validation/report.py` 在渲染 `report.md`/`report.json` 前调用
   `assert_token_consistency`，把「WARN 被计入 PASS」变成 `AssertionError` 而不是一张好看的报告。

### 4.2 逐个 token 的含义与使用规则

| token | 含义 | 用在哪 | 硬规则 |
|---|---|---|---|
| `PASS` | 检查跑了，且数值判据满足 | `ValidationReport`；`validation/report.py` 汇总 | 必须有**独立**判据：不依赖被测代码自身的假设（解析恒等式、Sambe vs 演化、WS 回归、DFT 对照）。没有独立判据的「自洽」只能记 WARN |
| `WARN` | 检查跑了，判据不满 / 质量不足，但不是程序错误 | 例：`spn_spin_sum_rule`、`static_gap`（金属）、`pt_kramers_offgrid` | **不得**在文字、图注、报告标题里写成 PASS；不得用「放宽容差」把它变 PASS |
| `FAIL` | 判据被违反 → `validate` 返回 1 | `cli.py:287-288` | 出现 FAIL 就不得发布该材料的定量结论 |
| `BLOCKED` | 缺输入/缺变换，检查**没能跑** | `cli.py:289-291` 返回 2；`_load_spin_or_exit` | 必须同时打印缺哪个文件；不得用近似值顶上 |
| `SKIP` | 配置里没有这项输入，检查不适用 | `cli.py:116`（无 spin 源）、`cli.py:260`（无 `num_electrons`） | 只用于「配置未要求」，不用于「跑失败了」 |
| `GAP` | 功能缺口（未实现/未验收） | 验收文档，如 `docs/PHASE_A_ACCEPTANCE.md` §4 的 `.u.mat` 行 | 只出现在文档层；不要塞进 `ValidationReport`（会被 `ValueError` 拒绝）。注意该行的 `GAP` 现已被 `core/u_mat.py` 补上、而验收文档尚未同步——这正是「代码与登记表必须一起改」的例子 |
| `NEEDS_INPUT` | 语义上需要额外输入才能定义该量 | `observables/soc_splitting.py:155-193`（`soc_off_difference` 返回 `dict(status="NEEDS_INPUT", ...)`） | 缺 SOC-off / 异基组时**禁止伪减法**，见 4.3 |
| `NOT_VALIDATED` | 某条代码路径的物理未验证 | `core/spin_wannier.py:226`（shifted-mesh alias 回退的 detail 前缀） | 该状态下的离网格结果禁止定量使用；PASS 只能针对网格点 |
| `NOT_APPLICABLE` | 物理上无定义（不是没算） | `cli.py:1284`（PT 体系单带 PST）、`benchmarks/pt.py:138`（SOC 分裂）、npz 的 `note` 字段 | 写进产物（`system_type` / `note`），别只写在控制台 |
| `UNCONVERGED` | 收敛判据未过 | 光子窗 `m_sp`：逐态权重亏空 `D_i > 1e-3`；`converge` 输出 `accepted_m_sp`、`n_deficit_gt_1e3`（`cli.py:1571-1575,1593`） | 受影响态的权重/自旋谱/PST 类求和禁止进入结论；`accepted_m_sp` 记进产物 |

### 4.3 三条硬规则

1. **WARN 不得表述为 PASS。** 依据 `docs/STATUS_REGISTRY.md` §8.1；代码侧由
   `validation/protocol.py::assert_token_consistency` 与
   `validation/report.py` 的「非 PASS 项」小节强制。改报告措辞等于改结论，需在
   `docs/STATUS_REGISTRY.md` 里同步条目。
2. **没有独立验证不得标 PASS。** 「代码跑通」不是 PASS；PASS 要有会在实现写错时失败的
   对照物。现成的强证据：`benchmarks/rashba.py:64-106`（解析恒等式、
   spin-momentum locking、PST 特征值）、`solvers/sambe.py::sambe_vs_evolution`
   （两套求解器互校）、`tests/test_ws_grid.py`（奇 `mp_grid` 的 R 集回归）。
3. **`NEEDS_INPUT` 时禁止伪减法。** 引用 `observables/soc_splitting.py:29-34`：
   两个 Hamiltonian 只有在共享 Wannier 基与规范时才能相减；`soc_off_difference`
   用 `win/hr/centres` 的哈希判定，不一致就返回 `NEEDS_INPUT` 并列出缺失文件。
   对应 `docs/STATUS_REGISTRY.md` §4 的 NI-01。禁止用「两个不同 run 的矩阵相减」
   冒充 SOC 强度；没有 SOC-off 数据时只能叫 spin-related spectral splitting
   （见 `docs/PHASE_B_ACCEPTANCE.md` §4）。

## 5. 测试要求

1. **框架**：`unittest.TestCase`，与 `pyproject.toml` 的 `testpaths = ["tests"]` 配合；
   `python -m pytest -q` 与 `python -m unittest discover -s tests -v` 都必须能跑。
2. **`sys.path` 注入**：测试文件顶部写

   ```python
   HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
   if HERE not in sys.path:
       sys.path.insert(0, HERE)
   ```

   范本：`tests/test_stage_a.py:12-14`（另有 20 余个文件同款）。
3. **真实材料必须可跳过**：数据依赖用 `@unittest.skipUnless(...)` 或
   `raise unittest.SkipTest(...)`，并在 `setUpClass` 里检查文件存在。
   范本：`tests/test_ws_grid.py:33,80`（`HAVE_MOSSE` + `skipUnless`）、
   `tests/test_pt_physics.py:106`、`tests/test_spin_wannier.py:71-75`。
   仓库外的可选 fixture 用环境变量开关，不要写死路径：`tests/test_spin_wannier.py:25`
   的 `FLOQUET_SOC_FORMATTED_SPN`。
4. **单个测试 ≤ 60 s**：整轮回归必须能在 10 分钟量级跑完（v0.1.7-rc1 存档
   `docs/release/RELEASE_TEST_RESULTS_v0.1.7-rc1.txt`：97 项 / 548.9 s，均值 ≈5.7 s/项）。
   超时的做法是缩小网格/降低 `n_step`，不是删断言。
5. **新增功能必须带独立验证证据**：新增观测量/求解器要有一个「实现写错就会红」的测试。
   现成范例：`tests/test_hermiticity_guard.py`（非厄米必须抛 `HermiticityError`）、
   `tests/test_stage_b.py`（Sambe vs 演化、γ→0 恢复静态）、
   `tests/test_result_correctness.py`、`tests/test_wsvec_flags.py`。
6. **禁止写死仓外绝对路径**。当前 `tests/` 实测为 0 处（核查命令见下）。
   允许的写法只有：仓库内相对路径（`HERE/configs/...`）、`tempfile`、
   环境变量指定的可选 fixture。
7. **产物落点**：新测试一律写 `tempfile`（`TemporaryDirectory` / `mkdtemp`，现有 17 处，
   例 `tests/test_cache.py:32`、`tests/test_export_dressed.py:48`）。
   **已知例外**（历史 stage 测试，别照抄）：`tests/test_stage_a.py:29`、
   `test_stage_b.py:29`、`test_stage_c.py:25`、`test_stage_d.py:21`、
   `test_spin_wannier.py:21` 把产物写到仓内 `outputs/_tests*`。
8. `FLOQUET_SOC_JOBS=1` 是官方环境变量（`cli.py:461` 的 `_jobs_for`），用于进程池不可用的
   环境（沙箱禁止命名管道）强制串行；它不改变任何数值结果。

核查「测试里有没有仓外绝对路径」：

```bash
python -c "import pathlib,re; pat=re.compile(r'[A-Za-z]:[\\/]{1,2}(?:Users|Floquet)'); [print(f'{p}:{i}: {l.strip()}') for p in pathlib.Path('tests').rglob('*.py') for i,l in enumerate(p.read_text(encoding='utf-8').splitlines(),1) if pat.search(l)]"
```

## 6. 类型与风格

1. **`from __future__ import annotations`**：`floquet_soc/` 下每个新模块第一行之后就要有。
   现状：`version.py`、`__main__.py`、`core/cache.py` 与 5 个 `__init__.py`
   （`floquet_soc/`、`core/`、`drives/`、`observables/`、`solvers/`）缺，属既存偏差；
   `tools/debt_monitor.py` 的 P3 检查会把「库模块缺 future import」列出来。
2. **类型注解用于公共 API**：跨包被 import 的函数要注解，例
   `core/model_factory.py:27,38`（`validate_cfg(cfg: dict) -> None`、
   `load_config(path: str) -> dict`）、`core/provenance.py`
   （`collect(config_path: str, cfg: dict | None = None, extra: dict | None = None) -> dict`、
   `write(prov: dict, outdir: str, name: str = "provenance.json") -> str`）、
   `core/wannier.py` 的异常与 `WannierModel` 方法。
   以 numpy 数组为主的数值内核允许省注解，但 docstring 必须给形状（见 3.3）。
3. **禁止可变默认值**：`def f(x=[])` / `def f(x={})` 一律禁止；用 `None` + 函数内构造。
   实测当前 `floquet_soc/` 无此类签名（核查命令见下）。`cfg.get("kpath", [])` 这种
   「读取默认」是允许的，因为它不跨调用共享状态。
4. **行宽 88**：`pyproject.toml:53` `line-length = 88`，`:58` `ignore = ["E501"]`。
   即：**88 是目标，但 E501 目前不报错**。既然不强制，就不要靠长行偷懒；新增代码尽量
   ≤88 列，既存长行可在改动该函数时顺手折断。
5. **lint 规则集**：`select = ["E", "F", "W", "I", "UP", "B"]`（`pyproject.toml:57`）。
   `I` 管导入顺序，`UP` 把 `typing.List` 之类改成内建泛型，`B` 抓可变默认值与可疑
   `except`，`F811` 抓同一模块里重复定义/重复导入同名对象（例如把 `PASS` 从两个模块各导一次）。
   代码里 `# noqa: BLE001` 出现在宽 except 上（`cli.py:197` 等）——`BLE001` 不在选中规则里，
   该注释目前是**意图标记**，不是必需抑制；保留它是因为它明确说「这里故意 catch 宽的」。
6. **异常用具体类**，不要 `raise Exception`：
   `WannierInputError`、`HermiticityError`（`core/wannier.py:59,63`）、
   `WannierCheckpointError`（`core/chk.py:28`）、
   `SpinInputError`、`MissingTransformError`（`core/spin_operator.py:39,43`）、
   `WannierSpinOperatorError`（`core/spin_wannier.py:31`）、
   `UMatError`（`core/u_mat.py:69`）、
   `DriveConfigError`（`drives/peierls.py:27`）、
   `MissingInputError`（`validation/protocol.py:107`）。
   新异常继承最接近的既有基类（`WannierInputError` 继承 `RuntimeError`，
   `HermiticityError` 继承 `WannierInputError`——这样调用方按基类 catch 也能工作）。

核查可变默认值：

```bash
python -c "import pathlib,re; pat=re.compile(r'def .*=\s*(\[\]|\{\})\s*[,)]'); [print(f'{p}:{i}: {l.strip()}') for p in pathlib.Path('floquet_soc').rglob('*.py') for i,l in enumerate(p.read_text(encoding='utf-8').splitlines(),1) if pat.search(l)]"
```

## 7. 错误处理原则

**明确拒绝优于猜测。** 三种做法按优先级：

1. **抛具体异常**，消息里给「缺什么、期望什么」。
   - `HermiticityError`（`core/wannier.py:63-70`）的 docstring 直接写明：
     「Raised instead of silently averaging, because a non-Hermitian H(k) means the
     real-space data is wrong; `np.linalg.eigvalsh` would otherwise read one triangle and
     return plausible-looking but wrong eigenvalues.」——禁止 `0.5*(H+H†)` 掩盖。
   - `build_model` 的兜底错误（`core/model_factory.py:101-103`）：
     `Wannier model needs one of: win+hr, chk+hr, or chk+eig (win/hr missing)`。
   - `MissingTransformError` 携带 `missing_files`（`core/spin_operator.py:43-48`），
     消息里带 `num_bands`/`num_wann`、两条可行路径（`.chk + .eig` 或
     `_u.mat [+ _u_dis.mat] + .eig`）、解析顺序（config → spn 同名的 seedname →
     旧 `wannier90.*` 名）与实际缺失文件（`:445-457`）；若只找到 U 矩阵而缺 `.eig`，
     会追加一句说明（`:453-456`）。
2. **CLI 层转成 BLOCKED + 退出码**，不吐 traceback：`_load_spin_or_exit`
   （`cli.py:488-506`）打印 `BLOCKED: …` 与 `missing files: …`，调用方 `return 2`。
3. **只有边界可以宽 catch**：`cli.py` 里对可选增强（provenance 写入、drive 解析、gauge
   test）用 `except Exception` 并带 `# noqa: BLE001`，且必须打印或降级成 WARN 行；
   物理/数值路径**不准**宽 catch。

错误消息的检查清单：

- 有没有列出**具体文件路径**？（`missing files: …`）
- 有没有说**期望值/期望范围**？（`must be >= 0, got -1`、`eigenvalues in [a,b] must lie in [-1,1]`）
- 有没有说**下一步**？（`provide wannier90.chk + wannier90.eig`、`provide wannier90_centres.xyz`）
- 有没有被 `docs/TROUBLESHOOTING.md` 收录？新增错误类要加进去。

## 8. 提交与发布

### 8.1 版本号三处一致

| 位置 | 当前值 | 角色 |
|---|---|---|
| `VERSION` | `0.1.7-rc1` | 人读的发布号 |
| `floquet_soc/version.py::__version__` | `0.1.7-rc1` | 代码单一来源（`pyproject.toml` 的 `dynamic.version` 从它读） |
| `floquet_soc/__init__.py` | `from .version import __version__` | 导出，不重复写字符串 |

发版前核对：

```bash
python -c "import pathlib; print(pathlib.Path('VERSION').read_text().strip())"
python -c "import floquet_soc; print(floquet_soc.__version__)"
python floquet.py --version
```

三行输出必须相同。

### 8.2 发布产物（流程，不代表现在就发版）

1. 新增 `docs/release/RELEASE_NOTES_<version>.md`（现有 v0.1.1 … v0.1.7 均在 `docs/release/`，
   不要放根目录）。
2. 全量回归并归档 `docs/release/RELEASE_TEST_RESULTS_<version>.txt`
   （命令与统计口径照 `docs/release/RELEASE_TEST_RESULTS_v0.1.7-rc1.txt`）。
3. 在 `CHANGELOG.md` 顶部加一节，写用户可见的变化与已知限制，不写内部重构细节。
4. 更新 `docs/STATUS_REGISTRY.md` 的非 PASS 项（见 8.3）。
5. 打 annotated tag（`STATUS_REGISTRY.md` 冻结基线的记录方式）：`git tag -a v<version> -m "<说明>"`。
   本仓库的规矩是 tag 之后不再就地修改同一 tag 的内容（`docs/STATUS_REGISTRY.md` §8.5：
   冻结后改代码必须新开分支并打新 tag）。

### 8.3 `docs/STATUS_REGISTRY.md` 的更新义务

- 每个非 PASS 状态（WARN / NOT_APPLICABLE / NOT_VALIDATED / UNCONVERGED / BLOCKED /
  NEEDS_INPUT / FAIL / SKIP）都要有：来源文件、含义、限制类别（物理/数值/数据-环境/接口约定）、
  解决条件。新增一条就补一行，**不许**用总 PASS 数掩盖（§8.4）。
- 被取代的旧结论要显式标「已撤回/已取代」并保留原条目（例：§2.5 的 H-PASS-01、
  H-W-01 的 TRS=2.000），同时禁止再引用（§8.3）。
- 当前表记录的是 `v0.1.0-rc1` 冻结基线，而工作树版本已到 `0.1.7-rc1`。为新材料/新版本登记
  状态时，按 §8.5 另开基线小节，写清对应的 `VERSION`、tag 与测试存档，不要混进旧基线。

## 9. 禁止清单

简短、可核查。违反任何一条，review 直接打回。

1. **硬编码绝对路径（仓外）**。允许的唯一形态是被注释掉的溯源说明
   （`plot_style.py:5`、`observables/rashba_fit.py:5` 的「来源脚本」路径，只在 docstring 里）。
   现存违规：`tools/validate_thirdparty_1tpmos2.py:16,22` 写死 `D:/Floquet/floquet_soc`——
   改 `--config` 参数或相对仓库根的路径。
2. **库代码 `print`**。`floquet_soc/` 下除 `cli.py` / `cli_plotting.py` 外不得输出；
   现存例外：`core/validation.py:76-82`（`ValidationReport.print()` 是该报告的显示方法，
   保留）与 D-6。
3. **裸 `except:` 吞异常**。实测 0 处；也不要写 `except Exception: pass`。
   宽 catch 只允许在 CLI/绘图边界（见第 7 节），并且必须留下可见痕迹。
4. **静默回退到近似值**。非厄米 H(k)、缺变换文件、异基组 SOC 相减、shifted-mesh 离网格——
   一律显式 `HermiticityError` / `MissingTransformError` / `NEEDS_INPUT` /
   `NOT_VALIDATED`，不得「平均一下继续算」。
5. **用删除产物目录当「修复」**。`outputs/` 被 `.gitignore` 忽略，删掉不可从 git 恢复，
   而 `docs/STATUS_REGISTRY.md` §1/§2 的 WARN 条目正是引用其中的 `validate.md` /
   `report.md` / `*.npz` 作为证据。要让检查项消失，改代码或改登记表，不要 `rm -rf outputs`。

## 10. 本文件自身的维护

- 规则改动 = 影响所有新代码，需在 `CHANGELOG.md` 记一行，并在 `DIRECTORY.md` 保持路径正确。
- 新增「已知偏差」时给出可复现的核查命令；整改完成改成「已修复（版本/日期）」。
- 与 `docs/DEVELOPER_GUIDE.md` 的分工：本文件说**必须怎样**，那份说**怎么做**。
  两边描述同一流程时以本文件为准，`DEVELOPER_GUIDE` 负责给可复制粘贴的步骤。


---

## 2026-12-24 整改批次约定

- 驱动/场强转换只能在 `floquet_soc/drives/peierls.py`（`Drive.gamma/q0/e_peak`、`gamma_from_phase_eta`）；脚本禁止自写 `e0 = eta*omega/(a/10)` 一类换算。
- 一阶 van Vleck 统一用 `mnosp/van_vleck.py` 的 `[H_q, H_-q]/(q hw)`；禁止在脚本里复制 Bessel 系数或对易子。
- 旧脚本迁移只允许薄封装：配置读取 `core.model_factory.load_config/build_model`，驱动/求解用 `drives.peierls`、`workflows.legacy_gap_tools`，输出用 `workflows.run_dirs.make_run_dir`（`outputs/<材料>/<run_id>/`，拒绝覆盖非空目录）。
- 任何 Chern/SHC 结论先过 `observables/topology_admission.py::admission_check`（固定秩直接/间接隙、FHS 链路奇异值、网格稳定）；未过即 `UNCONVERGED`。
- 引导脚本（`floquet_mat_b.py` 等）不得再出现 `sys.path.insert` 指向机器绝对路径、外部材料模块导入（`orbital_hotspots`、`floquet_vanvleck`）或强制 `0.5*(H+H†)` 掩盖非厄米。
- 绘图只输出 PNG，且只通过只读风格基线 `plot_style.apply_style/tokens/save_png`（`workflows.dressed_export.load_plot_style` 加载）；禁止 `.pdf/.svg`。
- 缺输入（配置、win/hr、中心文件、费米能）必须显式记 `MISSING/NEEDS_INPUT` 并继续，不得静默跳过或伪造。
