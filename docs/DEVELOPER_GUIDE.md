# 开发者指南（DEVELOPER_GUIDE）

面向要改这个仓库的人：怎么装、怎么跑、怎么加材料/benchmark/观测量/验证检查，以及哪些坑
是已知的。规范层面的「必须怎样」写在根目录 [CODING_STANDARDS.md](../CODING_STANDARDS.md)，
本文件负责「怎么做」，所有命令都在写作时实跑过（版本 `0.1.7-rc1`，Python 3.12.10，Windows）。

文件放哪见 [DIRECTORY.md](../DIRECTORY.md)，配置键含义见
[docs/CONFIG_REFERENCE.md](CONFIG_REFERENCE.md)，异常与退出码见
[docs/TROUBLESHOOTING.md](TROUBLESHOOTING.md)。

> 文中出现的 `wannier90.win` / `wannier90_hr.dat` / `wannier90.chk` / `wannier90.eig` /
> `wannier90.spn` / `wannier90_wsvec.dat` / `wannier90_centres.xyz` 是**材料输入数据文件名**，
> 由配置的 `root` + `files` 指向，不在仓库里（仓库内只有 `benchmarks_data/Pt/` 与
> `thirdparty/MoS2-1Tp/` 的样本）。文中另一处例外是 §5 的
> `floquet_soc/observables/example_observable.py`，那是**演示骨架，仓内并不存在该文件**。

---

## 1. 架构总览

### 1.1 一次计算的数据流

```
configs/<material>.json
  │  core/model_factory.load_config(path)
  │    · utf-8-sig 读入（兼容 Windows BOM）
  │    · root / files / spin 路径做 ${VAR}、~ 展开；相对路径相对「配置文件目录」
  │    · 交给 core/config_schema.ConfigSchema 校验（未知键、枚举、数值范围）
  ▼
cfg: dict（原键名，所有下游只读 cfg.get(...)）
  │  core/model_factory.build_model(cfg)
  │    · kind="wannier90": win+hr → chk+hr → chk+eig（顺序固定，见 model_factory.py:86-103）
  │    · kind="analytic": benchmarks.rashba / rashba_dresselhaus 的模型类
  ▼
model: WannierModel 或解析模型
  │    统一接口：model.nw, model.Hk(k), model.static_bands(kpts),
  │              model.lattice, model.a_ref, model.win（Wannier 才有）
  │  core/spin_operator.load_spin_for_model(cfg, model)
  │    · 返回 {ops | spin_at_k, spin_operator, basis, metadata, checks}
  │    · 缺变换文件 → MissingTransformError(missing_files=[...])
  │  core/cache.load_model_spin_cached(cfg) —— 带 schema 版本的磁盘缓存，返回 (model, spin)
  ▼
drives/peierls.Drive.from_config(...) 或 observables/floquet_points.make_drive(hw, gamma, pol, a_ref)
  ▼
solvers:   evolution.floquet_modes / sambe.sambe_matrix / effective.*（可选交叉验证）
observables: floquet_spin / spectral / soc_splitting / soc_scan / pst / rashba_fit / floquet_points
workflows: scan / converge / parallel（按 k 点切子进程）
  ▼
cli.py 的 cmd_<subcommand>(args)  →  <outdir>/*.npz + *.png + *.json (+ report.md)
```

### 1.2 包与入口文件

| 包 / 文件 | 入口 | 一句话职责 |
|---|---|---|
| `floquet.py` | `main()` | 源码树 CLI 入口（等价于 `python -m floquet_soc`；装好后是 `floquet-soc`） |
| `floquet_soc/__main__.py` | `from .cli import main` | `python -m floquet_soc` |
| `floquet_soc/cli.py` | `build_parser()` / `cmd_*` / `main()` | 全部子命令、输出目录约定、状态打印（**单一写者：维护者**） |
| `floquet_soc/cli_plotting.py` | `plot_bands` … `plot_converge` | CLI 专用绘图适配，被 `cli.py` 调用 |
| `floquet_soc/plot_style.py` | `STYLE` / `FONTS` / `save_figure` | 统一字号、配色、出图尺寸（全仓唯一图样式来源） |
| `core/model_factory.py` | `load_config` / `build_model` / `validate_cfg` | 配置 → 模型；`validate_cfg` 是 `ConfigSchema` 的薄封装 |
| `core/config_schema.py` | `ConfigSchema` / `_KNOWN_TOP_LEVEL_KEYS` / `_KNOWN_SUBKEYS` | 配置 schema 与键 allowlist 的单一来源 |
| `core/wannier.py` | `WannierModel` / `read_win` / `read_hr` / `read_wsvec` / `ws_supercell` | Wannier90 I/O、`H(k)`、厄米性断言、WS 超胞 |
| `core/chk.py` | `read_chk` / `read_eig` / `hamiltonian_consistency` | `.chk` 解析（U/v 矩阵、Wannier 中心）、一致性检查 |
| `core/spin_operator.py` | `read_wannier_spn` / `resolve_transform_files` / `load_spin_for_model` / `validate_spin_matrices` | `.spn` 解码（VASP binary / formatted）、变换文件解析（config → seedname → 旧 `wannier90.*` 名）、自旋质量指标 |
| `core/u_mat.py` | `read_u_mat` / `build_v_matrix_from_u` / `infer_window` / `u_mat_checks` / `UMatError` | `seedname_u.mat` / `u_dis.mat` 读取与 `v(k)` 组装（无 chk 时的第二条旋转路径） |
| `core/spin_wannier.py` | `build_wannier_spin_operator` / `WannierSpinOperator` | `S_W = v† S_band v` 旋转 + 实空间插值（`op.at(k)`） |
| `core/cache.py` | `load_model_spin_cached` | model+spin 缓存（键含 schema 版本、文件哈希、`spin.source`、wsvec 开关） |
| `core/provenance.py` | `collect` / `write` | 版本、config sha256、输入 sha256、数值设置 |
| `core/validation.py` | `ValidationReport` / `Check` / `PASS…SKIP` | PASS/FAIL/WARN/BLOCKED/SKIP 报告与 md/json 落盘 |
| `core/symmetry.py` | `find_kpairs` | 时间反演 k 配对 |
| `drives/peierls.py` | `Drive` / `peierls_Hk` / `peierls_hr_components` | A(t)、Peierls 替换、贝塞尔展开与截断守卫 |
| `solvers/evolution.py` | `floquet_modes` | U(T) 传播（中点指数化 + Schur）、准能量、光子权重、micromotion |
| `solvers/sambe.py` | `sambe_matrix` / `sambe_modes` / `sambe_vs_evolution` | Sambe 扩展 Hamiltonian 交叉验证 |
| `solvers/effective.py` | `effective_hamiltonian` / `effective_bands` | 高频 van Vleck 展开（高频条件不满足抛 `HighFrequencyNotValid`） |
| `solvers/continuity.py` | `match_modes` / `track_states` / `unfold_quasienergies` / `select_window_states` | 态身份匹配、准能量解折叠 |
| `observables/floquet_spin.py` | `floquet_spin_observables` | 周期平均自旋 `S_bar`、`S_t0`、光子分辨自旋权重 |
| `observables/floquet_points.py` | `resolve_points` / `target_bands` / `run_points` / `make_drive` | 指定 k 点的带分辨 Floquet 自旋（含匈牙利匹配） |
| `observables/floquet_bands.py` | `compute_path` / `save_and_plot` | 静态带 vs 准能量/谱函数路径图 |
| `observables/spectral.py` | `spectral_function` | 谱函数 A(k,E)（按光子权重求和） |
| `observables/soc_splitting.py` | `adjacent_splitting` / `gap_edge_pairs` / `edge_pair_splitting` / `soc_off_difference` | SOC 相关分裂与「允许相减」的守卫 |
| `observables/soc_scan.py` | `run_scan` / `save` | α_R / Δ_spin / PST 随 γ 的扫描 |
| `observables/soc_decomposition.py` | `basis_guard` / `soc_matrix` / `lambda_scan` / `spin_projected_split` / `decompose` | SOC on/off 分解 `H(λ)=H_off+λH_SOC`（状态词表 OK/WARN/NEEDS_INPUT/…，不用 PASS） |
| `observables/pst.py` | `pst_collinearity` / `analyse_texture` / `gauge_invariance_test` | 持久自旋纹理共线性/主轴/规范依赖检验 |
| `observables/kramers.py` | `kramers_delta` / `inter_doublet_gaps` / `kramers_summary` | PT 体系 Kramers 残差与双带间距 |
| `observables/rashba_fit.py` | `fit_gap_edge_pair` | 带边对的线性 Rashba 拟合（LINEAR/FALLBACK/NOT_LINEAR） |
| `observables/spin_texture.py` | `spin_texture` / `spin_texture_path` / `spin_texture_wannier_batch` | 静态自旋期望值 |
| `observables/spin_texture_map.py` | `resolve_band` / `full_kpts` / `window_kpts` / `compute_map` / `plot_map` | 通用 2D 自旋纹理图 |
| `observables/spin_plot.py` | `plane_kpts` / `bz_polygon_plane` / `plot_spin_texture_2d` | k 平面与 BZ 裁剪绘图底层 |
| `workflows/scan.py` | `run_scan` / `run_scan_tracked` / `rows_to_arrays` | ħω/γ 扫描 |
| `workflows/converge.py` | `run_convergence` | `n_step` / `m_sp` 收敛与光子权重亏空 |
| `workflows/parallel.py` | `run_chunks` / `_worker` | 按 k 点切子进程（走隐藏子命令 `_kchunk`） |
| `benchmarks/__init__.py` | `BENCHMARKS` / `run_all` | benchmark 注册表 |
| `benchmarks/{rashba,rashba_dresselhaus,floquet_rashba,magnetic_soc,spin_degenerate,kane_mele,mat_c_spin,pt}.py` | 每个模块的 `run(outdir=None)` | 解析/真实材料 benchmark，全部注册在 `BENCHMARKS` |
| `validation/dft_spin.py` | `read_spin_texture_dat` / `compare` / `save_and_plot` | DFT 自旋纹理与模型对照 |
| `validation/protocol.py` | `TOLERANCES` / `classify` / `ValidationProtocol` / `cross_validate` / `assert_token_consistency` | 容差登记 + 三态判定 + token 一致性自检 |
| `validation/report.py` | `render_markdown` / `write_report` / `JSON_SCHEMA` | `report.md` / `report.json` 渲染 |

> 本表只给职责。`validation/protocol.py`、`validation/report.py`、
> `observables/soc_decomposition.py`、`benchmarks/kane_mele.py`、`core/config_schema.py`、
> `core/u_mat.py`、`tools/debt_monitor.py`、`tools/fetch_wannier_data.py` 是并行开发中
> 刚落地的模块，**函数签名以文件内实现为准**，本指南不复制签名。

---

## 2. 快速上手

### 2.1 安装

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"        # 与 .github/workflows/ci.yml 的安装步骤一致
python -c "import floquet_soc, numpy, scipy, matplotlib; print(floquet_soc.__version__)"
```

- 运行时依赖：`numpy>=1.24`、`scipy>=1.10`、`matplotlib>=3.6`（`pyproject.toml`）。
- `dev` extra：`pytest>=7`、`ruff>=0.1`。
- Python 要求 `>=3.10`；本机实测 3.12.10。

### 2.2 跑测试

```bash
python -m pytest -q                              # 推荐；读取 pyproject.toml 的 testpaths/addopts
python -m unittest discover -s tests -v          # 发布存档用的命令
```

- 单个文件：`python -m pytest tests/test_ws_grid.py -q`。
- **沙箱/无命名管道环境**：`ProcessPoolExecutor` 不可用，先设 `FLOQUET_SOC_JOBS=1`
  强制串行（`cli.py:461` 的 `_jobs_for` 读该变量，只影响并行度，不改数值）。
  发布存档同样是在该设置下跑的（`docs/release/RELEASE_TEST_RESULTS_v0.1.7-rc1.txt`：
  97 项 / 548.9 s / 4 skipped）。
- 数据依赖的测试会自己 skip（缺 MoSSe / MAT_C / Pt 数据时），不算失败。
- 测试产物落点：多数写系统临时目录；少数 stage 测试写仓内 `outputs/_tests*`
  （明细见 CODING_STANDARDS §5.7）。

### 2.3 跑 CLI

```bash
python floquet.py --version
python floquet.py status

# 输入验证（MAT_C：26 PASS / 2 WARN；Pt：24 PASS / 4 WARN，见 docs/STATUS_REGISTRY.md §1）
python floquet.py validate --config configs/pt.json --outdir outputs/Pt
python floquet.py validate --config configs/mat_c.json

# 一次 benchmark
python floquet.py benchmark --which floquet_rashba --outdir outputs/bench

# 能带 / Floquet 谱
python floquet.py bands         --config configs/mat_c.json
python floquet.py floquet_bands --config configs/mat_c.json --nk-seg 20

# 子命令清单与单个子命令的参数（权威）
python -c "import floquet_soc.cli as c; print(sorted(c.build_parser()._subparsers._group_actions[0].choices))"
python floquet.py floquet_points --help
```

输出目录：`--outdir` 缺省时是 `$FLOQUET_SOC_OUT`（再缺省为当前目录下 `./outputs`）拼
`<name>/<static|floquet|dressed>`（`cli.py:70`）；输入文件驱动的 `run` 写
`outputs/<材料>/<calc>/` 且每个文件夹自含输入副本 + `config.json` + `run.json`。
散落产物用 `tools/reorganize_outputs.py --apply` 整理进同一棵树。模型缓存目录是
`$FLOQUET_SOC_CACHE`（缺省系统临时目录，`core/cache.py:41`），可随时删，删掉只是重算。

---

## 3. 新增材料

先读 [docs/NEW_MATERIAL_GUIDE.md](NEW_MATERIAL_GUIDE.md)。那份文档是**硬 gate**，本节只把它
翻译成操作步骤，冲突时以 guide 为准。

### 3.1 配置：从最接近的现有文件复制

`configs/` 现有：`pt.json`（PT 金属、`chk+eig` 后端）、`mat_c.json`（2D 非中心、`win+hr`）、
`mosse.json`（Janus + wsvec）、`mos2_1tp.json`（第三方）、`rashba.json` /
`rashba_dresselhaus.json`（解析模型）。

顶层键必须落在 `core/config_schema.py` 的 allowlist 里（`model_factory.py:15-19` re-export
`_KNOWN_TOP_LEVEL_KEYS`），否则 `load_config` 直接 `ValueError`。最小骨架：

```json
{
  "name": "MyMaterial",
  "kind": "wannier90",
  "root": "${FLOQUET_SOC_DATA}/MyMaterial",
  "files": {
    "win": "wannier90.win",
    "hr": "wannier90_hr.dat",
    "chk": "wannier90.chk",
    "eig": "wannier90.eig",
    "spn": "wannier90.spn",
    "centres": "wannier90_centres.xyz",
    "wsvec": "wannier90_wsvec.dat"
  },
  "spin": {"source": "spn", "file": "wannier90.spn",
           "chk": "wannier90.chk", "eig": "wannier90.eig"},
  "num_electrons": 112,
  "system": {"type": "noncentrosymmetric_soc", "inversion": false, "time_reversal": true},
  "numerics": {"n_step": 150, "m_sp": 16, "pmax": 3},
  "drive": {"polarization": "circular", "sign": -1, "hw": 0.4, "gamma": 0.1},
  "kpath": [["Γ", [0.0, 0.0, 0.0]], ["K", [0.3333, 0.3333, 0.0]]],
  "kplane": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
  "jobs": 4
}
```

字段语义（细节与取值范围见 `docs/CONFIG_REFERENCE.md`）：

| 块 | 作用 | 常见坑 |
|---|---|---|
| `root` | 输入文件基目录 | 相对「配置文件所在目录」；复制配置后最容易错（症状见 TROUBLESHOOTING） |
| `files` | win/hr/chk/eig/spn/centres/wsvec/wout/amn/mmn/bands_ref… | `wsvec_use_ws_distance` 是开关（bool），不是路径 |
| `spin` | 自旋算符来源 | `source="spn"` 时必须给 `file`，并且能定位到变换文件（`chk+eig` 或 `u_mat+eig`，见 §8.4）；`source="pauli"` 只允许 `nw=2` |
| `numerics` | `n_step` / `m_sp` / `pmax` | CLI `--n-step`/`--m-sp` 优先于配置；`pmax` 控制贝塞尔截断 |
| `system` | `type` 决定 `soc`/`pst` 走哪条分支 | `pt_nonmagnetic` 会走 NOT_APPLICABLE 分支（§8.5） |
| `kpath` / `kplane` | 带图路径 / k 平面基矢 | `kplane` 是两行基矢（`[[1,0,0],[0,1,0]]`），不是字符串 |

### 3.2 输入数据的三条 MINIMAL 路径

`build_model` 的选择是**固定顺序**（`core/model_factory.py:86-103`）：

| 可用文件 | 走哪条 | 后果 |
|---|---|---|
| `win` + `hr` | `WannierModel.from_files` | **最优先**，官方 hr 插值；有 `wsvec` 时按 `use_ws_distance` 展开 |
| `chk` + `hr` | `WannierModel.from_chk` | 无 win 时从 checkpoint 重建元数据 |
| `chk` + `eig` | `WannierModel.from_chk_eig` | 无 hr.dat：网格上精确，网格间是 Fourier 插值（Pt 走这条） |

三者都不满足就抛
`WannierInputError("Wannier model needs one of: win+hr, chk+hr, or chk+eig (win/hr missing)")`。
所以「最小可跑」是 `chk+eig`；「最小可信」是 `win+hr`。

**自旋算符是另一套输入要求**（与建 H 无关）：`.spn` 若不在 Wannier 基
（`num_bands != num_wann`），必须有 `.chk + .eig` 或 `_u.mat [+ _u_dis.mat] + .eig`
才能把 `S` 旋转到 Wannier 基；解析顺序与两条路径见 §8.4。

### 3.3 验收 gate

1. `python floquet.py validate --config configs/<name>.json` → **0 FAIL**；
   WARN 行必须逐条读，并登记进 `docs/STATUS_REGISTRY.md`。
2. 网格回代 `checkpoint_hamiltonian_consistency < 1e-3 eV`（`tests/test_spin_wannier.py:52-56`
   的做法）。
3. 离网格厄米性 `< 1e-10 eV`（WS 后端）；shifted-mesh 的 alias 回退只会给
   `NOT_VALIDATED`，见 §8.1。
4. 有参考带时给显式容差，不要用「最近参考」指标掩盖离群点。
5. 材料有 `system.type` 后，`soc` / `pst` 的分支与结论口径要写进材料 README。

---

## 4. 新增 benchmark

### 4.1 契约

1. 新建 `floquet_soc/benchmarks/<name>.py`，实现 `run(outdir=None) -> dict`。
2. 返回 dict **必须**含 `"report"`（`core.validation.ValidationReport` 实例），
   **可选** `"figure"`（图片路径）；其余键（`model` / `pst` / `errors` …）自由，
   `cmd_benchmark` 只读这两个（`cli.py:1625-1632`）。
3. 在 `floquet_soc/benchmarks/__init__.py` 的 `BENCHMARKS` 字典里登记
   `"<name>": <module>.run`——不登记就等于不存在（`--which <name>` 会打印可选名字并返回 1）。
4. 用 `rep.add(name, status, detail, value=None, tol=None)` 加检查；`status` 只能是
   `PASS/FAIL/WARN/BLOCKED/SKIP`（`core/validation.py:20-22` 会拒绝其它字符串）。
5. `cmd_benchmark` 负责 `rep.print()` + `rep.save(os.path.join(outdir, name), "report")`，
   生成 `report.md` / `report.json`；你用 `outdir` 只画图，别自己再存一份报告。

### 4.2 「checks 三元组」两种形态，别混

| 形态 | 出处 | 谁消费 |
|---|---|---|
| `rep.add(name, status, detail)` | `core/validation.py:30-32`；`ValidationReport.extend` 也接受 `(name, status, detail)` 元组 | benchmark / validate 报告 |
| `(name, passed: bool, detail: str)` 三元组 | `core/spin_wannier.py::WannierSpinOperator.checks()`；`core/spin_operator.load_spin_for_model` 返回的 `checks` | `cli.cmd_validate` 把它翻成 PASS/FAIL，质量项翻成 WARN（`cli.py:172-176`） |

质量类检查（求和规则、Pauli 界……）即使 `passed=False` 也只降级成 WARN，因为那是数据质量
而不是代码错误——这条约定写在 `cli.py:167-176`，新 benchmark 要遵守同一口径。

### 4.3 验收口径

- 解析模型 benchmark 必须对着**解析恒等式**断言（例：`benchmarks/rashba.py:64-106` 的
  `ΔE=2αk`、spin-momentum locking、PST 特征值 `(0.5,0.5,0)`、厄米性），容差写进 detail。
- 真实材料 benchmark 的每个结论要么有独立参照（DFT 带/自旋表、上游文献值），要么显式记
  WARN + 解决条件（`benchmarks/pt.py` 的 `pt_quantitative_status` 是范例）。
- 出口码：`failures>0 → 1`，否则 `0`（`cli.py:1633-1634`）。

---

## 5. 新增 observable

### 5.1 放哪、返回什么

- 文件：`floquet_soc/observables/<name>.py`；只依赖 `numpy`、`..solvers`、`..drives`、
  `..core`（只读 model/config）、同包模块（依赖方向见 CODING_STANDARDS §2）。
- 返回**可 JSON 序列化**的 dict（list/float/int/str，禁止 ndarray 直接塞进去给 `json.dump`）；
  需要存数组就在 `save_and_plot` 里转 list 或写 npz。
- 纯计算与落盘分离：`compute_*(...)` 返回 dict，`save_and_plot(res, outdir)` 负责写文件。
  `cmd_benchmark` / `save` 之类的 CLI 侧再统一打印。
- 模块 docstring 按 CODING_STANDARDS §3.1 的四段式写（定义/约定/适用条件/已知限制）。

### 5.2 接线三步（**改 `cli.py` 的人是维护者，不是提功能的人**）

1. `build_parser()` 里加子命令 + `set_defaults(func=cmd_<name>)`；
2. 写 `cmd_<name>(args)`，返回 `0` / `1` / `2`（2 = BLOCKED）；
3. `main()` **不用改**：它就是 `args.func(args)`（`cli.py:1931-1933`）。

最小骨架（**示例，不是仓内现有文件**；参数名对应真实签名，见 §7）：

```python
# floquet_soc/observables/example_observable.py
"""<一句话定义>。

约定 / 适用条件 / 已知限制：按 CODING_STANDARDS §3.1 写清。
"""
from __future__ import annotations

import json
import os

import numpy as np


def compute_spin_projection(model, spin_at_k, kpts, band=0):
    """|S(k)| 沿一条 k 路径的投影; returns a JSON-serialisable dict."""
    rows = []
    for k in np.atleast_2d(np.asarray(kpts, float)):
        eig, vec = np.linalg.eigh(model.Hk(k))
        S = np.asarray(spin_at_k(k))                  # (3,nw,nw)
        u = vec[:, band]
        s = np.real([u.conj() @ S[c] @ u for c in range(3)])
        rows.append(dict(k=k.tolist(), energy=float(eig[band]),
                         spin=s.tolist(), norm=float(np.linalg.norm(s))))
    return dict(band=int(band), n_points=len(rows), rows=rows)


def save(res, outdir, stem="example"):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, stem + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    return path
```

```python
# ① cli.py::build_parser() —— 与其它子命令并列
ex = sub.add_parser("example", help="<一行说明>")
ex.add_argument("--config", required=True)
ex.add_argument("--band", type=int, default=0)
ex.add_argument("--outdir", default=None)
ex.set_defaults(func=cmd_example)

# ② cli.py —— 在 "# ---- <section> ----" 分隔线下写处理函数
def cmd_example(args):
    cfg = load_config(args.config)
    try:
        model, spin = load_model_spin_cached(cfg)
    except MissingTransformError as exc:            # 与其它命令一致：BLOCKED + 退出码 2
        print("BLOCKED: spin operators are not available.")
        print(str(exc))
        print("missing files:", ", ".join(exc.missing_files))
        return 2
    spin_at = spin.get("spin_at_k")
    if spin_at is None:
        print("BLOCKED: no spin operator available.")
        return 2
    kpts = np.array([[0.0, 0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0, 0.0]])
    res = compute_spin_projection(model, spin_at, kpts, band=args.band)
    outdir = args.outdir or os.path.join(
        DEFAULT_OUT, cfg.get("name", "material"), "static")
    print(f"example: band {args.band}, {res['n_points']} k-points")
    print("  ->", save(res, outdir))
    return 0

# ③ main() 不动：args.func(args) 自动分发
```

同时要做的：`python floquet.py status` 的 `STATUS` 表（`cli.py:1648`）加一行、
测试放 `tests/test_<topic>.py`、`DIRECTORY.md` 的模块表同步。

---

## 6. 新增验证 check

### 6.1 现有位置

- `floquet_soc/validation/dft_spin.py`：DFT 自旋纹理与模型的对照
  （`read_spin_texture_dat` / `compare` / `save_and_plot`），由 `dft-spin-check` 子命令驱动。
- `floquet_soc/validation/protocol.py`：容差登记表 `TOLERANCES`、单点判定 `classify`、
  聚合对象 `ValidationProtocol`、跨材料标准化 `cross_validate`、
  token 一致性自检 `assert_token_consistency`。
- `floquet_soc/validation/report.py`：`report.md` / `report.json` 渲染（`render_markdown`、
  `write_report`，JSON schema 名 `floquet_soc.validation.report/1`）。
- `floquet_soc/validation/__init__.py`：两层入口；`dft_spin` 因带绘图栈而**惰性导出**。

> `protocol.py` / `report.py` 是并行落地的新模块。**职责与文件路径如上；具体函数签名一律
> 以文件内实现为准**，本指南不复制签名，也不承诺它们已经接进 CLI 或 `BENCHMARKS`。

### 6.2 新增一个容忍度/检查的流程

1. 在 `validation/protocol.py` 的 `TOLERANCES` 里登记：错误名、数值、方向
   （`<=` / `>=` / `abs<=` / `abs>=`）、类别（`物理` / `数值` / `数据-环境` / `接口约定`）、
   出处（哪份文档/哪个数字）。容差不带出处等于没有容差。
2. 检查逻辑用 `classify(value, tol, direction=...)` 出 PASS/WARN/FAIL，
   不要在 benchmark 里另写一个 `if`。
3. 缺输入走 `ValidationProtocol` 的 `NEEDS_INPUT` 降级，不要抛异常打断整轮。
4. 报告用 `validation.report.write_report(...)` 输出；它会在渲染前调用
   `assert_token_consistency`，把「WARN 被算成 PASS」变成 `AssertionError`。
5. 测试放 `tests/test_validation_protocol.py` 同目录风格（现有该文件即参照）。

---

## 7. API 使用示例（实跑通过）

以下脚本在写作时对本机 `configs/mat_c.json`（156 Wannier，`win+hr+chk+eig+spn`）跑通，
输出已核对（`nw=156`、`spin_at(k).shape=(3,156,156)`、`S_bar.shape=(156,3)`、
`Hk` 非厄米量 `7.1e-15`）：

```python
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath("."))          # 源码树根；装包后不需要
from floquet_soc.core.cache import load_model_spin_cached
from floquet_soc.core.model_factory import build_model, load_config
from floquet_soc.observables.floquet_points import make_drive, resolve_points, run_points
from floquet_soc.observables.floquet_spin import floquet_spin_observables

cfg = load_config("configs/mat_c.json")            # -> dict（路径已解析）
model = build_model(cfg)                          # -> WannierModel
print("nw =", model.nw, "| a_ref =", model.a_ref)

_, spin = load_model_spin_cached(cfg)             # -> (model, spin bundle)，带磁盘缓存
spin_at = spin["spin_at_k"]                       # k -> (3, nw, nw) 的 S(k)
k = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])

drive = make_drive(hw=0.4, gamma=0.1, pol="circ+", a_ref=model.a_ref)
obs = floquet_spin_observables(model, drive, k, spin_at(k), n_step=20, m_sp=4)
print(sorted(obs))                                # eps, Ebar, S_bar, S_t0, spin_weights, ...
print(obs["S_bar"].shape)                         # (156, 3)

points = resolve_points(cfg, "Γ,X")               # [("Γ", array), ("X", array)]
res = run_points(model, spin_at, cfg, points, hw=0.4,
                 gammas=[0.0, 0.05], pols=["circ+"], n_step=20, m_sp=4)
print(res["band_names"], res["bands"])            # 带边四带的名字与索引
case = res["points"]["Γ"]["cases"]["g0.05_circ+"]
print(case["targets"]["VBM"]["w_main"])           # 主光子权重
```

关键签名（写作时核实）：

| 调用 | 签名 |
|---|---|
| `load_config` | `load_config(path: str) -> dict`（`core/model_factory.py:38`） |
| `build_model` | `build_model(cfg)`（`core/model_factory.py:73`） |
| `load_model_spin_cached` | `load_model_spin_cached(cfg) -> (model, spin)`（`core/cache.py:123`） |
| `spin["spin_at_k"]` | `k -> ndarray (3, nw, nw)`（`core/spin_wannier.py::WannierSpinOperator.at`） |
| `make_drive` | `make_drive(hw, gamma, pol, a_ref)`（`observables/floquet_points.py:86`） |
| `floquet_spin_observables` | `(model, drive, k, spin_ops, n_step=150, m_sp=16, pmax=None)`（`observables/floquet_spin.py:33`） |
| `run_points` | `(model, spin_at_k, cfg, points, hw, gammas, pols, n_step=150, m_sp=16, subspace=False, subspace_tol=5e-3)`（`observables/floquet_points.py:119`） |
| `resolve_points` | `resolve_points(cfg, spec=None)`（`:46`；`spec` 支持 `"K,Kp,Gamma"` 或分号分隔的三元组） |

注意 `floquet_spin_observables` 的第 4 个参数是**该 k 点的算符**（`spin_at(k)`），
而 `run_points` 的 `spin_at_k` 是**可调用对象**（内部自己按 k 取）。混用会得到形状错误。

---

## 8. 调试与常见坑

### 8.1 shifted-mesh：网格值精确，离网格 `NOT_VALIDATED`

有位移 k 网格又只有 `chk+eig`（`WannierModel.from_chk_eig` 后端）时走 alias 回退：
网格点上精确，离网格的自旋算符物理未验证。
证据是 `validate` 报告里 `spin_wannier_hermiticity_offgrid` 的 detail 前缀
（`core/spin_wannier.py:226` 写入 `NOT_VALIDATED: shifted-mesh alias fallback ...`）。
`docs/STATUS_REGISTRY.md` 的 N-01 / NV-01 记录了具体数字与解决条件。
**处置**：换无位移网格（WS/ndegen 后端）、补官方 `hr.dat`，或对该材料单独做离网格实测；
在此之前，离网格自旋量不得用于定量结论。

### 8.2 光子窗 `m_sp` 收敛：判据是 `D_i < 1e-3`，不是「m_sp=16 就行」

```bash
python floquet.py converge --config configs/pt.json
```

输出里看 `w_def(max/med/n>1e-3)` 与 `accepted_m_sp`：某个态的权重亏空
`D_i = |1 - Σ_m w| > 1e-3` 就是 `UNCONVERGED`，该态不得用于光子分辨谱/自旋谱/PST 类求和。
Pt 的实测是 `m_sp=16` 有 2 个态 `D_i≈1.0`，`m_sp=32` 收敛（`docs/STATUS_REGISTRY.md` U-01）。
另注意 `spectrum` / `floquet_bands` 会按画图窗口**自动抬高** `m_sp`，日志里出现
`m_sp raised ...` 是正常的（`cli.py:567-586`、`898-904`），别把它当 bug。

### 8.3 `use_ws_distance` / `wsvec`：错一步，离网格量全错

- 有 `wannier90_wsvec.dat` 时把 `files.wsvec` 指过去；语义开关是
  `files.wsvec_use_ws_distance`（bool）。
- 症状：离网格 `H(k)`/自旋非厄米、`validate` 里 `wsvec=` 显示 `no`。
- 量级参考：MoSSe 修正前后 off-grid Rashba α 从 64.8 变到 44.3 meV·Å
  （`floquet_soc/version.py` 的 `__release__` 记录）。
- `validate` 的 `Hk_hermiticity` detail 会带 `wsvec=applied|no`，先看这一项（`cli.py:230-234`）。

### 8.4 自旋旋转：`.chk` 优先，`.u.mat` 是第二条路

`S_W(k)=v†S_band(k)v` 需要 `v(k)`。当前有两条路径，按顺序尝试
（`core/spin_operator.py:400-439`）：

1. **`.chk` + `.eig`**（首选）：`core/spin_wannier.build_wannier_spin_operator`；
2. **`_u.mat` [+ `_u_dis.mat`] + `.eig`**（没有 checkpoint 时）：`core/u_mat.py` 读 U 矩阵、
   组装 `v(k)`，再用 `max|H_W - H_model| < H_TOLERANCE_EV` 反查 k 序 / Bloch 规范 / 窗口
   （`dis_win_min/max` 从 `.win` 推断，不猜）。

文件定位顺序（`resolve_transform_files`，`core/spin_operator.py:269-331`）：
`spin.chk/eig/u_mat/u_dis_mat` 显式配置 → spn 同名 seedname（`MAT_C.spn` → `MAT_C.chk`、
`MAT_C_u.mat`）→ spn 目录下的旧 `wannier90.*` 名。`metadata["transform_resolution"]`
记录了每个槽位最终命中的来源级别（`config` / `seedname` / `wannier90`）。

两条路都不通时抛 `MissingTransformError`，消息里给出可行路径、解析顺序与实际缺失文件
（`:445-457`）；只找到 U 矩阵而缺 `.eig` 时还会追加一句说明（`:453-456`）。CLI 把它翻成
`BLOCKED: …` + `missing files: …` 并返回 2（`_load_spin_or_exit`），不会静默给近似值。

**注意**：仓库里没有真实的 `seedname_u.mat` 样本（MAT_C / MoSSe / Pt 都只有 `.chk`），
`core/u_mat.py` 的格式探测靠「隐含元素数 == 实际数值个数」自证。新材料第一次跑通 u.mat
路径后，把 `u_mat_checks` 与 `h_consistency_ev` 的数值记进材料 README。

### 8.5 Kramers 简并体系：PST / SOC split 不适用，别硬算

`system.type = "pt_nonmagnetic"` 时：

- `soc` 走 NOT_APPLICABLE 分支，只报 `delta_PT` 与双带间距，npz 里写 `note`（`cli.py:1046-1075`）；
- `pst` 走 `_pst_not_applicable`（`cli.py:1284-1322`），用真实 DFT 网格做规范检验，
  证明单带 PST 是 gauge-dependent。

结论口径：PT 非磁体系没有可定义的 SOC 自旋分裂/单带 PST；不要拿插值残差当「SOC 分裂」。

### 8.6 大体系内存：先算一算 `nw × m_sp`

- `evolution.floquet_modes(..., want_wspec=True)` 会保留 `Ut_hist`，形状
  `(n_step, nw, nw)` complex（`solvers/evolution.py:116`）。MAT_C `nw=156`、`n_step=150`：
  `150 × 156² × 16 B ≈ 58 MB`，只是这一项。
- `sambe.sambe_matrix` 建稠密矩阵，维数 `dim = nw × (2·n_harm+1)`（`solvers/sambe.py:44-45`）：
  `nw=156, n_harm=3 → 1092² ≈ 19 MB`；`n_harm=8 → 2652² ≈ 113 MB`。
- 实践：先用小 `--m-sp`/`--n-step` 试通路，再用 `--jobs N` 按 k 点并行
  （并行层走隐藏子命令 `_kchunk`）；单点内存峰值优先降 `m_sp` 和 `--jobs`，
  不要一次把 MAT_C 的 61×61 网格全塞进一个进程。

### 8.7 其它高频症状

| 症状 | 处方 |
|---|---|
| `Wannier model needs one of: win+hr, chk+hr, or chk+eig` | `root`/`files` 拼错（复制配置后最常见），先跑 `provenance` 看路径 |
| `unknown config key(s)` / `unknown key(s) in config['x']` | 键名拼错；allowlist 在 `core/config_schema.py`，同步 `docs/CONFIG_REFERENCE.md` |
| `validate` 返回 2 | 有 BLOCKED 行；看报告里的 `missing files`，补 chk/eig 或 spn |
| 并行 worker 失败但无堆栈 | `run_chunks` 会把子进程日志尾部拼进报错；先 `FLOQUET_SOC_JOBS=1` 复现 |
| 图字体回退 | 无 Arial 时回退 Liberation/DejaVu，只影响外观（`plot_style.py`） |
| 缓存导致「改了代码结果没变」 | 删 `$FLOQUET_SOC_CACHE`（缺省系统临时目录）再跑；缓存键含 schema 版本与文件哈希 |

---

## 9. 发布检查单（Checklist）

发版前逐项打勾；流程细节见 CODING_STANDARDS §8。

- [ ] `VERSION` / `floquet_soc/version.py::__version__` / `floquet_soc/__init__.py` 三处一致
      （`__init__.py` 只 `from .version import __version__`）。
      `python -c "import floquet_soc; print(floquet_soc.__version__)"` 与 `python floquet.py --version` 相同。
- [ ] 全量回归：`python -m pytest -q`（或 `python -m unittest discover -s tests -v`）
      0 failure / 0 error，skip 项有记录且原因明确。
- [ ] `validate` 与 `benchmark` 输出归档：`outputs/<material>/validate.{md,json}`、
      `outputs/benchmarks/<name>/report.{md,json}` 保留，产物随测试结果一并存档
      （`outputs/` 被 gitignore，归档请复制到 `docs/release/`）。
- [ ] `docs/STATUS_REGISTRY.md` 的非 PASS 项全部更新：来源、含义、类别、解决条件；
      被取代的旧结论显式标「已撤回/已取代」。
- [ ] `CHANGELOG.md` 顶部新增一节（用户可见变化 + 已知限制），
      并新增 `docs/release/RELEASE_NOTES_<version>.md` 与
      `docs/release/RELEASE_TEST_RESULTS_<version>.txt`。
- [ ] `docs/CONFIG_REFERENCE.md` 与 `core/config_schema.py` 的 allowlist 一致
      （新增/删除配置键时最容易漏）。
- [ ] `DIRECTORY.md` 的目录表反映新增文件。
- [ ] 打 annotated tag（`docs/STATUS_REGISTRY.md` 的冻结基线方式），tag 之后新开分支再改。

---

## 10. 扩展点索引表

「单一写者」= 改这类文件只由该角色动手，避免并行冲突。

| 文件 / 路径 | 你要改什么 | 单一写者 | 状态 |
|---|---|---|---|
| `floquet_soc/cli.py` | 新子命令、`cmd_*`、`build_parser`、`STATUS` 表 | **维护者**（其他人在 issue/PR 里给 patch，不直接改） | 现存 |
| `floquet_soc/cli_plotting.py` | 命令级绘图函数 | 维护者 | 现存 |
| `floquet_soc/core/config_schema.py` | 配置键 allowlist、枚举、数值范围 | 配置/schema 负责人 | 现存（新落地） |
| `floquet_soc/core/u_mat.py` | `.u.mat` / `.u_dis.mat` 读取与 `v(k)` 组装（无 chk 时的旋转路径） | 数值核心负责人 | 现存（新落地） |
| `floquet_soc/core/wannier.py`、`chk.py`、`spin_operator.py`、`spin_wannier.py` | 输入解析、`H(k)`、自旋旋转 | 数值核心负责人 | 现存 |
| `floquet_soc/core/cache.py`、`provenance.py` | 缓存键、溯源字段 | 工程负责人 | 现存 |
| `floquet_soc/drives/peierls.py` | A(t) 形式、贝塞尔展开 | 数值核心负责人 | 现存 |
| `floquet_soc/solvers/*.py` | 求解器与交叉验证 | 数值核心负责人 | 现存 |
| `floquet_soc/observables/<new>.py` | 新观测量（返回 JSON 可序列化 dict） | 提出功能的开发者 | 按需新增 |
| `floquet_soc/observables/soc_decomposition.py` | SOC on/off 分解 `H(λ)` | 观测/分解负责人 | 现存（新落地） |
| `floquet_soc/observables/soc_splitting.py` | 分裂定义、`soc_off_difference`（唯一「可相减」规则） | 观测负责人 | 现存 |
| `floquet_soc/benchmarks/<new>.py` + `benchmarks/__init__.py::BENCHMARKS` | 新 benchmark 与注册 | benchmark 负责人 | 按需新增 |
| `floquet_soc/benchmarks/kane_mele.py` | Kane-Mele（honeycomb 内禀 SOC）解析 benchmark | benchmark 负责人 | 现存（新落地，已注册） |
| `floquet_soc/validation/dft_spin.py` | DFT 自旋对照 | 验证负责人 | 现存 |
| `floquet_soc/validation/protocol.py` | 容差登记、`classify`、token 一致性 | 验证负责人 | 现存（新落地，签名以文件为准） |
| `floquet_soc/validation/report.py` | `report.md`/`report.json` 渲染 | 验证负责人 | 现存（新落地，签名以文件为准） |
| `floquet_soc/workflows/scan.py`、`converge.py`、`parallel.py` | 多 k / 多参数流程 | 工程负责人 | 现存 |
| `tests/test_<topic>.py` | 对应新功能的独立验证 | 功能作者 | 按需新增 |
| `tests/test_config_schema.py`、`tests/test_validation_protocol.py`、`tests/test_soc_decomposition.py`、`tests/test_kane_mele.py`、`tests/test_debt_monitor.py` | 对应新模块的测试 | 对应负责人 | 现存（新落地） |
| `configs/<name>.json` | 新材料配置 | 材料负责人 | 按需新增 |
| `docs/CONFIG_REFERENCE.md` | 配置键文档（与 schema 同步） | 配置负责人 | 现存 |
| `docs/STATUS_REGISTRY.md` | 非 PASS 状态登记 | 发布负责人 | 现存 |
| `docs/NEW_MATERIAL_GUIDE.md` | 新材料 gate | 发布负责人 | 现存 |
| `tools/debt_monitor.py` | P1/P2/P3 技术债扫描 | 工程负责人 | 现存（新落地） |
| `tools/fetch_wannier_data.py` | 上游 Wannier benchmark 数据获取/校验（`--dry-run` 为默认，`--verify-existing` 校验仓库内副本） | 工程负责人 | 现存（新落地） |
| `tests/test_u_mat.py` | `core/u_mat.py` 的格式探测与 `v(k)` 一致性测试 | 数值核心负责人 | 现存（27 项） |
| `tools/scan_grid_parallel.py` 等 | 出图/扫描脚本（不打包） | 作者自管；已知 `_plot_scan` 失效导入见 CODING_STANDARDS D-4 | 现存 |

新增模块落地后请同步：`DIRECTORY.md`（目录表）、本表（状态列）、
`python floquet.py status`（若它属可运行功能）、以及对应测试文件。
