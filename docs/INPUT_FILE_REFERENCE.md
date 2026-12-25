# 输入文件参考（INPUT_FILE_REFERENCE）

`floquet_soc` 支持 wannier90 风格的**关键字输入文件**：一个文件写全材料
Wannier 路径、驱动参数、计算类型和数值参数，然后一条命令执行：

```bash
python -m floquet_soc run floquet.in          # 默认读 ./floquet.in
python -m floquet_soc run configs/inputs/fe2te2o_template.in
```

语法与 `wannier90.win` 相同：`key = value` 每行一个，`#`/`!` 起始注释，
关键字不区分大小写，数字可带单位后缀（`ev`/`mev`/`ang`/`1/ang`，默认 eV/Å），
`phi_deg`/`theta_deg` 单位为度。带空格的路径用引号。

## 关键字表

### 计算

| 关键字 | 说明 |
|---|---|
| `calc` | 计算类型列表（空格或逗号分隔）：`validate` / `topology` / `edge` / `scan_topology` |

### 材料与 Wannier 文件

| 关键字 | 映射 | 说明 |
|---|---|---|
| `name` | `name` | 输出目录名 |
| `kind` | `kind` | `wannier90`（默认）或 `analytic` |
| `root` | `root` | 数据目录（相对输入文件所在目录） |
| `win` / `hr` / `chk` / `eig` / `spn` / `centres` / `wsvec` / `wout` | `files.*` | Wannier90 文件名（相对 `root`）；`spn` 自动接好自旋算符块 |
| `use_ws_distance` | `files.wsvec_use_ws_distance` | `.true.` / `.false.` |
| `num_electrons` / `num_wann` | 同名 | 占据数 / 轨道数（拓扑计算必须给 `num_electrons`） |
| `kpath` | `kpath` | `G 0 0 0 ; X 0.5 0 0 ; ...` 分号分隔 |

### 周期驱动（椭圆偏振光即论文 A(t)=[Ax cos ωt, Ay sin ωt]）

| 关键字 | 说明 |
|---|---|
| `polarization` | `linear` / `circular` / `elliptical` |
| `hw` | 光子能 ħω（eV） |
| `gamma` | 无量纲驱动强度 e·A₀·a_ref/ħ |
| `kA` | 论文的 kA = eA₀/ħ（1/Å），内部即 `drive.amplitude`，无需 a_ref |
| `theta_deg` | 偏振角 θ（度），自动换算 ellipticity = tan(θ)；给定即默认 `elliptical` |
| `ellipticity` / `phi` / `phi_deg` / `sign` / `e1` / `e2` / `a_ref` | 与 JSON 配置同名 |

### 数值

| 关键字 | 说明 |
|---|---|
| `n_step` / `m_sp` / `pmax` | 时间切片 / 光子谐波 / 贝塞尔截断（写入 `numerics.*`） |

### topology 块（`topo_*`）

| 关键字 | 默认 | 说明 |
|---|---|---|
| `topo_nk` | `101 101` | 2D BZ 网格 n1 n2（分式坐标） |
| `topo_solver` | 有驱动 `sambe`，无驱动 `static` | `static` / `effective`（van Vleck）/ `sambe`（全 Floquet） |
| `topo_n_harm` / `topo_pmax` | `3` | Floquet 谐波数 / 贝塞尔截断 |
| `topo_emin` / `topo_emax` / `topo_nE` | `-1.0` / `1.0` / `201` | AHC/SHC 曲线能量网格 |
| `topo_spin` | `.true.` | 自旋 Chern + SHC（需 spin 算符） |
| `topo_occupied` | `num_electrons` | 占据态数 |

### edge 块（`edge_*`）

| 关键字 | 默认 | 说明 |
|---|---|---|
| `edge_along` | `a2` | 周期方向 `a1`/`a2`（半无限方向为另一条） |
| `edge_nk` / `edge_nE` | `401` / `1001` | k₁ 与 E 网格 |
| `edge_emin` / `edge_emax` | `-1.0` / `1.0` | 能量窗 |
| `edge_delta` | `0.005` | 展宽（eV） |
| `edge_solver` / `edge_n_harm` / `edge_pmax` | 同 topology | 求解器（`sambe` 的纳米带含光子层，代价高） |

### scan_topology 块（`scan_*`，相图）

| 关键字 | 说明 |
|---|---|
| `scan_param` | 扫描轴：`hw` / `gamma` / `kA` / `theta_deg` |
| `scan_from` / `scan_to` / `scan_n` | 参数范围与点数 |
| `scan_nk` | Chern 数积分的 2D 网格 |
| `scan_solver` / `scan_n_harm` / `scan_pmax` / `scan_occupied` | 同 topology |

## 输出

```
<out>/<name>/<calc>/
  <输入文件副本>         例如 mos2_1tp_topology.in（与输入同名）
  config.json            解析后的完整配置快照
  run.json               calc/name/input 记录
  topology.npz / edge.npz / scan_topology.npz   数值
  topology.md / .json                            PASS/FAIL 报告
  berry.png / ahc.png / shc.png / edge_spectrum.png / chern_scan.png
```

每个子文件夹自包含：输入 + 输出 + 图，可独立复现/归档。默认输出根：
`$FLOQUET_SOC_OUT` 或 `./outputs`（`run --outdir` 可覆盖）。历史散落产物
（`runs/`、`batch_*` 等）用 `python tools/reorganize_outputs.py --apply`
整理进同一棵树（材料 → 性质子文件夹，绝不覆盖）。JSON 配置
（`configs/*.json`）与既有 CLI 子命令保持可用，输入文件是两者之上的
统一前端：解析后经同一 schema 校验，错误信息一致。
