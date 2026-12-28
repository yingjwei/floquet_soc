# 0.4.7 整改场景算例（Floquet-SOC 0.4.7）

两个使用小型石墨烯 Wannier 模型（`root = .`，含完整 `wannier90_hr.dat`）的可直接运行场景，分别对应 v0.4.5/v0.4.6 的两项整改验收，并在 0.4.7 中重跑复核。

## `field_scan_dedup/` — 物理驱动去重与多偏振分组

- 输入：`scan_hw = 20, 30`、`scan_kA = 0.02, 0.04`、`scan_polarization = linear, circular`、`scan_sign = -1, 1`（共 16 组参数组合）。
- 结果：**PASS**。按实际物理驱动去重后为 12 个唯一光场（线性 4 + 圆偏振 8）、12 个唯一 cache_key；线性偏振不再按 `sign` 重复生成任务。
- 输出图：`gap_map_linear.png`、`gap_map_circular_plus.png`、`gap_map_circular_minus.png`（无 `linear_plus/linear_minus` 重复图），另有 `gap_vs_field.png`、`gap_vs_field_linear.png`、`gap_vs_field_circular.png`。
- `gap_report.csv` 12 行；`output_files` 与磁盘一致；进度末行 `12/12 (100%) eta=0.0s`。

## `status_csv/` — CSV/JSON 精确诊断状态一致

- 输入：`do_exact = true`、`do_quasi = true`。
- 结果：**PASS**。`result.json` 中 `exact_status = EXECUTED`、`exact_kpoints = [[0.3333333333, -0.3333333333, 0.0]]`；`gap_report.csv` 与 `result.json` 的 `exact_status / exact_solver_status / validity_status` 完全一致。
- `exact_validation_scope` 写明 `"listed exact_kpoints only (local verification, not whole Brillouin-zone PASS)"`，局部 k 点不标全 BZ PASS。

## 运行

在任一场景目录内（已安装 `floquet-soc 0.4.7`）：

```bash
floquet-soc check floquet.in
floquet-soc run floquet.in --outdir results --overwrite
```
