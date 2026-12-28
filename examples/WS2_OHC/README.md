# 单层 WS2（WannierTools 官方 OHC 示例）

数据来源：WannierTools master/examples/OHC/WS2（22 旋量 WF，NumOccupied=14，E_F=-1.0165 eV；wannier90.win 由官方 wt.in 晶格/投影构造）

本目录收录完整中文逐参数注释 `floquet.in`、Wannier90 输入 `data/wannier90.win` 与
`data/wannier90_hr.dat`、单张静态/光场对比图 `results/bands_comparison.png` 以及精简
`reference.csv`（不重复存储中间产物）。

## 0.4.7 实测

- 静态路径最小直接带隙：`1.54977767 eV`；光场路径最小直接带隙：`1.54379888 eV`
- 参数：`hw = 20.0 eV`、`kA = 0.05 1/Ang`、`sign = 1`、`pmax = 3`、
  `m_sp = 8`、`n_step = 150`、`use_ws_distance = false`（显式）
- 高频近似与物理有效性：`truncation_status = FAIL`、`physics_status = NOT_VALIDATED`（不将代数/格式检查当作物理有效性 PASS）

## 说明

缺少 *_centres.xyz；Peierls 相位使用 Bravais R 向量近似，并在 check 中明确警告。

偏振手性统一定义：`A(t)=A0[e1 cos(ωt)+e2 cos(ωt+φ)]`，`φ=sign×π/2`；
传播 `+k̂`（右手基底 `e1×e2=k̂`），迎光沿 `-k̂` 观察，`sign=+1` 顺时针右旋、`sign=-1` 逆时针左旋。

本算例并非桌面 `Floquet_SOC_045_examples.zip` 中的原始算例（该压缩包未提供）；
此处数值为本机 0.4.7 独立运行结果，未声称通过外部 Linux v0.4.6 wheel 验收。
