# PbNV（Benchmark 6）输出文件

k 网格：K-spacing=0.01（单位 2π/Å，vaspkit 约定），`n_i=round(|b_i|/(0.01*2π))` → PbNV 19×17。
- 静态自旋纹理：19×17 = 323 k（`spin_static.npz/.png`）
- PST：19×17 = 323 k（`pst.npz/.png`）
- Floquet 自旋纹理：19×17 = 323 k（`spin_floquet.npz/.png`）

图风格：**所有图无顶部标题**；统一字号（轴/色轴标签 11、刻度 10、图例 9）；S_z 的 bwr `tricontourf` + 黑色面内箭头 + BZ 边界（对齐用户 `plot_spintexture.py`）。
并行：`--jobs 8`；模型解析缓存使静态/PST 复跑约 8 s。

| 文件 | 内容 |
|---|---|
| validate.md/.json | 26 PASS / 2 WARN / 0 FAIL；H_W-H_hr=9.7e-6 eV；gap=1.487060 eV；TRS=0.0017 |
| bands.npz/.png | 静态能带（Γ-X-S-Y-Γ，81 k，156 bands） |
| spin_static.npz/.png | 带 111 静态自旋纹理（S_z 畴结构） |
| spin_floquet.npz/.png | 静态/Floquet/ΔS 三联图；键含 S_bar_matched、purity |
| soc_splitting.npz/.png、soc_spin_splitting.png | **gap-edge 两对**的 SOC 相关分裂（v0.1.3-rc1 起）：VBM-1/VBM = 110-111 max 29.98 meV（median 0.51），CBM/CBM+1 = 112-113 max 107.66 meV（median 0.58）；`edge_pair_rows`/`spin_pair_rows` 已写入 npz |
| pst.npz/.png | PST：M=(0.9570,0.0401,0.0029)，轴≈(0.0090,0.0104,0.9999)，collinearity=0.9570
| scan.npz/.png、converge.npz/.png | Stage D 扫描/收敛（PASS） |

Floquet：overlap 匹配纯度 median 0.996（>0.8 占 88.9%）；光致 |ΔS| 最大：band110 1.132、band111 1.094、band112 1.137、band113 1.124。

复现：`python floquet.py spin_static|pst|spin_floquet --config configs/pbnv.json --outdir outputs/PbNV --jobs 8`
