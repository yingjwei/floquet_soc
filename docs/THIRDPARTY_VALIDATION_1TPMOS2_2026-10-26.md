# 第三方体系验证：WannierTools `MoS2-1Tp`

日期：2026-10-26
体系来源：<https://github.com/quanshengwu/wannier_tools/tree/master/examples/MoS2-1Tp>
本地路径：`thirdparty/MoS2-1Tp/`，配置：`configs/mos2_1tp.json`
脚本：`tools/validate_thirdparty_1tpmos2.py`

## 为什么选它

此前 MAT_C / MoSSe / Pt 三个体系都是自己建的模型，"物理正确"只能内部自证。
这个体系是外部的：

| 项 | 值 |
|---|---|
| 材料 | 1T′-MoS₂ 单层（畸变八面体，1×1 胞含 2 个化学式单元） |
| Wannier 函数 | 48 个旋量（Mo `s;d` + S `p`，`spinors=.true.`） |
| DFT 带数 | 144 |
| k 网格 | 8×4×1（32 点） |
| 晶格 | 非正交且带倾斜（`c` 有 0.3757 Å 的 y 分量），与之前三个体系都不同 |
| 电子数 | **28**（`wt.in`: `NumOccupied = 28`） |
| 参考费米能 | **−3.60 eV**（`wt.in`: `E_FERMI = -3.60`） |
| 物理 | 量子自旋霍尔绝缘体，静态能隙约 50 meV |

关键点：`NumOccupied` 和 `E_FERMI` 是上游给的、我们没参与的数字。用它们当靶子。

## 结果

### 0. 静态谱：命中上游费米能

```
[ok] static_gap: indirect gap on chosen k-path = 0.048337 eV
     (num_electrons=28, VBM=-3.611, CBM=-3.561)
```

我们自己的 `H(k)` 在 28 个占据带处给出 **48.3 meV** 能隙，位置 **−3.611 / −3.561 eV**，
与 WannierTools 的 `E_FERMI = −3.60` 对上，没有任何调参。这同时验证了
`hr.dat` 读取（`ndegen` 权重、R 列表、非正交晶格的相因子）没走偏。

`floquet.py validate` 总结：PASS 7 / FAIL 0 / WARN 1 / SKIP 1。
唯一 WARN 是 `tau` 用了回退的原子位置（该示例不带 `*_centres.xyz`），
唯一 SKIP 是没有 `spn` 所以跳过自旋算符。

### 1. γ → 0 极限：准能量必须退化回折叠的静态带

| k | 模式数 | max \|ε − fold(E_static)\| |
|---|---|---|
| Γ | 48/816 | 2.2e−12 eV |
| X | 48/816 | 7.5e−12 eV |
| 带边 (0.275, −0.138, 0) | 48/816 | 1.6e−11 eV |

机器精度。Sambe 矩阵、Peierls 展开、折叠区间三处任一处把 ħω 用错，这里都会是
O(meV) 量级而不是 1e−12。

### 2. Sambe 对角化 vs 演化算符 U(T)：两条独立数值路线必须同解

只比 `m=0` 权重 > 0.5 的 48 个模式。**不能**拿全部 816 个本征值去比——
它们挤在 0.4 eV 区间内、平均间距 0.5 meV，随便两组不相干的数也能"匹配"到 0.25 meV，
那种比较没有分辨力。

| k | max \|Δε\| | 平均 |
|---|---|---|
| Γ | 0.0001 meV | 0.06 μeV |
| X | 0.0003 meV | 0.07 μeV |
| 带边 | 0.0003 meV | 0.08 μeV |

亚 μeV 一致。

### 3. 光子边带数 n_harm 的收敛（γ = 0.10，ħω = 0.4 eV）

| n_harm | Sambe 维数 | 相对 n_harm=2 的偏移 |
|---|---|---|
| 2 | 240 | 参考 |
| 3 | 336 | 33.8 meV |
| 5 | 528 | 44.473 meV |
| 8 | 816 | 44.473 meV |
| 12 | 1200 | 44.473 meV |

n_harm ≥ 5 之后完全不动（打印精度内逐位相同），n_harm = 2 差了 44 meV。
n_harm=2 时 `peierls.py` 正确抛了 `TruncationWarning`（"drops |J_p(g)| up to 6.2e−3"），
说明截断守卫是有效的，不是哑警告。

### 4. 演化算符的时间步收敛

| n_step | 相对 n_step=60 的偏移 |
|---|---|
| 60 | 参考 |
| 120 | 0.0326 meV |
| 240 | 0.0079 meV |
| 480 | 0.0020 meV |
| 960 | 0.0005 meV |

每翻一倍降 4 倍，标准二阶收敛，说明时间传播子搭得对。

## 顺带修掉的一个真 bug

`core/wannier.py::atoms_as_tau` 硬编码了一张 `{N:8, V:10, Pb:10}` 元素表，
其它元素直接 `WannierInputError`。也就是说**任何第三方体系，只要不带
`*_centres.xyz`，根本读不进来**——这个文件之前只有 MAT_C 能过。

改成从 `begin projections` 推断每个元素的轨道数（支持 `s;d`、`sp3`、`sp3d5` 这类
Wannier90 写法，数字代表该壳层的函数个数），再按 `spinors` 乘 2；
没有投影块时退回原来的 Pb/N/V 表。MoS₂-1Tp 于是给出
2×(1+5)×2 + 4×3×2 = 48，与 `num_wann` 自动对上。

测试：`tests/test_fallback_centres.py`（8 例）。

## 这个体系验证不了什么

- **自旋量**。示例里没有 `wannier90.spn` / `.chk` / `.eig`，`spin_operator`
  只能退回基于 `tau` 的构造，`mean|S|` 在这里**不具定量意义**。
  能验证的只有准能量谱（第 1–4 项），不涉及自旋期望值。
  要修的话：在 `thirdparty/` 里补一次带 `LWRITE_SPN` 的 VASP+Wannier90 计算。
- **拓扑不变量**。没有算 Z₂ / Wilson loop，所以"它是 QSH 绝缘体"这一条是引用上游结论
  加我们自己复现的 48 meV 能隙，不是独立判定。
- **绝对能量零点**。`hr.dat` 的零点跟着 DFT 的 `E_FERMI` 走（这里是 −3.6 eV），
  所有窗口参数必须按绝对能量给，不能想当然按 VBM 对齐。

## 复现

```bash
python floquet.py validate --config configs/mos2_1tp.json
python tools/validate_thirdparty_1tpmos2.py
```

耗时约 16 s（48 旋量、Sambe 维数 816）。
