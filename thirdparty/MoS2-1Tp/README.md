# MoS2-1Tp — third-party validation data

Source: WannierTools examples
  https://github.com/quanshengwu/wannier_tools
  directory: examples/MoS2-1Tp

System: 1T'-MoS2 monolayer (distorted octahedral 1x1 cell, 2 f.u.), 48 spinor
Wannier functions (Mo s+d, S p, `spinors = .true.`), 144 DFT bands, mp_grid
8x4x1.  Reference numbers from the shipped `wt.in`: `NumOccupied = 28`,
`E_FERMI = -3.60 eV`.  Our static H(k) gives a 0.0503 eV gap between bands 28
and 29 at -3.611 / -3.561 eV, i.e. it reproduces the WannierTools Fermi level
without tuning — an independent check of the `wannier90_hr.dat` reader.

## Files

| File | 说明 |
|---|---|
| `wannier90.win` | Wannier90 输入（投影、解纠缠窗口） |
| `wannier90.wout` | Wannier90 输出（含最终能带与收敛信息） |
| `wannier90_hr.dat` | 紧束缚 H(R)（本仓库测试与 benchmark 实际读取的文件） |
| `POSCAR` | 结构（注意：标题行写的是 `WSe2`，但元素块是 Mo 2 / S 4 —— 上游示例的笔误） |
| `wt.in` | WannierTools 输入（Fermi 能、占据带数等参考值来源） |

## 已知限制

- 该示例**不带** `wannier90.spn` / `.chk` / `.eig`，所以本框架里自旋观测量
  会退到 tau 基算符，`mean|S|` 不具定量意义；可用的是准能量谱与静态能带。
- 上游仓库未附明确许可证；此处按“引用示例数据用于互操作验证”使用，
  原始版权归 WannierTools 作者。若需再分发，请先核对上游仓库的许可条款。
