# -*- coding: utf-8 -*-
"""
wannier_tr_audit.py — 一键 Wannier 拟合体检（专抓"差一点点"的时间反演破缺）

为什么需要它
------------
能带（本征值）对 TR 破缺是一阶不敏感的：T 把 k 映到 -k，本征值集合不变，
所以"差一点"的 TR 破缺在能带图上几乎看不出来。但 Berry 曲率、陈数、
手性光学响应依赖本征矢与简并结构，对 meV 级的破缺极度敏感 —— 这正是
"能带没问题、拿去算拓扑就出错"的根源。本工具只看 TR 不变量本身。

检查层次
--------
1. 拟合过程（wout / win）：disentanglement 收敛？k 网格含 TRIM？spread 分解？
2. H(R) 硬约束：Hermiticity、TRIM 点 Kramers 简并、spec H(k) = spec H(-k)
3. spn 规范（可选）：T^2 = -I？自旋矩阵 T-Kramers 谱关系？
4. 按 P0/P1/P2 给出"该调哪个参数"的具体建议。

用法（Windows / Linux 通用，路径用 os.path，无硬编码盘符）
----------------------------------------------------------
安装后（python install.py 或 install.sh / install.cmd），任意目录下直接：
    wannier-tr-audit --dir /path/to/wannier/output --plot
    wannier-tr-audit --config configs/bisb_monolayer.json --plot

源码模式：
    python -m floquet_soc.cli tr-audit --config configs/bisb_monolayer.json --plot
    python tools/wannier_tr_audit.py --config configs/bisb_monolayer.json
    python tools/wannier_tr_audit.py --dir /path/to/wannier/output --plot

    Linux 上 --config 模式的注意点：config 里的 root / files.* 路径必须是
    Linux 绝对路径（如 /home/user/BiSb/），不能沿用 Windows 的 "D:/..."。
    --dir 模式没有这个限制，直接指向 Wannier90 输出目录即可。

输出
----
    终端分级报告 + <outdir>/wannier_tr_audit.json
    --plot 时另存 wannier_tr_audit.png（项目铁律：只输出 PNG）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from floquet_soc.core.model_factory import load_config, build_model      # noqa: E402
from floquet_soc.core.symmetry import kramers_points, trs_partner_deviation  # noqa: E402


# ------------------------------------------------------------------ 工具函数
def _p(msg=""):
    print(msg, flush=True)


def _parse_win(path):
    """最小 Wannier90 .win 解析：参数字典 + k 点列表 + 晶格。"""
    out = dict(params={}, kpoints=[], lattice=None)
    if not path or not os.path.isfile(path):
        return out
    lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()
    section = None
    cell = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("!"):
            continue
        low = s.lower()
        if low.startswith("begin "):
            section = low.split(None, 1)[1].strip()
            cell = []
            continue
        if low.startswith("end "):
            section = None
            continue
        if section == "kpoints":
            try:
                out["kpoints"].append([float(x) for x in s.split()[:3]])
            except ValueError:
                pass
            continue
        if section == "unit_cell_cart":
            # 可选单位行 "ang" / "bohr"
            if s.lower() in ("ang", "bohr", "angstrom"):
                continue
            try:
                cell.append([float(x) for x in s.split()[:3]])
            except ValueError:
                pass
            continue
        if section in ("atoms_cart", "atoms_frac", "projections"):
            continue
        if "=" in s and not s.startswith("!"):
            k, v = s.split("=", 1)
            out["params"][k.strip().lower()] = v.split("!")[0].strip()
    if len(cell) == 3:
        out["lattice"] = np.asarray(cell, float)
    return out


def _audit_wout(path):
    """从 wout 抓拟合过程健康信号。"""
    r = dict(found=False, dis_not_converged=False, wann_not_converged=False,
             no_gamma=False, omega_total=None, omega_i=None, omega_d=None,
             omega_od=None, dis_iter_used=None, notes=[])
    if not path or not os.path.isfile(path):
        r["notes"].append("wout 不存在：拟合过程未体检")
        return r
    txt = open(path, encoding="utf-8", errors="ignore").read()
    r["found"] = True
    if re.search(r"Maximum number of disentanglement iterations reached", txt, re.I):
        r["dis_not_converged"] = True
        r["notes"].append("disentanglement 迭代数用满、判据未满足（这是 TR 破缺最常见的根因）")
    if re.search(r"Disentanglement convergence criteria not satisfied", txt, re.I):
        r["dis_not_converged"] = True
    if re.search(r"Convergence criteria not satisfied", txt, re.I) and not r["dis_not_converged"]:
        r["wann_not_converged"] = True
    if re.search(r"Kpoint grid does not include Gamma", txt, re.I):
        r["no_gamma"] = True
        r["notes"].append("k 网格不含 Γ：无法在 TRIM 上强制 Kramers 简并，插值也可能不准")
    for key, pat in (("omega_total", r"Omega Total\s*=\s*([\d.]+)"),
                     ("omega_i", r"Omega I\s*=\s*([\d.]+)"),
                     ("omega_d", r"Omega D\s*=\s*([\d.]+)"),
                     ("omega_od", r"Omega OD\s*=\s*([\d.]+)")):
        m = re.search(pat, txt)
        if m:
            r[key] = float(m.group(1))
    if r["omega_i"] and r["omega_total"]:
        r["od_fraction"] = r["omega_od"] / r["omega_total"]
    return r


def _pair_minus_k(kpts, tol_key=8):
    """返回 (i, j) 配对，j = -k_i mod 1；i==j 表示自配对（TRIM）。"""
    K = np.mod(np.asarray(kpts, float), 1.0)
    key = {tuple(np.round(k, tol_key)): i for i, k in enumerate(K)}
    pairs = []
    for i, k in enumerate(K):
        j = key.get(tuple(np.round(np.mod(-k, 1.0), tol_key)))
        if j is not None and j >= i:
            pairs.append((i, j))
    return pairs


def _audit_hamiltonian(model, kpts):
    """H(R) 硬约束体检。"""
    # 1) Hermiticity（复用模型自带检查逻辑，这里直接按 R 配对）
    Ridx = {tuple(r): i for i, r in enumerate(np.asarray(model.Rlist, int))}
    herm = 0.0
    for i, r in enumerate(np.asarray(model.Rlist, int)):
        j = Ridx.get(tuple(-r))
        if j is not None:
            herm = max(herm, float(np.max(np.abs(model.HR[i] - model.HR[j].conj().T))))
    # 2) Γ 点（TRIM）Kramers 劈裂 —— 不需要 spn，最稳健
    ev_g = np.linalg.eigvalsh(model.Hk([0.0, 0.0, 0.0]))
    splits = ev_g[1::2] - ev_g[0::2]
    # 3) 全网格 spec H(k) = spec H(-k)
    pairs = _pair_minus_k(kpts)
    dev = []
    for i, j in pairs:
        e1 = np.linalg.eigvalsh(model.Hk(kpts[i]))
        e2 = np.linalg.eigvalsh(model.Hk(kpts[j]))
        dev.append(float(np.max(np.abs(e1 - e2))))
    return dict(
        hermiticity_max=herm,
        gamma_splits=splits.tolist(),
        gamma_split_max=float(splits.max()),
        gamma_split_median=float(np.median(splits)),
        gamma_ev_min=float(ev_g.min()),
        gamma_ev_max=float(ev_g.max()),
        spec_tr_max=float(max(dev)) if dev else None,
        spec_tr_median=float(np.median(dev)) if dev else None,
        n_kpairs=len(pairs),
        n_k=len(kpts),
    )


def _audit_eig_origin(eig_path, ham, margin=0.4):
    """判定 Γ 劈裂的来源：DFT 本征值本身，还是 Wannier 拟合重构。

    只改窗口/迭代救不了"DFT 在 Γ 就劈裂"的情形——那种要回 VASP。
    反过来，若 DFT eig 在 Γ 严格简并而 Wannier 却劈裂，才是拟合的锅。
    """
    out = dict(status="SKIP", notes=[])
    if not eig_path or not os.path.isfile(eig_path):
        out["notes"].append("缺 wannier90.eig，无法判定劈裂来源")
        return out
    try:
        d = np.loadtxt(eig_path)
        if d.ndim != 2 or d.shape[1] < 3:
            out["notes"].append("wannier90.eig 格式异常")
            return out
        ik = d[:, 1].astype(int)
        en = d[:, 2]
        gam = np.sort(en[ik == 1])          # wannier90.eig 的 k index 1 是 Γ
        if len(gam) < 2:
            out["notes"].append("eig 中 Γ 点能级数不足")
            return out
        wlo, whi = ham.get("gamma_ev_min"), ham.get("gamma_ev_max")
        if wlo is None:
            out["notes"].append("缺 Wannier Γ 能量范围")
            return out
        # 从 Γ 点全部 DFT 能级按 band 顺序配对（1-2, 3-4, ...），
        # 再取落在 Wannier 能量窗口内的那些对。窗口切出的带数可能是奇数，
        # 直接从 sel 配对会错位，必须先在完整带序列上配对。
        all_spl = gam[1::2] - gam[0::2]
        all_mid = (gam[1::2] + gam[0::2]) / 2.0
        inwin = (all_mid >= wlo - margin) & (all_mid <= whi + margin)
        dspl = all_spl[inwin]
        dft_max = float(dspl.max()) if len(dspl) else 0.0
        wmax = float(ham["gamma_split_max"])
        ratio = wmax / dft_max if dft_max > 1e-9 else float("inf")
        if dft_max > 1e-3 and 0.25 < ratio < 4.0:
            origin = "DFT"
        elif dft_max <= 1e-3 and wmax > 1e-3:
            origin = "FIT"
        else:
            origin = "MIXED"
        out.update(status="OK", dft_gamma_split_max=dft_max,
                   wannier_gamma_split_max=wmax, ratio=ratio,
                   origin=origin, n_dft_bands_in_window=int(2 * len(dspl)))
    except Exception as exc:
        out["notes"].append("eig 体检跳过：%s: %s" % (type(exc).__name__, exc))
    return out


def _audit_spin(config, model, kpts, max_k=24):
    """spn 规范体检（可选；失败则 SKIP 而不是报错）。"""
    out = dict(status="SKIP", notes=[])
    try:
        from floquet_soc.core.spin_operator import load_spin_for_model
        from scipy.linalg import expm
        s = load_spin_for_model(config, model)
        if s.get("status") != "ok" or s.get("spin_operator") is None:
            out["notes"].append("自旋算符不可用（缺 spn 或变换文件）")
            return out
        op = s["spin_operator"]
        Sy = op.at([0.0, 0.0, 0.0])[1]
        # VASP .spn convention is Pauli-normalized (sigma, eigenvalues +-1),
        # while analytic spin operators use S = sigma/2 (eigenvalues +-0.5).
        # T = exp(-i*pi*S_y) for S=sigma/2 but T = exp(-i*pi/2*sigma_y) for
        # Pauli matrices; using pi for Pauli gives U = -I and a spurious
        # T^2 error of ~2.
        sy_scale = float(np.max(np.abs(np.linalg.eigvalsh(Sy))))
        pauli_norm = abs(sy_scale - 1.0) <= abs(sy_scale - 0.5)
        theta = 0.5 * np.pi if pauli_norm else np.pi
        U = expm(-1j * theta * Sy)
        t2 = U @ U.conj()
        t2_err = float(np.max(np.abs(t2 + np.eye(model.nw))))
        # T-Kramers 谱关系：优先取所有拥有 ±k 配对的点，保证统计不虚
        pair_idx = sorted({i for p in _pair_minus_k(kpts) for i in p})
        if len(pair_idx) > max_k:
            pair_idx = pair_idx[::max(1, len(pair_idx) // max_k)]
        ks = [np.asarray(kpts[i], float) for i in pair_idx]
        mats = np.array([op.at(k) for k in ks], complex)
        trs = trs_partner_deviation(mats, ks)
        out.update(status="OK", basis=s.get("basis", "?"),
                   spin_norm="Pauli (sigma)" if pauli_norm else "S = sigma/2",
                   t2_error=t2_err,
                   tkramers_max=trs["max_dev"] if np.isfinite(trs["max_dev"]) else None,
                   n_pairs=trs["n_pairs"])
    except Exception as exc:  # 诊断工具不该因为可选模块崩掉
        out["notes"].append(f"自旋体检跳过：{type(exc).__name__}: {exc}")
    return out


def _suggest(fit, win, ham, spin, eig):
    """参数建议决策树，按优先级 P0/P1/P2 排序。"""
    s = []
    if fit.get("dis_not_converged"):
        s.append(("P0", "disentanglement 没收敛 —— 子空间在 k 与 -k 上选到不同态，"
                        "这是 TR 破缺的头号根因。"
                        "把 dis_num_iter 加大（1000 → 4000~8000）；"
                        "若仍不收敛，检查 dis_win_min/max 外窗是否过宽、"
                        "dis_froz_min/max 是否把目标带完整包住，必要时收紧外窗。"))
    if fit.get("no_gamma"):
        mp = win["params"].get("mp_grid", "?")
        s.append(("P0", f"k 网格不含 Γ（mp_grid={mp}，shifted 网格）——"
                        "改用 unshifted 网格（含 Γ 与所有 TRIM），VASP 侧重新生成 KPOINTS。"
                        "这是让 Γ 点能强制 Kramers 简并的前提。"))
    origin = eig.get("origin") if eig.get("status") == "OK" else None
    if ham["gamma_split_max"] > 1e-3:
        if origin == "DFT":
            s.append(("P0", f"Γ 劈裂来源 = DFT 本征值本身（eig 在 Γ 已劈裂 "
                            f"{eig['dft_gamma_split_max']:.4f} eV，Wannier 为 "
                            f"{eig['wannier_gamma_split_max']:.4f} eV，比值 "
                            f"{eig['ratio']:.2f}）——拟合忠实复现了 DFT，"
                            "改窗口/迭代/disentanglement 都不会有用。"
                            "回 VASP 查：该 Γ 是否真 TRIM；SOC 是否自洽（不要"
                            "ICHARG=11 在旧 CHGCAR 上叠非自洽 SOC）；"
                            "INCAR 是否有残留磁性设置（MAGMOM/NUPDOWN/ISPIN 与 LSORBIT 冲突）。"))
        else:
            s.append(("P0", f"Γ 点 Kramers 劈裂最大 {ham['gamma_split_max']:.4f} eV"
                            f"（中位数 {ham['gamma_split_median']:.4f} eV）——"
                            "TRIM 上必须严格二重简并。DFT eig 侧未见同等劈裂，"
                            "属于拟合重构问题：检查投影轨道是否在 Γ 给出成对的 spinor，"
                            "确认 u.mat/u_dis.mat 与 spn 来自同一轮拟合，"
                            "并把 dis_froz 边界移到全局能隙中点。"))
    if ham["spec_tr_max"] is not None and ham["spec_tr_max"] > 1e-3:
        if origin == "DFT":
            s.append(("P0", f"spec H(k) ≠ spec H(-k) 最大 {ham['spec_tr_max']:.4f} eV，"
                            "且 Γ 劈裂已追到 DFT 本征值层——两处同源，"
                            "不要改 disentanglement，先修 VASP 能带本身。"))
        else:
            s.append(("P0", f"spec H(k) ≠ spec H(-k)，最大偏离 {ham['spec_tr_max']:.4f} eV ——"
                            "Hermiticity 已排除，问题在 disentanglement 的 k/-k 子空间不一致。"
                            "优先重跑 disentanglement 到收敛。"))
    if ham["hermiticity_max"] > 1e-6:
        s.append(("P1", f"H(R) 厄米残差 {ham['hermiticity_max']:.2e} eV ——"
                        "检查 hr.dat 的 ndegen 与 R/-R 配对；此问题先于一切 TR 讨论。"))
    if spin.get("status") == "OK":
        # T^2 from a single expm(S_y) is gauge-sensitive for multi-WF spinor
        # bases; only flag it when the gauge-invariant T-Kramers spectrum
        # check agrees.  Otherwise it mostly reports a complex Bloch gauge.
        if (spin.get("t2_error", 0) > 1e-2
                and (spin.get("tkramers_max") or 0) > 1e-2):
            s.append(("P1", f"T² ≠ −I（残差 {spin['t2_error']:.3f}）——"
                            "spn 的量子化轴 / 自旋算符规范与 hr.dat 的 Wannier 基不一致。"
                            "确认 spinors=.true.、非共线计算与 Wannier90 同一套规范，"
                            "并检查 u_dis.mat 是否配套。"))
        if spin.get("tkramers_max") and spin["tkramers_max"] > 1e-2:
            s.append(("P2", f"自旋矩阵 T-Kramers 谱偏离 {spin['tkramers_max']:.3f} ——"
                            "主要影响自旋纹理/自旋霍尔诊断；先修前面几条再看。"))
    if fit.get("od_fraction") is not None and fit["od_fraction"] > 0.2:
        s.append(("P2", f"离域 spread 占比 Ω_OD/Ω = {fit['od_fraction']:.2f} ——"
                        "WF 不够局域，会放大插值误差；可在收敛前提下微调投影轨道。"))
    if not s:
        s.append(("PASS", "所有 TR 不变量体检通过，拟合可直接用于拓扑/响应计算。"))
    return s


def _print_report(res):
    fit, win, ham, spin, sug = (res[k] for k in ("fit", "win", "ham", "spin", "suggest"))
    _p("=" * 74)
    _p("WANNIER TR AUDIT  —  %s" % res.get("source", ""))
    _p("=" * 74)
    _p("\n[1] 拟合过程（wout / win）")
    if fit["found"]:
        _p("  disentanglement 收敛 : %s" % ("✗ 未收敛" if fit["dis_not_converged"] else "✓ 收敛"))
        _p("  k 网格含 Γ           : %s" % ("✗ 不含" if fit["no_gamma"] else "✓ 含"))
        if fit["omega_total"]:
            _p("  Ω_total = %.3f Å²  (Ω_I=%.3f, Ω_D=%.3f, Ω_OD=%.3f)"
               % (fit["omega_total"], fit["omega_i"] or 0, fit["omega_d"] or 0,
                  fit["omega_od"] or 0))
    else:
        _p("  (wout 缺失，跳过)")
    for n in fit["notes"]:
        _p("    ! " + n)
    _p("\n[2] 哈密顿量 H(R) 硬约束")
    _p("  Hermiticity max      : %.2e eV" % ham["hermiticity_max"])
    _p("  Γ 点 Kramers 劈裂    : max %.4f eV / median %.4f eV  (%d 对)"
       % (ham["gamma_split_max"], ham["gamma_split_median"], len(ham["gamma_splits"])))
    if ham["spec_tr_max"] is not None:
        _p("  spec H(k)-H(-k) max  : %.4f eV  (%d 组 ±k 配对)"
           % (ham["spec_tr_max"], ham["n_kpairs"]))
    eig = res.get("eig", {})
    if eig.get("status") == "OK":
        _p("\n[2b] 劈裂来源判定（对照 DFT .eig）")
        _p("  DFT eig 在 Γ 的劈裂  : %.4f eV  (%d 条窗口内带)"
           % (eig["dft_gamma_split_max"], eig["n_dft_bands_in_window"]))
        _p("  Wannier插值劈裂      : %.4f eV  (比值 %.2f)"
           % (eig["wannier_gamma_split_max"], eig["ratio"]))
        _p("  结论                 : %s" % (
            "DFT 本征值本身（拟合忠实，改 Wannier 参数无效）"
            if eig["origin"] == "DFT" else
            "拟合重构（DFT 侧简并）" if eig["origin"] == "FIT" else
            "混合，需人工核对"))
    _p("\n[3] 自旋算符规范")
    if spin["status"] == "OK":
        _p("  basis = %s  (%s)" % (spin["basis"], spin.get("spin_norm", "?")))
        _p("  T² = −I 残差         : %.4f" % spin["t2_error"])
        if spin.get("tkramers_max") is not None:
            _p("  T-Kramers 谱偏离     : %.4f  (%d 配对)"
               % (spin["tkramers_max"], spin["n_pairs"]))
    else:
        _p("  (跳过)")
    for n in spin.get("notes", []):
        _p("    ! " + n)
    _p("\n[4] 建议（按优先级）")
    for pri, txt in sug:
        _p("  [%s] %s" % (pri, txt))
    _p("=" * 74)


def _make_plot(res, path):
    """只输出 PNG：Γ Kramers 劈裂 + ±k 谱偏离。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10,
                         "axes.linewidth": 1.2, "xtick.direction": "in",
                         "ytick.direction": "in"})
    ham = res["ham"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    sp = np.asarray(ham["gamma_splits"])
    ax[0].bar(np.arange(1, len(sp) + 1), sp, color="#4C72B0")
    ax[0].axhline(1e-3, color="r", ls="--", lw=1.2, label="1 meV 阈值")
    ax[0].set_xlabel("Kramers pair index")
    ax[0].set_ylabel("|E$_{2n}$ − E$_{2n+1}$| (eV)")
    ax[0].set_title("Γ (TRIM) Kramers splitting")
    ax[0].legend(frameon=False, fontsize=8)
    if res.get("spec_dev_list"):
        d = np.asarray(res["spec_dev_list"])
        ax[1].hist(d, bins=25, color="#C44E52")
        ax[1].axvline(1e-3, color="r", ls="--", lw=1.2)
        ax[1].set_xlabel("max$_n$|E$_n$(k) − E$_n$(−k)| (eV)")
        ax[1].set_ylabel("count")
        ax[1].set_title("Time-reversal spectrum consistency")
    else:
        ax[1].text(0.5, 0.5, "no ±k pairs", ha="center", va="center",
                   transform=ax[1].transAxes)
    fig.suptitle("Wannier TR audit — %s" % res.get("source", ""), fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description="一键 Wannier 拟合 TR 体检：cd 到 Wannier90 输出目录直接运行即可")
    ap.add_argument("--config", help="floquet_soc JSON 配置（可选，路径最全）")
    ap.add_argument("--dir", default=".",
                    help="Wannier90 输出目录（默认当前目录）")
    ap.add_argument("--out", help="输出目录（默认与 hr.dat 同目录 / 当前目录）")
    ap.add_argument("--plot", dest="plot", action="store_true", default=True,
                    help="另存诊断 PNG（默认开启）")
    ap.add_argument("--no-plot", dest="plot", action="store_false",
                    help="不生成 PNG")
    args = ap.parse_args()

    if args.config:
        cfg = load_config(args.config)
        files = cfg.get("files", {})
        model = build_model(cfg)
        source = args.config
    else:
        d = os.path.abspath(args.dir)
        files = dict(win=os.path.join(d, "wannier90.win"),
                     hr=os.path.join(d, "wannier90_hr.dat"),
                     centres=os.path.join(d, "wannier90_centres.xyz"),
                     wout=os.path.join(d, "wannier90.wout"))
        # 目录模式下也自动挂上自旋相关文件，避免体检第 [3] 项被跳过
        optional = dict(eig="wannier90.eig", amn="wannier90.amn",
                        mmn="wannier90.mmn", spn="wannier90.spn",
                        chk="wannier90.chk", u_mat="wannier90_u.mat",
                        u_dis_mat="wannier90_u_dis.mat")
        for key, fname in optional.items():
            p = os.path.join(d, fname)
            if os.path.isfile(p):
                files[key] = p
        cfg = dict(kind="wannier90", files=files)
        if "spn" in files:
            spin_cfg = dict(source="spn", file=files["spn"])
            for key in ("chk", "eig", "u_mat", "u_dis_mat"):
                if key in files:
                    spin_cfg[key] = files[key]
            cfg["spin"] = spin_cfg
        model = build_model(cfg)
        source = d

    win = _parse_win(files.get("win"))
    fit = _audit_wout(files.get("wout") or os.path.join(
        os.path.dirname(files.get("hr", "")), "wannier90.wout"))
    kpts = np.asarray(win["kpoints"], float)
    if len(kpts) == 0:
        kpts = np.array([[0.0, 0.0, 0.0]])
    ham = _audit_hamiltonian(model, kpts)
    # 额外算 spec TR 列表供作图
    dev_list = []
    for i, j in _pair_minus_k(kpts):
        e1 = np.linalg.eigvalsh(model.Hk(kpts[i]))
        e2 = np.linalg.eigvalsh(model.Hk(kpts[j]))
        dev_list.append(float(np.max(np.abs(e1 - e2))))
    spin = _audit_spin(cfg, model, kpts)
    eig = _audit_eig_origin(files.get("eig"), ham)
    sug = _suggest(fit, win, ham, spin, eig)

    res = dict(source=source, fit=fit, win=dict(params=win["params"],
               n_kpts=len(kpts)), ham=ham, spin=spin, eig=eig, suggest=sug,
               spec_dev_list=dev_list)
    _print_report(res)

    outdir = args.out or (os.path.dirname(os.path.abspath(files.get("hr", "."))) or ".")
    os.makedirs(outdir, exist_ok=True)
    jp = os.path.join(outdir, "wannier_tr_audit.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    _p("\nJSON  -> %s" % jp)
    if args.plot:
        pp = os.path.join(outdir, "wannier_tr_audit.png")
        _make_plot(res, pp)
        _p("PNG   -> %s" % pp)


if __name__ == "__main__":
    main()
