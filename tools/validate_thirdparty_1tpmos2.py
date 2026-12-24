"""Third-party cross-check: WannierTools 1T'-MoS2 against both Floquet solvers.

The system is not ours (examples/MoS2-1Tp): 48 spinor Wannier functions, a
tilted non-orthogonal cell, and a 0.05 eV QSH gap pinned by wt.in's
NumOccupied=28 / E_FERMI=-3.60.  Checks:

1. gamma -> 0: quasienergies of the m=0-dominant modes must equal the static
   bands folded into [-hw/2, hw/2).
2. Sambe (Floquet-space diagonalisation) vs evolution operator (U(T)):
   agreement modulo hw.
3. Convergence in the number of photon sidebands n_harm.
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from floquet_soc.core.model_factory import load_config, build_model
from floquet_soc.drives.peierls import Drive
from floquet_soc.solvers.sambe import sambe_modes, sambe_vs_evolution
from floquet_soc.solvers.evolution import fold_quasienergy, floquet_modes

cfg = load_config(os.path.join(REPO, "configs", "mos2_1tp.json"))
model = build_model(cfg)
d0 = cfg["drive"]
K_G = np.array([0.0, 0.0, 0.0])
K_X = np.array([0.5, 0.0, 0.0])
K_BE = np.array([0.275, -0.138, 0.0])          # band edge found by dense scan
kpts = {"Gamma": K_G, "X": K_X, "band-edge": K_BE}

print(f"model: nw={model.nw}  a_ref={model.a_ref:.4f} A")

# ---------------------------------------------------------------- 1. gamma->0
print("\n[1] gamma -> 0 : m=0 modes vs folded static bands")
for name, k in kpts.items():
    drv = Drive.from_config({**d0, "hw": 0.4, "gamma": 1e-6}, a_ref=model.a_ref)
    s = sambe_modes(model, drv, k, n_harm=8, n_step=400)
    stat = np.linalg.eigvalsh(model.Hk(k))
    ref = fold_quasienergy(stat, drv.hw)
    sel = s["m0_weights"] > 0.5
    got = np.sort(s["quasienergies"][sel])
    # every static band folded in must appear once among the m=0 modes
    worst = 0.0
    for e in ref:
        d = np.abs(got - e)
        d = np.minimum(d, np.abs(d - drv.hw)) if drv.hw else d
        worst = max(worst, float(d.min()))
    print(f"  {name:10s} n(m0>0.5)={sel.sum():3d}/{s['dim']:4d}  "
          f"max |eps - fold(E_static)| = {worst:.2e} eV")

# ------------------------------------------------------- 2. Sambe vs evolution
# NOTE: comparing against *all* 816 Sambe eigenvalues modulo hw is a weak test
# (they are spaced ~0.5 meV apart, so an uncorrelated spectrum already matches
# to ~0.25 meV).  Restrict to the 48 m=0-dominant modes: a genuinely different
# numerical route has to land on the same numbers.
print("\n[2] Sambe vs evolution operator, m=0 modes only (gamma=0.05, hw=0.4)")
for name, k in kpts.items():
    drv = Drive.from_config({**d0, "hw": 0.4, "gamma": 0.05}, a_ref=model.a_ref)
    s = sambe_modes(model, drv, k, n_harm=8, n_step=400)
    sel = s["m0_weights"] > 0.5
    q_sam = np.sort(s["quasienergies"][sel])
    evo = floquet_modes(model, drv, k, n_step=400, pmax=5)["eps"]
    q_evo = np.sort(fold_quasienergy(evo, drv.hw))
    n = min(len(q_sam), len(q_evo))
    d = np.abs(q_sam[:n] - q_evo[:n])
    d = np.minimum(d, drv.hw - d)
    print(f"  {name:10s} {n} modes  max |deps| = {d.max()*1e3:7.4f} meV  "
          f"mean = {d.mean()*1e6:7.2f} ueV")

# ------------------------------------------- 3. convergence in n_harm / n_step
print("\n[3] convergence (gamma=0.10, hw=0.4 eV, band-edge k)")
k = K_BE
drv = Drive.from_config({**d0, "hw": 0.4, "gamma": 0.10}, a_ref=model.a_ref)
ref = None
for nh in (2, 3, 5, 8, 12):
    s = sambe_modes(model, drv, k, n_harm=nh, n_step=400)
    sel = s["m0_weights"] > 0.5
    q = np.sort(s["quasienergies"][sel])
    if ref is None:
        ref = q
        print(f"  Sambe n_harm={nh:2d} dim={s['dim']:5d}  (reference)")
        continue
    n = min(len(q), len(ref))
    print(f"  Sambe n_harm={nh:2d} dim={s['dim']:5d}  "
          f"shift vs n_harm=2 = {np.abs(q[:n]-ref[:n]).max()*1e3:7.3f} meV")

print("\n[4] convergence of the evolution solver in the time-step count")
prev = None
for ns in (60, 120, 240, 480, 960):
    q = np.sort(fold_quasienergy(
        floquet_modes(model, drv, k, n_step=ns, pmax=5)["eps"], drv.hw))
    if prev is None:
        print(f"  n_step={ns:4d}  (reference)")
        prev = q
        continue
    print(f"  n_step={ns:4d}  shift vs n_step=60 = "
          f"{np.abs(q-prev).max()*1e3:8.4f} meV")
    prev = q

