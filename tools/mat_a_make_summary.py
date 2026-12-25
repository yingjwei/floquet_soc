"""Rebuild outputs/MAT_A/round4_2026-12-25/summary.json from raw result files.

Collects every topology_fhs*.json (plus probe/*.json) FHS-Chern row, groups
them into verified points (hw, AF) for right-handed CPL (sign=+1), lists the
left-handed (sign=-1) runs separately, and embeds the fixed phase-interval
tables and numeric checks recorded during the run.
"""
import glob
import json
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(REPO, "outputs", "MAT_A", "round4_2026-12-25")
SKIP = {"summary.json"}


def _result_files():
    files = sorted(glob.glob(os.path.join(OUT, "topology_fhs*.json"))) + \
        sorted(glob.glob(os.path.join(OUT, "probe", "*.json")))
    return [f for f in files if os.path.basename(f) not in SKIP]


def _no_tau():
    """Summarise probe/no_tau_check.json (tau removed from Peierls phase)."""
    p = os.path.join(OUT, "probe", "no_tau_check.json")
    if not os.path.exists(p):
        return None
    rows = json.load(open(p, encoding="utf-8"))["rows"]
    part_a = [dict(hw=r["hw"], af=r["af"], sign=r["sign"], C=round(r["chern"]),
                   max_plaq_deg=r["max_plaq_deg"],
                   min_gap_meV=r["min_gap_meV"], gapY_meV=r["gapY_meV"])
              for r in sorted(rows, key=lambda r: -r["hw"])
              if r["tag"] == "partA"]
    part_b = [dict(eta=r["eta"], af=r["af"], sign=r["sign"], nk=r["nk"],
                   C=round(r["chern"]), max_plaq_deg=r["max_plaq_deg"],
                   min_gap_meV=r["min_gap_meV"], gapY_meV=r["gapY_meV"])
              for r in sorted(rows, key=lambda r: (r["eta"], r["sign"]))
              if r["tag"] == "partB"]
    return dict(file="probe/no_tau_check.json", partA=part_a, partB=part_b,
                note=("same pipeline with tau_j - tau_i dropped from d_R "
                      "(old 2026-12-11 convention). Part B scans the old "
                      "window eta=0.05..0.12 at nk=8 (all C=0, matching the "
                      "old record) and extends to eta=0.19, where |C|=1,2 "
                      "phases appear; at hw=8 AF=0.39 the tau term flips the "
                      "Chern number from 0 to +1."))


def main():
    right, left = {}, []
    for f in _result_files():
        try:
            d = json.load(open(f, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if ("rows" not in d or "nocc" not in d
                or os.path.basename(f).startswith("no_tau")):
            continue
        rel = os.path.relpath(f, OUT).replace("\\", "/")
        for r in d["rows"]:
            if "chern" not in r:
                continue
            rec = dict(file=rel, nk=r["nk"], nq=r.get("nq"),
                       C=float(round(r["chern"], 3)), max_plaq_deg=r["max_plaq_deg"],
                       min_gap_meV=r["min_gap_meV"])
            if r["sign"] != 1:
                left.append(dict(hw=r["hw"], af=r["af"], sign=r["sign"],
                                 **rec))
                continue
            by_pt = right.setdefault((r["hw"], r["af"]), {})
            by_pt[(r["nk"], r.get("nq", 2))] = rec

    points = []
    for (hw, af), d in sorted(right.items()):
        runs = sorted(d.values(), key=lambda x: (x["nk"], x["nq"] or 2))
        cvals = {round(x["C"]) for x in runs}
        best = max(runs, key=lambda x: (x["nk"], -x["max_plaq_deg"]))
        points.append(dict(hw=hw, af=af, e0_v_per_nm=round(hw * af * 10, 2),
                           C=float(round(best["C"])),
                           C_disagree=(len(cvals) > 1), runs=runs))

    summary = dict(
        material="MAT_A (MAT_A)",
        n_wann=156, n_occ=112,
        model=("Wannier90 hr.dat (6x6x1, 156 spinor WFs) + second-order van "
               "Vleck H_eff with analytic Bessel phases including Wannier-"
               "centre displacements; FHS Chern of the 112 occupied bands"),
        static_gap_Y_meV=87.66,
        finding=("CPL induces nonzero Chern insulating phases (|C| = 1, 2) "
                 "in the van Vleck effective model; helicity reverses the "
                 "sign; the Wannier-centre displacement term shifts the "
                 "phase boundaries and gaps"),
        verified_points=points,
        helicity_reversed=left,
        phase_at_hw8=dict(
            AF_intervals=[[0.31, 0.35, "0"], [0.36, 0.37, "-1"],
                          [0.38, 0.405, "+1"], [0.41, 0.50, "0"]],
            gap_minima_meV={"AF_0p375": 1.63, "AF_0p405": 0.87},
            note="transitions at gap closings near AF~0.355, ~0.375, ~0.407"),
        phase_at_hw1p5=dict(
            AF_intervals=[[0.05, 0.19, "0"], [0.20, 0.22, "+2"],
                          [0.23, 0.50, "unconverged/0"]],
            note="AF=0.19 nk31 -> C=0 (gap 7.1 meV); AF=0.20 nk21/31/41 -> +2"),
        phase_at_hw0p6=dict(
            AF_intervals=[[0.08, 0.12, "0"], [0.14, 0.15, "+2"],
                          [0.16, 0.16, "0"], [0.17, 0.17, "-1"],
                          [0.18, 0.20, "0"]],
            note=("AF=0.17: C=-1 at nk=21/31/41 (max plaq 124/78/95 deg), "
                  "soft pocket between +2 and 0")),
        nq3_check={"hw8_af0p37": -1, "hw8_af0p39": 1,
                   "hw1p5_af0p20": 2, "hw0p6_af0p14": 2},
        no_tau_control=_no_tau(),
        static_direct_gap={"min_meV": 88.4, "p10_meV": 384.6,
                           "median_meV": 833.3, "max_meV": 1221.7},
        numeric_checks=dict(hermiticity_max=9e-15,
                            G_periodicity_max=2.6e-15,
                            analytic_vs_numeric_max=2e-14),
        caveats=[
            ("van Vleck effective model (nq=2; nq=3 identical) - not exact "
             "Floquet; exact Sambe/winding check at low hw is future work"),
            ("drive strength E0 = 10*hw*AF V/nm: hw=8 eV AF=0.39 -> 31.2 "
             "V/nm (unrealistic); hw=1.5 eV AF=0.20 -> 3.0 V/nm; hw=0.6 eV "
             "AF=0.14 -> 0.84 V/nm"),
            ("high-frequency expansion: static direct gap median 0.83 eV "
             "(max 1.22 eV); hw=8 eV well above it, 1.5 eV marginal, "
             "0.6 eV below the typical gap (formal effective model)"),
            ("Wannier90 hr from 6x6x1 coarse k-mesh (156 spinor WFs); "
             "field-induced gap minima 1-13 meV need converged FHS "
             "(max plaquette < 160 deg, nk up to 41x41)"),
        ])
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    for p in points:
        print("hw=%.2f AF=%.3f C=%+.0f disagree=%-5s runs=%s" %
              (p["hw"], p["af"], p["C"], p["C_disagree"],
               [(r["nk"], r["nq"], round(r["C"])) for r in p["runs"]]))
    print("helicity-reversed:", [(r["hw"], r["af"], round(r["C"]))
                                 for r in left])
    print("saved", os.path.join(OUT, "summary.json"))


if __name__ == "__main__":
    main()
