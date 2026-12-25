# -*- coding: utf-8 -*-
"""Round-3: run WannierTools on the three exported effective models.

WannierTools is compiled locally from the upstream master tarball
(https://github.com/quanshengwu/wannier_tools) with MSYS2/UCRT64 gfortran
and OpenBLAS; the executable path is ``$WT_X`` or the default below.

For every field directory (``AF*.right``) two runs are launched:

  * main   (cwd = field dir, wt.in there):
        BulkBand_calc + Wanniercenter_calc + BerryCurvature_calc
        -> bulkek.dat, wcc.dat, Berrycurvature.dat, WT.out
  * slab   (cwd = field dir / wt_slab):
        SlabBand_calc on a 30-cell ribbon (periodic a1, open a2)
        -> slabek.dat, WT.out

The executable skips a fixed 80-char Hrfile limit, so the field dir wt.in
uses the bare file name and the slab wt.in uses '../effective_hr.dat'.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOT = os.path.join(REPO, "outputs", "BiSb", "round3_2026-12-25")
WT_X = os.environ.get(
    "WT_X", r"D:/Floquet/tools_wt/wannier_tools-master/bin/wt.x")
UCRT_BIN = r"C:/msys64/ucrt64/bin"
REQUIRED = {"main": ("bulkek.dat", "wcc.dat", "Berrycurvature.dat"),
            "slab": ("slabek.dat",)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_one(cwd, required, skip_existing=False):
    if skip_existing and all(os.path.exists(os.path.join(cwd, f))
                             for f in required):
        return dict(cwd=cwd, status="skipped (outputs exist)", elapsed_s=0.0)
    env = os.environ.copy()
    env["PATH"] = UCRT_BIN + os.pathsep + env.get("PATH", "")
    log = os.path.join(cwd, "wt_run.log")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([WT_X], cwd=cwd, stdout=f,
                           stderr=subprocess.STDOUT, env=env)
    ok = all(os.path.exists(os.path.join(cwd, f)) for f in required)
    out = dict(cwd=cwd, status="ok" if (r.returncode == 0 and ok)
               else "FAILED", returncode=r.returncode,
               elapsed_s=round(time.time() - t0, 1),
               files={f: sha256(os.path.join(cwd, f)) for f in required
                      if os.path.exists(os.path.join(cwd, f))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--afs", default="0,0.56,0.60")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    tasks = []
    for s in args.afs.split(","):
        d = os.path.join(args.root, "AF%.2f_right" % float(s))
        tasks.append((d, REQUIRED["main"]))
        tasks.append((os.path.join(d, "wt_slab"), REQUIRED["slab"]))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        results = list(ex.map(lambda t: run_one(t[0], t[1],
                                                args.skip_existing), tasks))
    summary = dict(
        wt_executable=WT_X,
        wt_sha256=sha256(WT_X) if os.path.exists(WT_X) else None,
        source="https://github.com/quanshengwu/wannier_tools (master tarball, "
               "2026-12-25)",
        compiler="MSYS2 UCRT64 gfortran 16.2.0 + OpenBLAS 0.3.34",
        total_elapsed_s=round(time.time() - t0, 1),
        runs=results)
    for r in results:
        print("%-70s %-8s %6.1fs" % (r["cwd"], r["status"], r["elapsed_s"]))
    with open(os.path.join(args.root, "wt_runs.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if any(r["status"] == "FAILED" for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
