"""Fetch upstream Wannier benchmark data into ``benchmarks_data/``.

The registry below was checked against the real upstream trees (pinned commits
in :data:`REPOS`), not against the paths in the original ticket:

* ``wannier-developers/wannier-tutorials`` is organised by year/workshop
  (``2020_03_Oxford``, ``2022_05_Trieste``, ...) and has **no** ``examples/``
  tree, so ``examples/topological_insulators/graphene_KaneMele`` and
  ``examples/magnetic_materials/bcc_Fe`` do not exist.  Both are registered as
  ``absent-upstream`` with the real replacement trees listed as alternatives;
  the Fe tree (``2022_05_Trieste/DAY1_W90/ex6``) only carries Quantum ESPRESSO
  inputs and is therefore reported as inputs-only / not runnable.
* ``quanshengwu/wannier_tools`` ships ``examples/MoS2-1Tp`` and
  ``examples/WSe2-1Tp`` with ``wannier90_hr.dat`` inside a ``.tar.gz`` archive,
  under GPL-3.0.
* ``benchmarks_data/Pt`` is already in the repository and is byte-identical to
  the upstream ``data_Pt`` directory, so the Pt entry is a provenance check
  (``--verify-existing``), never a copy-over.

Windows note: some upstream paths contain ``:`` in file names, which makes a
full ``git checkout`` fail on NTFS ("invalid path").  The fetch branch therefore
clones with ``--no-checkout`` and extracts every file individually through
``git -C <clone> show HEAD:<path> > <dest>``; no sparse-checkout, no whole-tree
checkout.

Safety rules: ``--dry-run`` is the default (no network, no writes), existing
destinations are never deleted, and files above ``--max-file-mb`` are skipped so
that large upstream assets do not land in the repository by accident.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

UPSTREAM_DIR = "benchmarks_data/_upstream"
MATERIALS_DIR = "benchmarks_data/materials"
MANIFEST_NAME = "MANIFEST.json"

REPOS = {
    "wannier-tutorials": {
        "url": "https://github.com/wannier-developers/wannier-tutorials",
        "pinned_commit": "1ea0739ca792092de14d492fe035a7f251c5f8d6",
        "license": "none declared upstream (no LICENSE file, no copyright/license "
        "statement in README)",
        "redistribution_note": "redistribution status undefined upstream; "
        "redistribution subject to the upstream authors' terms - do not vendor "
        "these files into the package",
    },
    "wannier-tools": {
        "url": "https://github.com/quanshengwu/wannier_tools",
        "pinned_commit": "362171ce35450118828c6960a882e3a6d08c73f5",
        "license": "GPL-3.0 (upstream LICENSE)",
        "redistribution_note": "GPL-3.0 copyleft: redistribution must keep the "
        "GPL-3.0 terms and notices; do not bundle these files into a release "
        "artifact without declaring the licence",
    },
}

REQUIRED_ALIASES = {
    # upstream ships wannier90_hr.dat and wannier90_hr.dat.tar.gz (no dot
    # between the prefix and "hr"), so both spellings have to match
    "*.hr": ("*.hr", "*hr.dat", "*hr.dat.tar.gz", "*.hr.tar.gz"),
    "*.win": ("*.win", "*.win.tar.gz"),
    "*.chk": ("*.chk", "*.chk.tar.gz"),
    "*.eig": ("*.eig", "*.eig.tar.gz"),
    "*.spn": ("*.spn", "*.spn.tar.gz"),
}

MATERIALS = {
    "Pt": {
        "repo": "wannier-tutorials",
        "source_path": "2022_05_Trieste/DAY2_WBERRI/advanced/spin_hall/data_Pt",
        "dest": "benchmarks_data/Pt",
        "status": "in-repository",
        "required": ("*.win", "*.chk", "*.eig", "*.spn"),
        "default": True,
        "note": "already vendored and byte-identical to upstream; verify the "
        "provenance instead of copying over it. data_Pt has no hr.dat, the "
        "local copy is the same.",
    },
    "MoS2-1Tp": {
        "repo": "wannier-tools",
        "source_path": "examples/MoS2-1Tp",
        "dest": "benchmarks_data/materials/MoS2-1Tp",
        "status": "available",
        "required": ("*.win", "*.hr", "*.in"),
        "default": True,
        "note": "WannierTools tutorial: wannier90.win, wannier90_hr.dat.tar.gz "
        "(still packed, unpack before use) and the wt.in input; upstream has no "
        ".chk/.eig/.spn, so those are not required here.",
    },
    "WSe2-1Tp": {
        "repo": "wannier-tools",
        "source_path": "examples/WSe2-1Tp",
        "dest": "benchmarks_data/materials/WSe2-1Tp",
        "status": "available",
        "required": ("*.win", "*.hr", "*.in"),
        "default": True,
        "note": "second WannierTools example; same layout as MoS2-1Tp "
        "(win + hr.dat.tar.gz + wt.in).",
    },
    "graphene_KaneMele": {
        "repo": "wannier-tutorials",
        "source_path": "examples/topological_insulators/graphene_KaneMele",
        "dest": "benchmarks_data/materials/graphene_KaneMele",
        "status": "absent-upstream",
        "required": ("*.win", "*.hr", "*.chk", "*.eig", "*.spn"),
        "default": True,
        "alternatives": (
            "2020_03_Oxford/1_topological/topological_insulators/WSe2_1Tprime",
            "2020_03_Oxford/1_topological/Weyl_semimetal/3DWeyl-model",
            "2022_05_Trieste/DAY4_PM_1_PythTB/A/example_a",
        ),
        "note": "absent upstream: wannier-tutorials has no examples/ tree. "
        "Registered explicitly so the gap is visible instead of silently "
        "skipped; the alternatives are real trees with hr.dat data.",
    },
    "bcc_Fe": {
        "repo": "wannier-tutorials",
        "source_path": "examples/magnetic_materials/bcc_Fe",
        "dest": "benchmarks_data/materials/bcc_Fe",
        "status": "absent-upstream",
        "required": ("*.win", "*.hr", "*.chk", "*.eig", "*.spn"),
        "default": True,
        "alternatives": ("2022_05_Trieste/DAY1_W90/ex6",),
        "note": "absent upstream. The nearest real tree (ex6) is inputs-only: "
        "Fe.scf/.nscf/.pw2wan/.win plus a pseudo, no hr/chk/eig/spn, so it is "
        "not runnable as a Wannier benchmark.",
    },
    "Bi2Se3": {
        "repo": "wannier-tutorials",
        "source_path": "2020_03_Oxford/1_topological/topological_insulators/Bi2Se3",
        "dest": "benchmarks_data/materials/Bi2Se3",
        "status": "available-optional",
        "required": ("*.hr", "*.in"),
        "default": False,
        "note": "optional extra: hr.dat packed as wannier90_hr.dat.tar.gz "
        "(about 3 MB) plus wt.in, fetch only on request.",
    },
    "Weyl3D": {
        "repo": "wannier-tutorials",
        "source_path": "2020_03_Oxford/1_topological/Weyl_semimetal/3DWeyl-model",
        "dest": "benchmarks_data/materials/Weyl3D",
        "status": "available-optional",
        "required": ("*.hr",),
        "default": False,
        "note": "optional extra: small analytic 3D Weyl model (Weyl3D_hr.dat).",
    },
    "silicon": {
        "repo": "wannier-tutorials",
        "source_path": "2022_05_Trieste/DAY4_PM_1_PythTB/A/example_a",
        "dest": "benchmarks_data/materials/silicon",
        "status": "available-optional",
        "required": ("*.win", "*.hr"),
        "default": False,
        "note": "optional extra: silicon.win + silicon_hr.dat, plain-text and "
        "small; a good no-archive smoke material.",
    },
}


def rel(root, path):
    """Repository-relative display path (keeps machine paths out of reports)."""
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def sha256_file(path):
    """SHA256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def required_present(names, pattern):
    """Return the matching file names for one required-file pattern."""
    aliases = REQUIRED_ALIASES.get(pattern, (pattern,))
    return sorted(name for name in names if any(fnmatch.fnmatch(name, a) for a in aliases))


def required_missing(dest, patterns):
    """Split ``patterns`` into (present, missing) for the files under ``dest``."""
    target = Path(dest)
    names = []
    if target.is_dir():
        names = [path.name for path in target.rglob("*") if path.is_file()]
    present, missing = [], []
    for pattern in patterns:
        (present if required_present(names, pattern) else missing).append(pattern)
    return present, missing


def plan_actions(root, names, all_files):
    """Describe what an apply run would do, without touching the disk/network."""
    root = Path(root)
    repos = sorted({MATERIALS[name]["repo"] for name in names})
    actions = []
    for repo in repos:
        info = REPOS[repo]
        clone = root / UPSTREAM_DIR / repo
        if (clone / ".git").exists():
            actions.append(
                f"git -C {rel(root, clone)} pull --ff-only  "
                f"# existing checkout kept, never removed"
            )
        else:
            actions.append(
                f"git clone --depth 1 --no-checkout {info['url']} "
                f"{rel(root, clone)}  # no work-tree checkout: ':' in upstream "
                f"file names is invalid on Windows"
            )
    for name in names:
        spec = MATERIALS[name]
        repo_path = root / UPSTREAM_DIR / spec["repo"]
        dest = root / spec["dest"]
        if spec["status"] == "in-repository":
            actions.append(
                f"verify {rel(root, dest)} against {spec['source_path']} "
                f"(blob ids / sha256, nothing is copied)"
            )
            continue
        if spec["status"] == "absent-upstream":
            hints = ", ".join(spec.get("alternatives", ())) or "none recorded"
            actions.append(
                f"skip {name}: absent upstream at {spec['source_path']}; "
                f"alternatives: {hints}"
            )
            continue
        actions.append(
            f"mkdir -p {rel(root, dest)} && for each file in "
            f"{spec['source_path']}: git -C {repo_path.name} show "
            f"HEAD:<path> > {rel(root, dest)}/<name>"
            f"{'  # all files' if all_files else '  # required files only'}"
        )
    return {"repos": repos, "actions": actions}


def run_git(args, cwd=None):
    """Run git and return (returncode, stdout bytes, stderr text)."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=None if cwd is None else str(cwd),
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        return 1, b"", str(exc)
    return proc.returncode, proc.stdout, proc.stderr.decode("utf-8", "replace").strip()


def git_blob_id(path):
    """Blob id of a working-tree file (no repository or network needed)."""
    code, out, err = run_git(["hash-object", "--", str(path)])
    return out.decode().strip() if code == 0 else f"error: {err}"


def git_head_commit(repo_dir):
    """Pinned/live commit of an upstream checkout, or None when unavailable."""
    code, out, _ = run_git(["-C", str(repo_dir), "rev-parse", "HEAD"])
    return out.decode().strip() if code == 0 else None


def verdict(local_blob, upstream_blob, local_exists, upstream_exists):
    """Classify one file comparison without touching the disk."""
    if not upstream_exists:
        return "LOCAL-ONLY" if local_exists else "UNKNOWN"
    if not local_exists:
        return "MISSING"
    if local_blob and upstream_blob and local_blob == upstream_blob:
        return "IDENTICAL"
    return "DIFF"


def verify_material(root, name):
    """Compare a vendored material directory with its upstream tree."""
    root = Path(root)
    spec = MATERIALS[name]
    dest = root / spec["dest"]
    repo_dir = root / UPSTREAM_DIR / spec["repo"]
    if not dest.is_dir():
        return {"material": name, "verdict": "MISSING-DIR", "rows": []}
    if not (repo_dir / ".git").exists():
        return {"material": name, "verdict": "NO-UPSTREAM", "rows": []}
    code, out, _ = run_git(
        ["-C", str(repo_dir), "ls-tree", "-r", "HEAD", "--", spec["source_path"]]
    )
    upstream = {}
    if code == 0:
        for line in out.decode("utf-8", "replace").splitlines():
            meta, _, path = line.partition("\t")
            parts = meta.split()
            if len(parts) == 3 and parts[1] == "blob":
                upstream[Path(path).name] = (path, parts[2])
    rows = []
    for path in sorted(dest.rglob("*")):
        if not path.is_file():
            continue
        upstream_entry = upstream.get(path.name)
        if upstream_entry is None:
            rows.append({"file": path.name, "verdict": "LOCAL-ONLY",
                         "sha256": sha256_file(path), "upstream_path": None})
            continue
        local_blob = git_blob_id(path)
        rows.append({
            "file": path.name,
            "verdict": verdict(local_blob, upstream_entry[1], True, True),
            "sha256": sha256_file(path),
            "upstream_path": upstream_entry[0],
        })
    local_names = {row["file"] for row in rows}
    for upstream_name, (upstream_path, _oid) in sorted(upstream.items()):
        if upstream_name in local_names:
            continue
        needed = any(required_present([upstream_name], pattern)
                     for pattern in spec["required"])
        rows.append({"file": upstream_name,
                     "verdict": "MISSING" if needed else "UPSTREAM-ONLY",
                     "sha256": None, "upstream_path": upstream_path})
    bad = sum(1 for row in rows if row["verdict"] in {"DIFF", "MISSING"})
    return {
        "material": name,
        "verdict": "OK" if bad == 0 else "MISMATCH",
        "commit": git_head_commit(repo_dir),
        "rows": rows,
    }


def print_verification(report):
    """Human-readable IDENTICAL/DIFF table for one material."""
    print(f"  verify {report['material']}: {report['verdict']} "
          f"(upstream commit {report.get('commit')})")
    if report["verdict"] == "NO-UPSTREAM":
        print("    upstream checkout missing; run with --apply first")
        return
    extra = 0
    for row in report["rows"]:
        if row["verdict"] == "UPSTREAM-ONLY":
            extra += 1
            continue
        digest = "" if row["sha256"] is None else "  sha256=" + row["sha256"][:16]
        print(f"    {row['verdict']:<11} {row['file']}{digest}")
    if extra:
        print(f"    {extra} further upstream file(s) not vendored (not required)")


def clone_or_update(root, repo):
    """Clone the upstream repo once, or fast-forward an existing checkout."""
    root = Path(root)
    info = REPOS[repo]
    clone = root / UPSTREAM_DIR / repo
    if (clone / ".git").exists():
        code, _out, err = run_git(["-C", str(clone), "pull", "--ff-only"])
        print(f"  update {rel(root, clone)}: {'ok' if code == 0 else 'skipped ' + err}")
        return clone
    clone.parent.mkdir(parents=True, exist_ok=True)
    code, _out, err = run_git(
        ["clone", "--depth", "1", "--no-checkout", info["url"], str(clone)]
    )
    if code != 0:
        print(f"  clone {info['url']}: failed: {err}")
        return None
    print(f"  clone {info['url']}: ok -> {rel(root, clone)}")
    return clone


def material_files(clone, spec, all_files):
    """Upstream file names of one material, filtered by required patterns."""
    code, out, _ = run_git(
        ["-C", str(clone), "ls-tree", "-r", "--name-only", "HEAD", "--",
         spec["source_path"]]
    )
    if code != 0:
        return []
    names = []
    for line in out.decode("utf-8", "replace").splitlines():
        base = Path(line).name
        if all_files or any(required_present([base], pat)
                            for pat in spec["required"]):
            names.append((line, base))
    return names


def extract_material(root, name, clone, all_files, max_bytes):
    """Copy one material out of the upstream checkout file by file."""
    root = Path(root)
    spec = MATERIALS[name]
    dest = root / spec["dest"]
    dest.mkdir(parents=True, exist_ok=True)
    copied, skipped = [], []
    for upstream_path, base in material_files(clone, spec, all_files):
        target = dest / base
        code, blob, err = run_git(
            ["-C", str(clone), "show", f"HEAD:{upstream_path}"]
        )
        if code != 0:
            skipped.append({"file": base, "reason": f"git show failed: {err}"})
            continue
        if len(blob) > max_bytes:
            skipped.append({"file": base, "reason": f"{len(blob)} bytes > limit"})
            continue
        if target.exists() and sha256_file(target) == hashlib.sha256(blob).hexdigest():
            skipped.append({"file": base, "reason": "identical file already there"})
            continue
        target.write_bytes(blob)
        copied.append(base)
    return {"copied": copied, "skipped": skipped}


def write_manifest(root, entries, repos):
    """Write ``benchmarks_data/materials/MANIFEST.json`` and return its path."""
    root = Path(root)
    target = root / MATERIALS_DIR / MANIFEST_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "tools/fetch_wannier_data.py",
        "upstream": repos,
        "materials": entries,
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    return target


def manifest_entry(root, name, clone, extra):
    """Assemble one MANIFEST material record (license always present)."""
    root = Path(root)
    spec = MATERIALS[name]
    repo_info = REPOS[spec["repo"]]
    dest = root / spec["dest"]
    present, missing = required_missing(dest, spec["required"])
    target = (root / UPSTREAM_DIR / spec["repo"]) if clone is None else clone
    entry = {
        "status": spec["status"],
        "source_repo": repo_info["url"],
        "source_path": spec["source_path"],
        "upstream_commit": git_head_commit(target),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dest": spec["dest"],
        "required_files": list(spec["required"]),
        "required_present": present,
        "missing_files": missing,
        "license": repo_info["license"],
        "redistribution_note": repo_info["redistribution_note"],
        "note": spec["note"],
    }
    entry.update(extra or {})
    return entry


def print_plan(root, names, all_files, verify_only):
    """Dry-run output: repos, per-material status, planned commands."""
    root = Path(root)
    plan = plan_actions(root, names, all_files)
    mode = "dry-run + verify" if verify_only else "dry-run"
    print(f"fetch_wannier_data: root={root} mode={mode} (no network, no writes)")
    print(f"upstream root: {UPSTREAM_DIR}/<repo>; materials: {MATERIALS_DIR}/<Name>")
    print("upstream repositories:")
    for repo in plan["repos"]:
        clone = root / UPSTREAM_DIR / repo
        state = "existing checkout" if (clone / ".git").exists() else "not cloned"
        print(f"  {repo} -> {REPOS[repo]['url']}  [{state}: "
              f"{rel(root, clone)}]")
    print("plan:")
    for action in plan["actions"]:
        print(f"  $ {action}")
    print("materials:")
    for name in names:
        spec = MATERIALS[name]
        print(f"  [{name}] status={spec['status']} "
              f"repo={spec['repo']} source={spec['source_path']}")
        present, missing = required_missing(root / spec["dest"], spec["required"])
        print(f"    dest={spec['dest']}  required={list(spec['required'])}")
        if spec["status"] == "absent-upstream":
            print(f"    alternatives: {', '.join(spec.get('alternatives', ()))}")
        elif missing:
            print(f"    required not present locally yet: {missing}")
        else:
            print(f"    required present: {present}")
        print(f"    note: {spec['note']}")
    print("note: files are extracted with 'git show HEAD:<path>' per file "
          "(whole-tree checkout fails on Windows for names containing ':').")
    print("nothing was written or downloaded (add --apply to perform the plan).")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Fetch upstream Wannier benchmark data (dry-run by default)."
    )
    parser.add_argument("--root", default=".",
                        help="repository root (default: .)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan only (this is the default)")
    parser.add_argument("--apply", action="store_true",
                        help="perform the plan: clone/pull, extract, write MANIFEST")
    parser.add_argument("--materials", default=None,
                        help="comma separated names, or 'all'/'default' (default)")
    parser.add_argument("--all-files", action="store_true",
                        help="copy every file of a material, not only required ones")
    parser.add_argument("--max-file-mb", type=float, default=5.0,
                        help="skip files above this size (default: 5 MB)")
    parser.add_argument("--verify-existing", action="store_true",
                        help="compare already vendored materials with upstream")
    return parser.parse_args(argv)


def select_materials(choice):
    """Resolve the --materials expression into a name list."""
    if choice is None or choice == "default":
        return [name for name, spec in MATERIALS.items() if spec["default"]]
    if choice == "all":
        return list(MATERIALS)
    names = [part.strip() for part in choice.split(",") if part.strip()]
    unknown = [name for name in names if name not in MATERIALS]
    if unknown:
        raise ValueError(f"unknown material(s): {', '.join(unknown)}")
    return names


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.root).resolve()
    apply_changes = args.apply and not args.dry_run
    try:
        names = select_materials(args.materials)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    if not apply_changes:
        print_plan(root, names, args.all_files, args.verify_existing)
        if args.verify_existing:
            for name in names:
                if MATERIALS[name]["status"] == "in-repository":
                    print_verification(verify_material(root, name))
        return 0
    if shutil.which("git") is None:
        print("git not found on PATH", file=sys.stderr)
        return 2
    entries = {}
    clones = {}
    max_bytes = int(args.max_file_mb * 1024 * 1024)
    for name in names:
        spec = MATERIALS[name]
        print(f"[{name}] status={spec['status']}")
        if spec["status"] == "absent-upstream":
            print(f"  skipped: absent upstream ({spec['source_path']}); "
                  f"alternatives: {', '.join(spec.get('alternatives', ()))}")
            entries[name] = manifest_entry(root, name, None,
                                           {"skipped": "absent-upstream"})
            continue
        repo = spec["repo"]
        if repo not in clones:
            clones[repo] = clone_or_update(root, repo)
        clone = clones[repo]
        if clone is None:
            entries[name] = manifest_entry(root, name, None,
                                           {"skipped": "clone failed"})
            continue
        if spec["status"] == "in-repository":
            report = verify_material(root, name)
            print_verification(report)
            entries[name] = manifest_entry(root, name, clone,
                                           {"verification": report["verdict"],
                                            "verified_files": len(report["rows"])})
            continue
        result = extract_material(root, name, clone, args.all_files, max_bytes)
        _present, missing = required_missing(root / spec["dest"], spec["required"])
        print(f"  copied {len(result['copied'])}, skipped {len(result['skipped'])}, "
              f"missing required {missing}")
        entries[name] = manifest_entry(root, name, clone, result)
    manifest = write_manifest(root, entries, REPOS)
    print(f"manifest: {rel(root, manifest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
