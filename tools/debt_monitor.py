"""Technical-debt monitor for the floquet_soc repository (standard library only).

Scans ``floquet_soc/``, ``tests/``, ``tools/`` and (when present)
``benchmarks_data/`` for Python files and reports maintainability debt in three
severities:

P1  hard maintainability damage
    * duplicated block longer than 15 normalised lines
    * module longer than 900 lines
    * more than 3 error-swallowing broad handlers in one module
P2  structural debt
    * function/method longer than 60 lines
    * class longer than 300 lines
    * module longer than 600 lines
    * duplicated block of 8..15 normalised lines
    * hard-coded absolute path (drive letter or unix home directory)
    * branch/complexity estimate above 15 inside one function
    * bare ``except:`` or ``except Exception:`` that swallows the error
      (no raise/log); narrow handlers with a deliberate fallback are ignored
P3  hygiene
    * todo-class annotation markers in comments
    * ``print(...)`` in library code (``floquet_soc/`` only)
    * module without ``from __future__ import annotations`` (``floquet_soc/``)

A duplicated block is a run of >= 8 stripped, comment-free lines that occurs at
least twice anywhere in the scanned tree; the reported length is the longest
such run.

Exit status is 1 when the P1 count exceeds ``--max-p1`` (default 0), so the tool
can gate a release locally while staying informational in CI.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import re
import sys
import tokenize
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SCAN_DIRS = ("floquet_soc", "tests", "tools", "benchmarks_data")
LIBRARY_DIR = "floquet_soc"
SKIP_DIRS = {
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".ruff_cache",
    "_upstream",
    "node_modules",
    "figures_review",
}

FUNC_MAX_LINES = 60
CLASS_MAX_LINES = 300
MODULE_MAX_LINES = 600
MODULE_P1_LINES = 900
DUP_MIN_LINES = 8
DUP_P1_LINES = 15
COMPLEXITY_MAX = 15
SWALLOW_P1_COUNT = 3

SEVERITY_SCORE = {"P1": 300, "P2": 100, "P3": 10}

# Assembled piecewise so that scanning this file does not report itself.
_UNIX_HOME = "/" + "home" + "/"
ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:\\/])([A-Za-z]" + ":" + r"[\\/]|" + _UNIX_HOME + ")"
)
_MARKER_WORDS = tuple(
    word.upper()
    for word in ("tod" + "o", "fix" + "me", "xx" + "x", "ha" + "ck")
)
MARKER_RE = re.compile(r"\b(" + "|".join(_MARKER_WORDS) + r")\b")
FUTURE_IMPORT = "from __future__ import annotations"
LOG_HINTS = ("log", "warn", "error", "print", "exit", "fail", "notify")


def _warn(message):
    """Report a best-effort failure on stderr (kept out of the JSON payload)."""
    print(f"debt_monitor: warning: {message}", file=sys.stderr)


def add(findings, check, severity, path, line, message, extra=0, detail=None):
    """Append one finding with a sortable score."""
    findings.append(
        {
            "check": check,
            "severity": severity,
            "path": path,
            "line": int(line),
            "message": message,
            "score": SEVERITY_SCORE[severity] + min(99, int(extra)),
            "detail": detail or {},
        }
    )


def iter_py_files(root):
    """Yield scanned ``*.py`` files as (path, repo-relative posix path)."""
    for name in SCAN_DIRS:
        base = root / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
                continue
            yield path, path.relative_to(root).as_posix()


def normalise_source(text):
    """Return [(line_no, stripped_code)] with whitespace and comments removed."""
    comment_col = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                comment_col[tok.start[0]] = tok.start[1]
    except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
        _warn(f"tokenize failed ({exc}); falling back to raw lines")
        comment_col = {}
    out = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        cut = comment_col.get(lineno)
        code = (raw if cut is None else raw[:cut]).strip()
        if code:
            out.append((lineno, code))
    return out


def comment_map(text):
    """Map line number -> comment text (None when tokenising fails)."""
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        return {
            tok.start[0]: tok.string
            for tok in tokens
            if tok.type == tokenize.COMMENT
        }
    except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
        _warn(f"cannot tokenise for the comment scan: {exc}")
        return None


def _code_lines(sequences):
    """Cache the normalised code lines of every scanned module."""
    return {rel: [code for _, code in seq] for rel, seq in sequences.items()}


def _call_name(func):
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _descend(node):
    """Yield descendant nodes, skipping nested function/class bodies."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        cur = stack.pop()
        if isinstance(
            cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue
        yield cur
        stack.extend(ast.iter_child_nodes(cur))


def handler_swallows(handler):
    """True when an except handler neither re-raises nor logs/reports."""
    for node in _descend(handler):
        if isinstance(node, ast.Raise):
            return False
        if isinstance(node, ast.Call):
            name = _call_name(node.func).lower()
            if any(hint in name for hint in LOG_HINTS):
                return False
    return True


def branch_complexity(func):
    """Rough branch count: if/for/while plus each ``and``/``or`` operand."""
    score = 0
    stack = [func]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            score += 1
        elif isinstance(cur, ast.BoolOp):
            score += max(1, len(cur.values) - 1)
        elif cur is not func and isinstance(
            cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        stack.extend(ast.iter_child_nodes(cur))
    return score


def _scan_function(node, rel, findings):
    """Long-function and complexity findings for one def/async def."""
    length = (node.end_lineno or node.lineno) - node.lineno + 1
    if length > FUNC_MAX_LINES:
        add(
            findings,
            "long-function",
            "P2",
            rel,
            node.lineno,
            f"{node.name}() is {length} lines (> {FUNC_MAX_LINES})",
            extra=length - FUNC_MAX_LINES,
            detail={"function": node.name, "length": length},
        )
    score = branch_complexity(node)
    if score > COMPLEXITY_MAX:
        add(
            findings,
            "complexity",
            "P2",
            rel,
            node.lineno,
            f"{node.name}() branch score {score} (> {COMPLEXITY_MAX})",
            extra=score - COMPLEXITY_MAX,
            detail={"function": node.name, "complexity": score},
        )


def _scan_class(node, rel, findings):
    """Long-class finding for one class body."""
    length = (node.end_lineno or node.lineno) - node.lineno + 1
    if length > CLASS_MAX_LINES:
        add(
            findings,
            "long-class",
            "P2",
            rel,
            node.lineno,
            f"class {node.name} is {length} lines (> {CLASS_MAX_LINES})",
            extra=length - CLASS_MAX_LINES,
            detail={"class": node.name, "length": length},
        )


def _except_kind(handler):
    """Readable label for an exception handler clause."""
    if handler.type is None:
        return "bare except:"
    if isinstance(handler.type, ast.Name):
        return f"except {handler.type.id}:"
    return "broad except:"


def _is_broad_handler(handler):
    """True for bare ``except:`` and for ``except Exception``/``BaseException``.

    Narrow handlers that fall back deliberately (``except ValueError``) are out
    of scope: the debt being measured is catching everything and moving on.
    """
    node = handler.type
    if node is None:
        return True
    if isinstance(node, ast.Name):
        return node.id in {"Exception", "BaseException"}
    if isinstance(node, ast.Tuple):
        names = [elt.id for elt in node.elts if isinstance(elt, ast.Name)]
        return any(name in {"Exception", "BaseException"} for name in names)
    return False


def _scan_node(node, rel, findings, prints, swallowers):
    """Dispatch one AST node to the matching single-purpose check."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        _scan_function(node, rel, findings)
    elif isinstance(node, ast.ClassDef):
        _scan_class(node, rel, findings)
    elif (
        isinstance(node, ast.ExceptHandler)
        and _is_broad_handler(node)
        and handler_swallows(node)
    ):
        swallowers.append((node, _except_kind(node)))
    elif (
        rel.startswith(LIBRARY_DIR + "/")
        and isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ):
        prints.append(node.lineno)


def scan_ast(tree, rel, findings, prints):
    """Emit function/class/exception findings; collect print() call lines."""
    swallowers = []
    for node in ast.walk(tree):
        _scan_node(node, rel, findings, prints, swallowers)
    if len(swallowers) > SWALLOW_P1_COUNT:
        add(
            findings,
            "exception-swallowing",
            "P1",
            rel,
            swallowers[0][0].lineno,
            f"{len(swallowers)} error-swallowing handlers "
            f"(> {SWALLOW_P1_COUNT})",
            extra=len(swallowers),
        )
    for node, kind in swallowers:
        add(
            findings,
            "exception-swallowing",
            "P2",
            rel,
            node.lineno,
            f"{kind} swallows the error (no raise/log)",
        )


def _scan_size_and_markers(rel, text, lines, findings):
    """Module size, missing future import, markers and absolute paths."""
    module_len = len(lines)
    if module_len > MODULE_MAX_LINES:
        severity = "P1" if module_len > MODULE_P1_LINES else "P2"
        add(
            findings,
            "module-size",
            severity,
            rel,
            1,
            f"{module_len} lines (> {MODULE_MAX_LINES})",
            extra=module_len - MODULE_MAX_LINES,
            detail={"length": module_len},
        )
    if rel.startswith(LIBRARY_DIR + "/") and FUTURE_IMPORT not in text:
        add(findings, "missing-future-import", "P3", rel, 1,
            f"no '{FUTURE_IMPORT}'")
    comments = comment_map(text)
    for lineno, raw in enumerate(lines, 1):
        # markers are counted in comments only; absolute paths anywhere
        marker_text = raw if comments is None else comments.get(lineno, "")
        for match in MARKER_RE.finditer(marker_text):
            add(findings, "annotation-marker", "P3", rel, lineno,
                f"{match.group(1)} marker in comment")
        for match in ABS_PATH_RE.finditer(raw):
            add(findings, "absolute-path", "P2", rel, lineno,
                f"hard-coded absolute path {match.group(1)!r}")


def scan_file(path, rel, findings, stats):
    """Scan one module: size, line-level markers, then the AST."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        _warn(f"cannot read {rel}: {exc}")
        add(findings, "read-error", "P1", rel, 0, f"cannot read: {exc}")
        return
    lines = text.splitlines()
    stats["files"] += 1
    stats["lines"] += len(lines)
    _scan_size_and_markers(rel, text, lines, findings)
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        _warn(f"cannot parse {rel}:{exc.lineno}: {exc.msg}")
        add(findings, "syntax-error", "P1", rel, exc.lineno or 0,
            f"cannot parse: {exc.msg}")
        return
    prints = []
    scan_ast(tree, rel, findings, prints)
    if prints:
        add(
            findings,
            "print-in-library",
            "P3",
            rel,
            prints[0],
            f"{len(prints)} print() call(s) in library code",
            extra=len(prints),
            detail={"count": len(prints), "lines": prints[:20]},
        )


def find_duplicate_blocks(sequences):
    """Group >= DUP_MIN_LINES normalised lines that occur more than once.

    Longest runs win: every candidate window is extended first, then reported
    in descending length order so overlapping fragments of the same duplicated
    region collapse into a single finding.
    """
    codes = _code_lines(sequences)
    windows = {}
    for rel, seq in sequences.items():
        for start in range(len(seq) - DUP_MIN_LINES + 1):
            key = tuple(code for _, code in seq[start:start + DUP_MIN_LINES])
            windows.setdefault(key, []).append((rel, start))
    candidates = []
    for key, locs in windows.items():
        if len(locs) < 2:
            continue
        first, second = locs[0], locs[1]
        length = DUP_MIN_LINES
        while (
            first[1] + length < len(codes[first[0]])
            and second[1] + length < len(codes[second[0]])
            and codes[first[0]][first[1] + length]
            == codes[second[0]][second[1] + length]
        ):
            length += 1
        candidates.append((length, key, locs))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    blocks = []
    covered = set()
    for length, _key, locs in candidates:
        if locs[0] in covered or locs[1] in covered:
            continue
        for rel, start in locs[:2]:
            for step in range(length):
                covered.add((rel, start + step))
        locations = [
            {
                "path": rel,
                "line": sequences[rel][start][0],
                "end_line": sequences[rel][start + length - 1][0],
            }
            for rel, start in locs[:4]
        ]
        blocks.append({"length": length, "copies": len(locs), "locations": locations})
    blocks.sort(key=lambda item: (-item["length"], item["locations"][0]["path"]))
    return blocks


def collect(root):
    """Run every check under ``root`` and return the report payload."""
    findings = []
    stats = {"files": 0, "lines": 0}
    sequences = {}
    for path, rel in iter_py_files(root):
        sequences[rel] = normalise_source(
            path.read_text(encoding="utf-8", errors="replace")
        )
        scan_file(path, rel, findings, stats)
    for block in find_duplicate_blocks(sequences):
        first = block["locations"][0]
        severity = "P1" if block["length"] > DUP_P1_LINES else "P2"
        add(
            findings,
            "duplicate-block",
            severity,
            first["path"],
            first["line"],
            f"{block['length']} normalised lines duplicated "
            f"in {block['copies']} place(s)",
            extra=block["length"],
            detail=block,
        )
    findings.sort(key=lambda item: (-item["score"], item["path"], item["line"]))
    return {
        "root": str(root),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "thresholds": {
            "function_lines": FUNC_MAX_LINES,
            "class_lines": CLASS_MAX_LINES,
            "module_lines": MODULE_MAX_LINES,
            "module_p1_lines": MODULE_P1_LINES,
            "duplicate_min_lines": DUP_MIN_LINES,
            "duplicate_p1_lines": DUP_P1_LINES,
            "complexity": COMPLEXITY_MAX,
            "swallow_p1_count": SWALLOW_P1_COUNT,
        },
        "summary": summarise(findings, stats),
        "findings": findings,
    }


def summarise(findings, stats):
    """Severity/check counters plus scanned-file statistics."""
    by_severity = Counter(item["severity"] for item in findings)
    by_check = Counter(item["check"] for item in findings)
    return {
        "total": len(findings),
        "by_severity": {"P1": by_severity["P1"], "P2": by_severity["P2"],
                        "P3": by_severity["P3"]},
        "by_check": dict(sorted(by_check.items())),
        "files_scanned": stats["files"],
        "lines_scanned": stats["lines"],
    }


def render_markdown(payload, top):
    """Human-readable report used as the CI artifact."""
    summary = payload["summary"]
    sev = summary["by_severity"]
    out = [
        "# Technical debt report",
        "",
        f"- root: `{payload['root']}`",
        f"- generated: {payload['generated_at']}",
        f"- scanned: {summary['files_scanned']} files, "
        f"{summary['lines_scanned']} lines",
        f"- findings: {summary['total']} "
        f"(P1={sev['P1']}, P2={sev['P2']}, P3={sev['P3']})",
        "",
        "## Counts by check",
        "",
        "| check | count |",
        "|---|---|",
    ]
    for check, count in summary["by_check"].items():
        out.append(f"| {check} | {count} |")
    out += [
        "",
        f"## Top {top} findings",
        "",
        "| severity | check | location | message | score |",
        "|---|---|---|---|---|",
    ]
    for item in payload["findings"][:top]:
        location = f"{item['path']}:{item['line']}"
        out.append(
            f"| {item['severity']} | {item['check']} | `{location}` | "
            f"{item['message']} | {item['score']} |"
        )
    return "\n".join(out) + "\n"


def render_console(payload, top):
    """Short stdout summary: counters, then the highest-scoring findings."""
    summary = payload["summary"]
    sev = summary["by_severity"]
    lines = [
        f"debt_monitor: root={payload['root']} "
        f"files={summary['files_scanned']} lines={summary['lines_scanned']}",
        f"findings={summary['total']} "
        f"(P1={sev['P1']} P2={sev['P2']} P3={sev['P3']})",
        "by check: "
        + ", ".join(f"{k}={v}" for k, v in summary["by_check"].items()),
        f"top {top}:",
    ]
    for item in payload["findings"][:top]:
        lines.append(
            f"  [{item['severity']}] {item['check']:<20} "
            f"{item['path']}:{item['line']}  {item['message']}"
        )
    return "\n".join(lines)


def write_text(path, text):
    """Write ``text`` to ``path``, creating parent directories."""
    target = Path(path)
    if target.parent and str(target.parent):
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Scan the repository for maintainability debt (stdlib only)."
    )
    parser.add_argument("--root", default=".", help="repository root (default: .)")
    parser.add_argument("--json", dest="json_path", default=None,
                        help="write the full report as JSON here")
    parser.add_argument("--md", dest="md_path", default=None,
                        help="write a Markdown summary here")
    parser.add_argument("--max-p1", dest="max_p1", type=int, default=0,
                        help="exit 1 when the P1 count is above this (default: 0)")
    parser.add_argument("--top", type=int, default=10,
                        help="how many findings to show, console and MD")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"debt_monitor: not a directory: {root}", file=sys.stderr)
        return 2
    payload = collect(root)
    if args.json_path:
        write_text(args.json_path,
                   json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    if args.md_path:
        write_text(args.md_path, render_markdown(payload, max(args.top, 0)))
    print(render_console(payload, max(args.top, 0)))
    p1 = payload["summary"]["by_severity"]["P1"]
    return 1 if p1 > args.max_p1 else 0


if __name__ == "__main__":
    raise SystemExit(main())
