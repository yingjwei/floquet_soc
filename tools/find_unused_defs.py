# -*- coding: utf-8 -*-
"""Report module-level functions/classes that are never referenced elsewhere.

Name-based and conservative: a definition counts as used if its name appears in
any other file of the package, in the tests, in tools/, or in a string (CLI
dispatch tables use strings).  Output is reviewed by a human; nothing is deleted
automatically.
"""
from __future__ import annotations

import ast
import os
import re

ROOTS = ["floquet_soc", "tests", "tools"]
SKIP = {"__init__.py", "__main__.py"}


def collect_defs():
    defs = []
    for root in ROOTS:
        for dirpath, dirnames, files in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in
                           {"__pycache__", ".pytest_cache"}]
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dirpath, fn)
                try:
                    tree = ast.parse(open(path, encoding="utf-8").read())
                except SyntaxError as exc:
                    print(f"  !! syntax error {path}: {exc}")
                    continue
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                         ast.ClassDef)):
                        defs.append((path, node.name, node.lineno,
                                     getattr(node, "end_lineno", node.lineno)))
    return defs


def all_source_text():
    chunks = {}
    for root in ROOTS:
        for dirpath, dirnames, files in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in
                           {"__pycache__", ".pytest_cache"}]
            for fn in files:
                if fn.endswith(".py"):
                    p = os.path.join(dirpath, fn)
                    chunks[p] = open(p, encoding="utf-8").read()
    return chunks


def main():
    defs = collect_defs()
    src = all_source_text()
    unused = []
    for path, name, start, end in defs:
        if os.path.basename(path) in SKIP:
            continue
        if name.startswith("__"):
            continue
        pat = re.compile(r"\b" + re.escape(name) + r"\b")
        hits = 0
        for p, text in src.items():
            if p == path:
                # count references outside the definition itself
                lines = text.splitlines()
                body = "\n".join(lines[:start - 1] + lines[end:])
                if pat.search(body):
                    hits += 1
                continue
            if pat.search(text):
                hits += 1
        if hits == 0:
            unused.append((path, name, start))
    print(f"{len(defs)} top-level defs scanned; {len(unused)} unreferenced:\n")
    for path, name, line in sorted(unused):
        print(f"  {path}:{line}  {name}")


if __name__ == "__main__":
    main()
