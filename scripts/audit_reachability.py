#!/usr/bin/env python3
"""Find code that is implemented, unit-tested, and never actually called.

This failure mode has bitten this project three times -- ``BuildCache`` was
written, tested, documented as "builds resume", and never invoked by
``build_corpus``; ``apply_qat`` set a flag nothing read; ``reduce_scatter_grads``
had no caller while the docs described the communication saving it provided.  In
every case the unit tests passed, so the suite was no help: a component tested in
isolation is tested exactly as hard whether or not anything uses it.

The check is a reachability walk over the import graph.  Roots are the entry
points a user actually invokes -- the CLI and the scripts -- and anything not
reachable from them is reported.  Test files are deliberately *not* roots; being
imported only by a test is the condition being detected, not a defence against it.

    python3 scripts/audit_reachability.py            # human-readable
    python3 scripts/audit_reachability.py --json     # for a test to assert on

Exit status is 1 when something unreachable is found, so this is usable in CI.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "kimi3"


def module_name(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def imports_of(path: Path, own: str) -> set[str]:
    """Modules imported by ``path``, resolved to dotted names inside the package.

    Relative imports are resolved against the importing module, so a package that
    wires itself together with ``from .store import ...`` is not mistaken for a
    set of unconnected files.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return set()

    pkg = own.rsplit(".", 1)[0] if "." in own else own
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith(PACKAGE):
                    found.add(a.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:                      # relative: .x / ..x
                base = pkg.split(".")
                up = node.level - 1
                base = base[: len(base) - up] if up else base
                prefix = ".".join(base)
                mod = f"{prefix}.{node.module}" if node.module else prefix
            else:
                mod = node.module or ""
            if not mod.startswith(PACKAGE):
                continue
            found.add(mod)
            # ``from pkg.sub import name`` may name a *module*, not an attribute.
            found.update(f"{mod}.{a.name}" for a in node.names)
    return found


def build_graph() -> tuple[dict[str, set[str]], dict[str, Path]]:
    graph: dict[str, set[str]] = {}
    paths: dict[str, Path] = {}
    for path in sorted(ROOT.glob(f"{PACKAGE}/**/*.py")):
        name = module_name(path)
        paths[name] = path
        graph[name] = imports_of(path, name)
    for folder in ("scripts", "demos"):
        for path in sorted(ROOT.glob(f"{folder}/*.py")):
            name = f"{folder}.{path.stem}"
            paths[name] = path
            graph[name] = imports_of(path, PACKAGE)
    return graph, paths


def reachable(graph: dict[str, set[str]], roots: list[str]) -> set[str]:
    seen: set[str] = set()
    stack = [r for r in roots if r in graph]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for dep in graph.get(cur, ()):
            if dep in graph and dep not in seen:
                stack.append(dep)
            # A package import reaches its ``__init__``, which may re-export.
            parent = dep.rsplit(".", 1)[0]
            if parent in graph and parent not in seen:
                stack.append(parent)
    return seen


def audit() -> dict:
    graph, paths = build_graph()
    roots = [n for n in graph if n.startswith(("scripts.", "demos."))] + [
        "kimi3.train.pretrain",   # the only entry point that trains anything
    ]
    live = reachable(graph, roots)
    dead = sorted(n for n in graph if n not in live and not n.endswith("__init__"))
    return {
        "roots": sorted(roots),
        "modules": len(graph),
        "reachable": len(live),
        "unreachable": [
            {"module": n, "path": str(paths[n].relative_to(ROOT))} for n in dead
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--report-only",
        action="store_true",
        help="print the findings but exit 0; the pin lives in "
             "tests/test_reachability.py, which fails on anything not listed there",
    )
    args = ap.parse_args()

    report = audit()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{report['reachable']}/{report['modules']} modules reachable from "
              f"{len(report['roots'])} entry points")
        if report["unreachable"]:
            print("\nunreachable from any entry point "
                  "(implemented, possibly tested, never called):")
            for item in report["unreachable"]:
                print(f"  {item['path']}")
        else:
            print("no unreachable modules")
    if args.report_only:
        return 0
    return 1 if report["unreachable"] else 0


if __name__ == "__main__":
    sys.exit(main())
