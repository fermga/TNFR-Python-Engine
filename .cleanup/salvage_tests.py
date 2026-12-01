"""Salvage mixed tests retired in step A2 (CLEANUP_PLAN.md, step A4).

A test file was retired when it imported any retired module. Some of those
files mostly cover kept engine modules. This tool finds them, and with
--apply restores them from the backup ref with the retired parts removed:
imports that no longer resolve and every top-level definition that depends on
them (transitively).

Usage (from the repository root):
    python -B .cleanup/salvage_tests.py            # report candidates
    python -B .cleanup/salvage_tests.py --apply    # restore and prune them
"""

import ast
import importlib
import json
import os
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
BACKUP = "refs/backup/pre-second-cleanup-20261201"
TOPICAL = re.compile(
    r"sine|organized|localized|mixed|_c\d|c6_|variational|gauge|riemann|arithmetic|prime|zeta|padic|adelic|emergent"
    r"|interface|phase_gate_demo|particle|symplectic|weighted_star|replica|collective_pressure|receiver|electrical"
    r"|weak_contact|pulse|residue|finite_field|trace_collision|crt_|nbody|classical|parallel|sparse|multiscale|fft"
    r"|cookbook|sequence_plotter|optional_app|factoriz|primality"
)
LOCAL_ROOTS = ("tnfr", "tests", "benchmarks", "examples", "scripts")


def show(path):
    return subprocess.run(["git", "show", f"{BACKUP}:{path}"], capture_output=True, check=True).stdout


def resolves(module, name=None):
    try:
        mod = importlib.import_module(module)
    except BaseException:  # noqa: BLE001
        return False
    if name is None or name == "*":
        return True
    if hasattr(mod, name):
        return True
    try:
        importlib.import_module(f"{module}.{name}")
        return True
    except BaseException:  # noqa: BLE001
        return False


def names_used(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def bound_names(stmt):
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {stmt.name}
    if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        return {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    return set()


def analyse(path, source):
    tree = ast.parse(source)
    package = ".".join(pathlib.PurePosixPath(path).parts[:-1])
    bad, drop_import_nodes, partial = set(), [], {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            dead = [a for a in node.names if a.name.split(".")[0] in LOCAL_ROOTS and not resolves(a.name)]
            for a in dead:
                bad.add((a.asname or a.name).split(".")[0])
            if dead:
                partial[node] = [a for a in node.names if a not in dead]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                up = package.split(".")
                up = up[: len(up) - (node.level - 1)]
                module = ".".join([*up, module] if module else up)
            if module.split(".")[0] not in LOCAL_ROOTS:
                continue
            dead = [a for a in node.names if not resolves(module, a.name)]
            for a in dead:
                bad.add(a.asname or a.name)
            if dead:
                partial[node] = [a for a in node.names if a not in dead]
    if not bad:
        return None
    # transitive closure over top-level statements
    top = [s for s in tree.body if not isinstance(s, (ast.Import, ast.ImportFrom))]
    affected = set()
    changed = True
    while changed:
        changed = False
        for stmt in top:
            if id(stmt) in affected:
                continue
            if names_used(stmt) & bad:
                affected.add(id(stmt))
                new = bound_names(stmt) - bad
                if new or True:
                    bad |= bound_names(stmt)
                changed = True
    def is_test(stmt):
        return isinstance(stmt, (ast.FunctionDef, ast.ClassDef)) and stmt.name.lower().startswith("test")
    tests = [s for s in top if is_test(s)]
    kept_tests = [s for s in tests if id(s) not in affected]
    return dict(tree=tree, top=top, affected=affected, partial=partial, tests=len(tests), kept=len(kept_tests), bad=bad)


def prune(source, info):
    lines = source.split("\n")
    kill = set()

    def span(node):
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        return range(start - 1, node.end_lineno)

    for stmt in info["top"]:
        if id(stmt) in info["affected"]:
            kill.update(span(stmt))
    replacements = {}
    for node, remaining in info["partial"].items():
        indent = " " * node.col_offset
        if not remaining:
            # an import inside a kept function body would leave an empty block: only drop top-level ones safely
            replacements[node.lineno - 1] = (node.end_lineno, None if node.col_offset == 0 else f"{indent}pass")
            continue
        if isinstance(node, ast.Import):
            text = "import " + ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in remaining)
        else:
            module = "." * node.level + (node.module or "")
            text = f"from {module} import " + ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in remaining)
        replacements[node.lineno - 1] = (node.end_lineno, indent + text)
    out, i = [], 0
    while i < len(lines):
        if i in kill:
            i += 1
            continue
        if i in replacements:
            end, text = replacements[i]
            if text is not None:
                out.append(text)
            i = end
            continue
        out.append(lines[i])
        i += 1
    text = "\n".join(out)
    # drop imports that nothing references any more
    tree = ast.parse(text)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
    }
    lines = text.split("\n")
    kill, replacements = set(), {}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) and not (isinstance(node, ast.ImportFrom) and node.module == "__future__"):
            alive = [a for a in node.names if (a.asname or a.name).split(".")[0] in used or a.name == "*"]
            if len(alive) == len(node.names):
                continue
            if not alive:
                kill.update(range(node.lineno - 1, node.end_lineno))
            elif isinstance(node, ast.ImportFrom):
                module = "." * node.level + (node.module or "")
                replacements[node.lineno - 1] = (
                    node.end_lineno,
                    f"from {module} import " + ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in alive),
                )
            else:
                replacements[node.lineno - 1] = (
                    node.end_lineno,
                    "import " + ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in alive),
                )
    out, i = [], 0
    while i < len(lines):
        if i in kill:
            i += 1
            continue
        if i in replacements:
            end, new = replacements[i]
            out.append(new)
            i = end
            continue
        out.append(lines[i])
        i += 1
    text = "\n".join(out)
    ast.parse(text)
    return text


def main():
    sys.path[:0] = ["src", "."]
    retired = [p for p in (HERE / "retired_paths.txt").read_text(encoding="utf-8").split() if p.startswith("tests/") and p.endswith(".py")]
    candidates = []
    for path in sorted(retired):
        name = os.path.basename(path)
        if not name.startswith("test_") or TOPICAL.search(name) or os.path.exists(path):
            continue
        raw = show(path)
        source = raw.decode("utf-8").replace("\r\n", "\n")
        try:
            info = analyse(path, source)
        except SyntaxError:
            continue
        if info is None or info["kept"] < 3 or info["kept"] * 2 < info["tests"]:
            continue
        candidates.append((path, info, source, b"\r\n" in raw))
    print(f"{len(candidates)} mixed test files can be restored with their retired parts removed")
    for path, info, _, _ in candidates:
        print(f"  {path[len('tests/'):]}: keeps {info['kept']} of {info['tests']}")
    if "--apply" not in sys.argv:
        return
    restored = []
    for path, info, source, crlf in candidates:
        try:
            text = prune(source, info)
        except SyntaxError as error:
            print("  cannot prune", path, error)
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\r\n" if crlf else "\n") as handle:
            handle.write(text)
        restored.append(path)
    (HERE / "salvaged_tests.txt").write_text("\n".join(restored) + "\n", encoding="utf-8")
    # they are no longer retired
    keep = [p for p in (HERE / "retired_paths.txt").read_text(encoding="utf-8").split() if p not in set(restored)]
    (HERE / "retired_paths.txt").write_text("\n".join(keep) + "\n", encoding="utf-8")
    print(f"restored {len(restored)} files; listed in .cleanup/salvaged_tests.txt")


if __name__ == "__main__":
    main()
