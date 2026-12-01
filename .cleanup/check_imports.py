"""Step A3 helper of CLEANUP_PLAN.md: find references to retired modules.

Usage (from the repository root): python -B .cleanup/check_imports.py [--runtime]

Static part: imports and string literals in remaining Python files that name a
module listed in .cleanup/retired_paths.txt. Runtime part (--runtime): import
every module under src/tnfr and report failures.
"""

import ast
import collections
import importlib
import os
import pathlib
import pkgutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
AREAS = ("src", "tests", "benchmarks", "examples", "scripts")


def module_name(path):
    parts = list(pathlib.PurePosixPath(path).parts)
    if parts[0] == "src":
        parts = parts[1:]
    parts[-1] = parts[-1].rsplit(".", 1)[0]
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def main():
    retired = [p for p in (HERE / "retired_paths.txt").read_text(encoding="utf-8").split() if p.endswith(".py")]
    retired_modules = {module_name(p) for p in retired}
    existing = set()
    files = []
    for area in AREAS:
        for directory, dirnames, filenames in os.walk(area):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for name in filenames:
                if name.endswith(".py"):
                    path = os.path.join(directory, name).replace("\\", "/")
                    files.append(path)
                    existing.add(module_name(path))
    retired_modules -= existing
    retired_last = collections.defaultdict(set)
    for module in retired_modules:
        retired_last[module.rsplit(".", 1)[-1]].add(module)

    findings = collections.defaultdict(list)
    for path in sorted(files):
        module = module_name(path)
        package = module if path.endswith("__init__.py") else module.rpartition(".")[0]
        try:
            tree = ast.parse(open(path, encoding="utf-8").read())
        except SyntaxError as error:
            findings[path].append((error.lineno or 0, f"SYNTAX {error.msg}"))
            continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    up = package.split(".") if package else []
                    if node.level > 1:
                        up = up[: len(up) - (node.level - 1)]
                    base = ".".join([*up, base] if base else up)
                names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                if value in retired_modules:
                    findings[path].append((node.lineno, f"string {value!r}"))
                elif value.startswith(".") and value.count(".") == 1 and value[1:] in retired_last:
                    candidate = f"{package}.{value[1:]}"
                    if candidate in retired_modules:
                        findings[path].append((node.lineno, f"string {value!r}"))
                continue
            for name in names:
                if name in retired_modules:
                    findings[path].append((node.lineno, f"import {name}"))
    total = sum(len(v) for v in findings.values())
    print(f"static: {total} references to retired modules in {len(findings)} files")
    by_area = collections.Counter(path.split("/")[0] for path in findings)
    print("  files by area:", dict(by_area))
    for path, items in sorted(findings.items()):
        if path.startswith("src/") or "--all" in sys.argv:
            shown = ", ".join(f"{line}:{what.split()[-1].split('.')[-1].strip(chr(39))}" for line, what in sorted(set(items))[:12])
            print(f"  {path} [{len(items)}] {shown}")
    (HERE / "stale_references.txt").write_text(
        "\n".join(f"{path}:{line}: {what}" for path, items in sorted(findings.items()) for line, what in sorted(set(items))) + "\n",
        encoding="utf-8",
    )

    if "--runtime" in sys.argv:
        sys.path.insert(0, "src")
        import tnfr

        failures = []
        for info in pkgutil.walk_packages(tnfr.__path__, "tnfr."):
            try:
                importlib.import_module(info.name)
            except BaseException as error:  # noqa: BLE001 - report every failure kind
                failures.append((info.name, f"{type(error).__name__}: {str(error).splitlines()[0][:140] if str(error) else ''}"))
        print(f"runtime: {len(failures)} modules fail to import")
        for name, error in failures:
            print(f"  {name}: {error}")


if __name__ == "__main__":
    main()
