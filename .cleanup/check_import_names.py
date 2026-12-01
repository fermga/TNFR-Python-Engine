"""Check that every `from tnfr... import name` in the tree still resolves.

The import graph of the cleanup plan sees module-level imports of modules. It
does not see names served by lazy facades (`tnfr.physics.__getattr__` and the
other `_EXPORT_MODULES` tables), nor imports written inside functions. This
tool parses every maintained Python file, takes each `from tnfr[.x] import a`
and `import tnfr.x.y` statement at any depth, and verifies the module imports
and the name exists on it.

    python -B .cleanup/check_import_names.py

Read-only. Exit status 1 when something does not resolve.
"""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
import warnings
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_PREFIXES = ("docs/assets/", "artifacts/", ".cleanup/", "build/", "site/")


def existing_python() -> list[str]:
    out = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        ],
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8")
    return sorted(
        name
        for name in out.split("\0")
        if name.endswith(".py")
        and not name.startswith(SKIP_PREFIXES)
        and (ROOT / name).is_file()
    )


def package_of(name: str) -> str | None:
    """Dotted package that owns a `src/tnfr` file, for relative imports."""
    if not name.startswith("src/tnfr/"):
        return None
    parts = name[len("src/") : -len(".py")].split("/")
    return ".".join(parts[:-1])


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    warnings.simplefilter("ignore")
    modules: dict[str, object] = {}
    module_errors: dict[str, str] = {}

    def load(dotted: str) -> object | None:
        if dotted in modules:
            return modules[dotted]
        if dotted in module_errors:
            return None
        try:
            modules[dotted] = importlib.import_module(dotted)
        except BaseException as exc:  # noqa: BLE001 - report every failure kind
            module_errors[dotted] = f"{type(exc).__name__}: {exc}"
            return None
        return modules[dotted]

    problems: dict[str, list[str]] = defaultdict(list)
    optional: dict[str, list[str]] = defaultdict(list)
    checked = 0
    for name in existing_python():
        try:
            tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError) as exc:
            problems[name].append(f"cannot parse: {exc}")
            continue
        package = package_of(name)
        guarded: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Try) and any(
                handler.type is None
                or "ImportError" in ast.unparse(handler.type)
                or "ModuleNotFoundError" in ast.unparse(handler.type)
                or "Exception" in ast.unparse(handler.type)
                for handler in node.handlers
            ):
                for child in node.body:
                    for inner in ast.walk(child):
                        guarded.add(id(inner))
        for node in ast.walk(tree):
            targets: list[tuple[str, str | None]] = []
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    if package is None:
                        continue
                    base = package.split(".")
                    if node.level > 1:
                        base = base[: len(base) - (node.level - 1)]
                    dotted = ".".join(base + ([node.module] if node.module else []))
                else:
                    dotted = node.module or ""
                if not (dotted == "tnfr" or dotted.startswith("tnfr.")):
                    continue
                targets = [(dotted, alias.name) for alias in node.names]
            elif isinstance(node, ast.Import):
                targets = [
                    (alias.name, None)
                    for alias in node.names
                    if alias.name == "tnfr" or alias.name.startswith("tnfr.")
                ]
            for dotted, attribute in targets:
                checked += 1
                sink = optional if id(node) in guarded else problems
                module = load(dotted)
                if module is None:
                    sink[name].append(
                        f"{node.lineno}: module {dotted} -> {module_errors[dotted]}"
                    )
                    continue
                if attribute is None or attribute == "*":
                    continue
                if hasattr(module, attribute):
                    continue
                if load(f"{dotted}.{attribute}") is not None:
                    continue
                sink[name].append(f"{node.lineno}: {dotted} has no name {attribute}")

    print(f"import statements checked: {checked}")
    print(f"unresolved: {sum(map(len, problems.values()))} in {len(problems)} files")
    for name in sorted(problems):
        print(name)
        for row in problems[name]:
            print("  " + row)
    print(
        f"unresolved inside try/except ImportError (optional): "
        f"{sum(map(len, optional.values()))} in {len(optional)} files"
    )
    for name in sorted(optional):
        print(name)
        for row in optional[name]:
            print("  " + row)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
