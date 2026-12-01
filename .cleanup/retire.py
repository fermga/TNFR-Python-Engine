"""Step A2/A5 of CLEANUP_PLAN.md: delete the retired files of the frozen plan.

Usage (from the repository root):
    python -B .cleanup/retire.py python            # dry run, step A2
    python -B .cleanup/retire.py python --apply
    python -B .cleanup/retire.py chapters --apply  # step A5

Only tracked files are deleted (plus bytecode caches left behind). Every
removed path is appended to .cleanup/retired_paths.txt.
"""

import collections
import json
import os
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
PYTHON_AREAS = ("src/", "tests/", "benchmarks/", "examples/", "applications/", "scripts/")
WHOLE = (
    "src/tnfr/riemann",
    "src/tnfr/factorization",
    "src/tnfr/primality",
    "src/tnfr/parallel",
    "src/tnfr/sparse",
    "src/tnfr/multiscale",
    "src/tnfr/visualization",
    "src/tnfr/services",
    "src/tnfr/recipes",
    "src/core",
    "src/tetrad_evaluator.py",
    "applications",
    "tests/parallel",
    "examples/03_riemann_zeta",
    "examples/04_riemann_L_twisted",
    "examples/05_type_hygiene",
    "examples/07_number_theory",
    "examples/10_applications",
)
EXTRA_DOCS = ("TNFR_lineas_de_investigacion.txt",)


def tracked(*patterns):
    out = subprocess.run(["git", "ls-files", "-z", *patterns], capture_output=True, check=True).stdout.decode()
    return [f for f in out.split("\0") if f]


def main():
    mode = sys.argv[1]
    apply = "--apply" in sys.argv
    plan = json.load(open(HERE / "plan.json", encoding="utf-8"))
    keep = set(plan["src_keep"]) | set(plan["other_keep"]) | set(plan["keep_chapters"])
    all_tracked = set(tracked())
    if mode == "python":
        doomed = {f for f in plan["src_retire"] + plan["other_retire"] if f.startswith(PYTHON_AREAS)}
        for entry in WHOLE:
            doomed |= {f for f in all_tracked if f == entry or f.startswith(entry + "/")}
        # kept-by-import tests that load a retired instrument by file name (frozen in step A1)
        bound = set((HERE / "path_bound_tests.txt").read_text(encoding="utf-8").split())
        doomed |= bound
        keep -= bound
        # stubs that belong to a retired module
        doomed |= {f + "i" for f in list(doomed) if f.endswith(".py") and f + "i" in all_tracked}
    elif mode == "chapters":
        doomed = set(plan["retire_chapters"]) | set(EXTRA_DOCS)
        doomed |= {f for f in all_tracked if f.startswith(("docs/contracts/relational/SINE_", "docs/guides/relational/SINE_"))}
    else:
        raise SystemExit("mode must be 'python' or 'chapters'")

    clash = sorted(doomed & keep)
    if clash:
        raise SystemExit(f"refusing: {len(clash)} kept files are in the deletion set, e.g. {clash[:8]}")
    present = sorted(f for f in doomed if os.path.isfile(f))
    untracked = sorted(f for f in present if f not in all_tracked)
    by_area = collections.Counter(f.split("/")[0] if f.count("/") < 2 or not f.startswith("src/") else "/".join(f.split("/")[:2]) for f in present)
    non_python = sorted(f for f in present if not f.endswith((".py", ".pyi", ".md")))
    print(f"mode {mode}: {len(present)} files to delete ({len(untracked)} not tracked)")
    for area, count in sorted(by_area.items()):
        print(f"  {area:34s} {count:5d}")
    print("non-python, non-markdown files:", len(non_python))
    for f in non_python[:40]:
        print("   ", f)
    if untracked:
        print("NOT TRACKED (no permalink at HEAD):", untracked[:20])
    if not apply:
        print("dry run; pass --apply to delete")
        return

    size = 0
    for f in present:
        size += os.path.getsize(f)
        os.remove(f)
    with open(HERE / "retired_paths.txt", "a", encoding="utf-8", newline="\n") as log:
        for f in present:
            log.write(f + "\n")
    # remove bytecode caches and directories that no longer hold anything
    removed_dirs = 0
    roots = sorted({f.split("/")[0] for f in present if "/" in f})
    for root in roots:
        for directory, dirnames, filenames in os.walk(root, topdown=False):
            path = pathlib.Path(directory)
            if path.name == "__pycache__":
                parent_sources = [p for p in path.parent.iterdir() if p.is_file()]
                stems = {p.stem for p in parent_sources if p.suffix == ".py"}
                for cached in path.iterdir():
                    if cached.name.split(".")[0] not in stems:
                        cached.unlink()
            if not any(path.iterdir()):
                path.rmdir()
                removed_dirs += 1
    print(f"deleted {len(present)} files, {size / 1e6:.1f} MB; removed {removed_dirs} empty directories")
    missing = sorted(f for f in keep if not os.path.isfile(f))
    print("kept files missing after deletion:", missing[:10] if missing else "none")


if __name__ == "__main__":
    main()
