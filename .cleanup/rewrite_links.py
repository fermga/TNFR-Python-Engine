"""Step C3 of CLEANUP_PLAN.md: turn links to retired files into permalinks.

Usage (from the repository root):
    python -B .cleanup/rewrite_links.py            # report only
    python -B .cleanup/rewrite_links.py --apply

A link is rewritten when its target no longer exists in the working tree (or is
one of the generated compatibility stubs) and the path exists at the recovery
commit. Line endings are preserved. Frozen and generated files are skipped.
"""

import collections
import os
import pathlib
import re
import subprocess
import sys

COMMIT = "4160b01ccd293ff710b42ac6c50017b49211db22"
REPO = "https://github.com/fermga/TNFR-Python-Engine"
ALIAS_TARGETS = {
    "theory/PHYSICAL_REGIME_CORRESPONDENCES.md",
    "theory/nodal/SINE_COLLECTIVE_PRESSURE_HANDOFF.md",
    "theory/nodal/SINE_CONSTITUTIVE_INFORMATION.md",
    "theory/nodal/SINE_PRESSURE_COMPLETION.md",
}
SKIP_FILES = {
    "theory/nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md",
    "theory/README.md",
    "CLEANUP_PLAN.md",
    ".github/agents/my-agent.md",
} | ALIAS_TARGETS
SKIP_PREFIXES = ("artifacts/", "docs/assets/", "theory/research/archive/", ".cleanup/", "build/", "site/", "tmp/", "publish/")
INLINE = re.compile(r"(\]\()(<[^>]+>|[^)\s]+)((?:\s+\"[^\"]*\")?\))")
REFERENCE = re.compile(r"^(\s{0,3}\[[^\]]+\]:\s*)(\S+)(.*)$")


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout.decode("utf-8")


def main():
    apply = "--apply" in sys.argv
    head_files = set(git("ls-tree", "-r", "--name-only", "-z", COMMIT).split("\0")) - {""}
    head_dirs = set()
    for f in head_files:
        parts = f.split("/")
        for i in range(1, len(parts)):
            head_dirs.add("/".join(parts[:i]))
    files = [f for f in git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "*.md").split("\0") if f and os.path.isfile(f)]
    files = [f for f in files if f not in SKIP_FILES and not f.startswith(SKIP_PREFIXES)]
    stats, unresolved = collections.Counter(), collections.defaultdict(set)

    def convert(source, target):
        """Return the permalink for a retired target, or None to leave it."""
        if target.startswith("<") and target.endswith(">"):
            target = target[1:-1]
        for kind in ("blob", "tree"):
            prefix = f"{REPO}/{kind}/main/"
            if target.startswith(prefix):
                path, _, anchor = target[len(prefix) :].partition("#")
                if (os.path.exists(path) and path not in ALIAS_TARGETS) or not path:
                    return None
                if path in head_files:
                    return f"{REPO}/blob/{COMMIT}/{path}" + (f"#{anchor}" if anchor else "")
                if path.rstrip("/") in head_dirs:
                    return f"{REPO}/tree/{COMMIT}/{path.rstrip('/')}"
                unresolved[source].add(target)
                return None
        if "://" in target or target.startswith(("#", "mailto:")):
            return None
        raw, _, anchor = target.partition("#")
        if not raw:
            return None
        path = os.path.normpath(os.path.join(os.path.dirname(source), raw)).replace("\\", "/")
        if path.startswith(".."):
            return None
        if os.path.exists(path) and path not in ALIAS_TARGETS:
            return None
        if path in head_files:
            return f"{REPO}/blob/{COMMIT}/{path}" + (f"#{anchor}" if anchor else "")
        if path.rstrip("/") in head_dirs:
            return f"{REPO}/tree/{COMMIT}/{path.rstrip('/')}"
        unresolved[source].add(target)
        return None

    for source in sorted(files):
        raw = pathlib.Path(source).read_bytes()
        eol = "\r\n" if b"\r\n" in raw else "\n"
        lines = raw.decode("utf-8").split(eol)
        count = 0
        fenced = False
        for index, line in enumerate(lines):
            if line.lstrip().startswith("```"):
                fenced = not fenced
                continue
            if fenced:
                continue

            def inline(match):
                nonlocal count
                new = convert(source, match.group(2))
                if new is None:
                    return match.group(0)
                count += 1
                return match.group(1) + new + match.group(3)

            new_line = INLINE.sub(inline, line)
            reference = REFERENCE.match(new_line)
            if reference:
                new = convert(source, reference.group(2))
                if new is not None:
                    count += 1
                    new_line = reference.group(1) + new + reference.group(3)
            lines[index] = new_line
        if count:
            stats[source] = count
            if apply:
                pathlib.Path(source).write_bytes(eol.join(lines).encode("utf-8"))
    print(f"{'rewrote' if apply else 'would rewrite'} {sum(stats.values())} links in {len(stats)} files")
    for source, count in stats.most_common(45):
        print(f"  {count:5d} {source}")
    if unresolved:
        print("links to missing targets that are not at the recovery commit:")
        for source, targets in sorted(unresolved.items()):
            print(f"  {source}: {sorted(targets)[:6]}")


if __name__ == "__main__":
    main()
