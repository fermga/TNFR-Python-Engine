"""Steps C3-C5 helpers of CLEANUP_PLAN.md: structural pruning before permalinks.

Usage (from the repository root):
    python -B .cleanup/prune_docs.py directories [--apply]
    python -B .cleanup/prune_docs.py glossary [--apply]

directories: removes anchor-alias entries ('- <a id="x"></a>[..](owner#x)')
whose owner is retired, rows of 'Chapters and scope' tables whose links are
all retired, and redirects links that used those alias anchors to the
permalink of the retired owner.

glossary: removes concept cards whose owner, evidence, implementation or
tests are entirely retired, drops retired links from the remaining cards and
repairs dependencies.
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
ENTRY = re.compile(r'^\s*- <a id="([^"]+)"></a>\[.*\]\(([^)\s]+)\)\s*$')
LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+)\)")
SEPARATOR = re.compile(r"^\|\s*:?-{3,}")


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout.decode("utf-8")


def scope():
    files = [f for f in git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "*.md").split("\0") if f and os.path.isfile(f)]
    return sorted(f for f in files if f not in SKIP_FILES and not f.startswith(SKIP_PREFIXES))


def resolve(source, target):
    """Return (path, anchor) for a local link target, or None for external ones."""
    main = f"{REPO}/blob/main/"
    if target.startswith(main):
        path, _, anchor = target[len(main) :].partition("#")
        return path, anchor
    if "://" in target or target.startswith("mailto:"):
        return None
    raw, _, anchor = target.partition("#")
    if not raw:
        return source, anchor
    path = os.path.normpath(os.path.join(os.path.dirname(source), raw)).replace("\\", "/")
    return (path, anchor) if not path.startswith("..") else None


def is_dead(path):
    return (not os.path.exists(path)) or path in ALIAS_TARGETS


def permalink(path, anchor):
    return f"{REPO}/blob/{COMMIT}/{path}" + (f"#{anchor}" if anchor else "")


def read(path):
    raw = pathlib.Path(path).read_bytes()
    eol = "\r\n" if b"\r\n" in raw else "\n"
    return raw.decode("utf-8").split(eol), eol


def write(path, lines, eol):
    pathlib.Path(path).write_bytes(eol.join(lines).encode("utf-8"))


def directories(apply):
    files = scope()
    content = {f: read(f) for f in files}
    alias = {}  # (file, anchor) -> permalink
    entries = {}  # (file, line index) -> (anchor, resolved)
    for source, (lines, _) in content.items():
        for index, line in enumerate(lines):
            match = ENTRY.match(line)
            if match:
                resolved = resolve(source, match.group(2))
                if resolved:
                    entries[(source, index)] = (match.group(1), resolved)
    changed = True
    while changed:
        changed = False
        for (source, index), (anchor, (path, target_anchor)) in entries.items():
            if (source, anchor) in alias:
                continue
            if path != source and is_dead(path):
                alias[(source, anchor)] = permalink(path, target_anchor)
                changed = True
            elif (path, target_anchor) in alias and (path, target_anchor) != (source, anchor):
                alias[(source, anchor)] = alias[(path, target_anchor)]
                changed = True
    removed_entries = collections.Counter()
    removed_rows = collections.Counter()
    redirected = collections.Counter()
    removed_sections = []
    for source, (lines, eol) in content.items():
        keep = [True] * len(lines)
        for index, line in enumerate(lines):
            match = ENTRY.match(line)
            if match and (source, match.group(1)) in alias:
                keep[index] = False
                removed_entries[source] += 1
                if index + 1 < len(lines) and lines[index + 1].strip() == "":
                    keep[index + 1] = False
        # 'Chapters and scope' tables: rows whose local links are all retired
        in_scope_table = False
        for index, line in enumerate(lines):
            if re.match(r"^#{1,6} ", line):
                in_scope_table = line.strip().lower().endswith("chapters and scope")
                continue
            if in_scope_table and line.startswith("|") and not SEPARATOR.match(line):
                if index + 1 < len(lines) and SEPARATOR.match(lines[index + 1]):
                    continue
                targets = [resolve(source, t) for _, t in LINK.findall(line)]
                targets = [t for t in targets if t]
                if targets and all(is_dead(path) for path, _ in targets):
                    keep[index] = False
                    removed_rows[source] += 1
        out = [line for line, k in zip(lines, keep) if k]

        def redirect(match):
            resolved = resolve(source, match.group(2))
            if resolved and resolved in alias:
                redirected[source] += 1
                return f"[{match.group(1)}]({alias[resolved]})"
            return match.group(0)

        out = [line if ENTRY.match(line) else LINK.sub(redirect, line) for line in out]
        # drop a directory section left without entries, and tables left without rows
        index = 0
        while index < len(out):
            if out[index].startswith("|") and index + 1 < len(out) and SEPARATOR.match(out[index + 1]):
                if index + 2 >= len(out) or not out[index + 2].startswith("|"):
                    del out[index : index + 2]
                    continue
            index += 1
        for index, line in enumerate(out):
            if line.strip() == "## Section link directory":
                end = index + 1
                while end < len(out) and not re.match(r"^#{1,2} ", out[end]):
                    end += 1
                if removed_entries[source] and not any(ENTRY.match(item) for item in out[index:end]):
                    removed_sections.append(source)
                    del out[index:end]
                break
        while out and out[-1] == "" and len(out) > 1 and out[-2] == "":
            out.pop()
        if out != lines and apply:
            write(source, out, eol)
    print(f"alias anchors retired: {len(alias)}")
    print(f"entries removed: {sum(removed_entries.values())} in {len(removed_entries)} files; scope rows removed: {sum(removed_rows.values())}")
    print(f"links redirected to permalinks: {sum(redirected.values())} in {len(redirected)} files")
    print("directory sections removed:", removed_sections)
    for source, count in removed_entries.most_common(12):
        print(f"  {count:4d} {source}")
    if not apply:
        print("dry run; pass --apply")


def split_cards(lines):
    """Yield (start, end, identifier) for each concept card."""
    starts = [i for i, line in enumerate(lines) if re.match(r'^<a id="[^"]+"></a>\s*$', line) and i + 2 < len(lines) and lines[i + 2].startswith("### ")]
    cards = []
    for position, start in enumerate(starts):
        end = len(lines)
        for j in range(start + 3, len(lines)):
            if re.match(r"^#{1,2} ", lines[j]) or j in starts:
                end = j
                break
        cards.append((start, end, re.match(r'^<a id="([^"]+)"', lines[start]).group(1)))
    return cards


def glossary(apply):
    source = "theory/GLOSSARY.md"
    lines, eol = read(source)
    cards = split_cards(lines)
    drop, reasons = set(), {}
    edits = {}
    for start, end, identifier in cards:
        if identifier in ("concept-title",) or "template" in identifier:
            continue
        for index in range(start, end):
            match = re.match(r"^- \*\*(Owner|Evidence|Implementation|Tests):\*\* (.*)$", lines[index])
            if not match:
                continue
            name, value = match.groups()
            if value.startswith("none:"):
                continue
            found = [(text, target, resolve(source, target)) for text, target in LINK.findall(value)]
            local = [(text, target, r) for text, target, r in found if r]
            alive = [(text, target) for text, target, r in local if not is_dead(r[0])]
            if local and not alive:
                drop.add(identifier)
                reasons[identifier] = name
                break
            if len(alive) != len(local):
                separator = "; " if "; " in value else ", "
                pieces = [piece for piece in re.split(r";\s+|,\s+(?=\[)", value.rstrip("."))]
                pure = all(re.fullmatch(r"\[[^\]]*\]\([^)\s]+\)", piece.strip()) for piece in pieces)
                if pure:
                    kept = [piece.strip() for piece in pieces if not is_dead(resolve(source, LINK.match(piece.strip()).group(2))[0])]
                    new_value = separator.join(kept) + "."
                else:
                    def to_permalink(match):
                        resolved = resolve(source, match.group(2))
                        if resolved and is_dead(resolved[0]):
                            return f"[{match.group(1)}]({permalink(*resolved)})"
                        return match.group(0)
                    new_value = LINK.sub(to_permalink, value)
                edits[index] = f"- **{name}:** {new_value}"
    # dependencies on dropped concepts
    inherited = {}
    for start, end, identifier in cards:
        for index in range(start, end):
            match = re.match(r"^- \*\*Dependencies:\*\* (.*)$", lines[index])
            if match and match.group(1).strip() != "none":
                inherited[identifier] = [d.strip() for d in match.group(1).split(",")]
    changed = True
    while changed:
        changed = False
        for start, end, identifier in cards:
            if identifier in drop:
                continue
            for index in range(start, end):
                match = re.match(r"^- \*\*Dependencies:\*\* (.*)$", lines[index])
                if not match or match.group(1).strip() == "none":
                    continue
                deps = [d.strip() for d in match.group(1).split(",")]
                kept = []
                for dep in deps:
                    # a dropped concept hands its own surviving dependencies to its dependents
                    for candidate in ([dep] if dep not in drop else inherited.get(dep, [])):
                        if candidate not in drop and candidate not in kept and candidate != identifier:
                            kept.append(candidate)
                if kept != deps:
                    basis = next((re.match(r"^- \*\*Basis:\*\* (.*)$", lines[k]).group(1) for k in range(start, end) if lines[k].startswith("- **Basis:**")), "")
                    if not kept and basis == "derived":
                        drop.add(identifier)
                        reasons[identifier] = "Dependencies"
                        changed = True
                    else:
                        edits[index] = "- **Dependencies:** " + (", ".join(kept) if kept else "none")
    keep = [True] * len(lines)
    for start, end, identifier in cards:
        if identifier in drop:
            for index in range(start, end):
                keep[index] = False
    out = [edits.get(i, line) for i, line in enumerate(lines)]
    out = [line for line, k in zip(out, keep) if k]
    print(f"cards: {len(cards)}; dropped {len(drop)}: {sorted(drop)}")
    print("reasons:", dict(collections.Counter(reasons.values())))
    print("fields edited:", len(edits))
    if apply:
        write(source, out, eol)
        (pathlib.Path(__file__).resolve().parent / "glossary_dropped.txt").write_text("\n".join(sorted(drop)) + "\n", encoding="utf-8")
    else:
        print("dry run; pass --apply")


if __name__ == "__main__":
    mode = sys.argv[1]
    {"directories": directories, "glossary": glossary}[mode]("--apply" in sys.argv)
