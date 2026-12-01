"""Step C4 helper of CLEANUP_PLAN.md: where do links to retired files concentrate?

Usage: python -B .cleanup/dead_link_sections.py <markdown file> [min_dead]

Prints, per heading section, the number of links whose target is retired
(missing in the working tree) against all local links and the section size.
"""

import os
import re
import sys

ALIAS_TARGETS = {
    "theory/PHYSICAL_REGIME_CORRESPONDENCES.md",
    "theory/nodal/SINE_COLLECTIVE_PRESSURE_HANDOFF.md",
    "theory/nodal/SINE_CONSTITUTIVE_INFORMATION.md",
    "theory/nodal/SINE_PRESSURE_COMPLETION.md",
}
LINK = re.compile(r"\]\(([^)\s]+)")
MAIN = "https://github.com/fermga/TNFR-Python-Engine/blob/main/"


def dead(source, target):
    if target.startswith(MAIN):
        path = target[len(MAIN) :].split("#")[0]
    elif "://" in target or target.startswith(("#", "mailto:")):
        return None
    else:
        raw = target.split("#")[0]
        if not raw:
            return None
        path = os.path.normpath(os.path.join(os.path.dirname(source), raw)).replace("\\", "/")
    return (not os.path.exists(path)) or path in ALIAS_TARGETS


def main():
    source = sys.argv[1].replace("\\", "/")
    minimum = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    lines = open(source, encoding="utf-8").read().split("\n")
    sections = []  # [start, heading, dead, local, kinds]
    current = [0, "(front)", 0, 0, {}]
    fenced = False
    for index, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if not fenced and re.match(r"^#{1,6} ", line):
            sections.append(current)
            current = [index, line.strip(), 0, 0, {}]
            continue
        for target in LINK.findall(line):
            state = dead(source, target)
            if state is None:
                continue
            current[3] += 1
            if state:
                current[2] += 1
                kind = target.split("#")[0].replace(MAIN, "").lstrip("./").split("/")[0]
                kind = kind if "/" in target.split("#")[0] else "sibling"
                current[4][kind] = current[4].get(kind, 0) + 1
    sections.append(current)
    total_dead = sum(s[2] for s in sections)
    print(f"{source}: {len(lines)} lines, {total_dead} dead links")
    for position, section in enumerate(sections):
        end = sections[position + 1][0] if position + 1 < len(sections) else len(lines)
        if section[2] >= minimum:
            print(f"  L{section[0] + 1}-{end} ({end - section[0]} lines) dead {section[2]}/{section[3]} {section[4]} :: {section[1][:90]}")


if __name__ == "__main__":
    main()
